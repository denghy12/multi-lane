"""Paired end-to-end PCPS runs on the canonical input used by frozen Q10."""
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from multi_lane.track_a.pcps import Offset, LAYER
from multi_lane.track_a.pcps_guard import bounded
from multi_lane.track_a.runner import (TASK_SIZES, task_indices, build_optimizer_groups,
    compute_training_loss, compute_asymmetric_training_loss)
from scripts.emotic import guard_data as gd, guard_fit as gf, pcps_capture as cap
from scripts.emotic.guard_train import schedule
from scripts.emotic.pcps_fit import read_data

BASE = Path('output/pcps_oof/seed1')
PRIOR = Path('../multi-lane-main-pcps-guard/output/pcps_guard/seed1')
ROOT = PRIOR/'formal'
SEAL = BASE/'validation_seal.json'
ARMS = ('B','C')
CONFIG = dict(seed=1, schedule=list(TASK_SIZES), steps=30, batch=64, train='canonical CLIP',
              optim='Adam cosine', main=.0125, adapter=.0004, pcps=.0004, wd=0.,
              pcps_seed=1701, query_caps=[None,.10], frozen='CLIP and old tasks',
              loss='adapter ASL, primary BCE (masked inactive rows)', precision='bf16')


def setup():
    gd.ROOT = gf.ROOT = cap.ROOT = ROOT
    gd.BASE = PRIOR
    gd.init()
    cap.require_digest(ROOT/'folds.json', cap.read(ROOT/'validation_seal.json')['folds.json'])
    BASE.mkdir(parents=True, exist_ok=True)


def joint(t, f):
    return BASE / f'joint/{gd.name(f)}/task{t}.pt'


def scenes(split, t, f=-1):
    return BASE / f'scene/{gd.name(f)}/{split}/task{t}.npz'


def init_models():
    cfg, _, _ = gd.checkpoint(0, -1)
    gd.set_seed(1, False)
    net = gd.train.model_from_config(cfg['branches']['full'], gd.input_paths().clip_checkpoint)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1701)
        net.pcps = nn.ModuleList(Offset() for _ in TASK_SIZES).cuda()
    net.pcps.requires_grad_(False)
    net.eval()
    assert not any(p.requires_grad for p in net.visual_encoder.parameters())
    return [net, copy.deepcopy(net, {id(net.visual_encoder): net.visual_encoder})]


def restore(nets, t, f):
    p = joint(t,f)
    rec = gd.checked(p)
    assert rec['config'] == CONFIG and rec['task'] == t and rec['fold'] == f
    state = torch.load(p,map_location='cpu',weights_only=True)
    for m, key in zip(nets,ARMS):
        bad = m.load_state_dict(state[key],strict=False)
        assert not bad.unexpected_keys and all(k.startswith('visual_encoder.') for k in bad.missing_keys)
        m.restore_task(t)
        m.pcps.requires_grad_(False)
    return rec


@torch.no_grad()
def blocks(net, pixels):
    # The backbone runs once per original, independent of both trainable paths.
    with torch.autocast('cuda',dtype=torch.bfloat16):
        x = net._visual_tokens(pixels)
        states = []
        for layer, block in enumerate(net.visual_encoder.transformer.resblocks):
            assert x.dtype == torch.bfloat16
            states.append(x)
            if layer < 11:
                x = block(x.permute(1,0,2)).permute(1,0,2)
        return torch.stack(states,1)


class TokenCache:
    """Retain the hot images on device, spill only the excess for large tasks."""
    def __init__(self, net, source, names):
        self.n = len(names)
        self.hot = min(int(os.environ.get('PCPS_GPU_ROWS','4300')), self.n)
        loc = np.array([source.lookup[s] for s in names])
        for i in range(0,len(loc),64):
            x = blocks(net,torch.from_numpy(source.memory[loc[i:i+64]]).cuda())
            if not i:
                self.dev = x.new_empty((self.hot,*x.shape[1:]))
                self.host = torch.empty((self.n-self.hot,*x.shape[1:]),dtype=x.dtype)
            n = min(len(x), max(0,self.hot-i))
            if n:
                self.dev[i:i+n].copy_(x[:n])
            if n < len(x):
                j = i+n-self.hot
                self.host[j:j+len(x)-n].copy_(x[n:])
        assert self.n > 0

    def get(self, idx):
        if self.hot == self.n:
            return self.dev.index_select(0,idx.cuda())
        cold = torch.where(idx>=self.hot)[0]
        x = self.dev.index_select(0,idx.clamp(max=self.hot-1).cuda())
        if len(cold):
            x.index_copy_(0,cold.cuda(),self.host.index_select(0,idx[cold]-self.hot).cuda())
        return x


def encode(net, t, arm, tokens, crops, face):
    tower = net.visual_encoder
    net.adapter_bank.reset_auxiliary_metrics()
    s = net._initial_lane_tokens(len(tokens),[t])
    for i,block in enumerate(tower.transformer.resblocks):
        delta = None
        if i == LAYER:
            q = block.ln_1(s)[0,:,1:]
            change = net.pcps[t](q,crops,face).float()
            if arm == 'C':
                change = bounded(change,q,.10)
            ratio = (change.detach().norm(dim=-1)/q.detach().norm(dim=-1).clamp_min(1e-12)).max()
            delta = change[None]
        s = net._lane_block(block,tokens[:,i],s,[t],i,query_delta=delta)
    z = tower.ln_post(s[0,:,0]) @ tower.proj
    return F.normalize(z.float(),dim=-1),ratio


def graph_losses(logits, y, active):
    # Same masked 26-column objective as legacy_full_zero. Avoid all CPU scalar
    # reads inside capture; finiteness is checked before every optimizer update.
    x = logits.masked_fill(~active,0.).float()
    bce = F.binary_cross_entropy_with_logits(x,y)
    p = torch.sigmoid(x)
    pn = (1.-p+.05).clamp(max=1.)
    focal = (y + (1.-y)*(1.-pn).pow(9.8)).detach()
    asl = (-(y*p.clamp_min(1e-8).log()+(1.-y)*pn.clamp_min(1e-8).log())*focal).mean()
    return bce,asl


class Replay:
    def __init__(self,nets,t,params,opt,arms=ARMS):
        self.arms = arms
        assert len(self.arms)==len(nets)==len(params)
        self.nets,self.t,self.params,self.opt = nets,t,params,opt
        self.all = [p for g in opt.param_groups for p in g['params']]
        self.active = nets[0].task_class_mask[t].bool()
        self.graph = None
        self.slot = slice(sum(TASK_SIZES[:t]),sum(TASK_SIZES[:t+1]))

    def run(self, graph):
        tokens, crops, face, target = self.inputs
        y = target.new_zeros((len(target),sum(TASK_SIZES)))
        y[:,self.slot] = target
        out = []
        for k,net,(primary,adapt) in zip(self.arms,self.nets,self.params):
            net.graph_slot = self.t if graph else None
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z,ratio = encode(net,self.t,k,tokens,crops,face)
                logits = net.head(z)
                if graph:
                    bce,asl = graph_losses(logits,y,self.active)
                else:
                    cols = task_indices(self.t)
                    bce = compute_training_loss(logits,target,cols,1.,'legacy_full_zero')
                    asl = compute_asymmetric_training_loss(logits,target,cols,1.,'legacy_full_zero')
            torch.autograd.backward(bce,inputs=primary,retain_graph=True)
            torch.autograd.backward(asl,inputs=adapt)
            out.append(torch.stack((bce.detach(),asl.detach(),ratio)))
        return torch.stack(out)

    def step(self, inputs, check=False):
        if len(inputs[0])!=64:
            old = self.inputs
            self.inputs = inputs
            self.opt.zero_grad(set_to_none=True)
            output = self.run(False)
            self.inputs = old
            return output
        if self.graph is None:
            self.inputs = tuple(i.clone() for i in inputs)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.opt.zero_grad(set_to_none=True)
                    self.run(True)
            torch.cuda.current_stream().wait_stream(stream)
            self.opt.zero_grad(set_to_none=True)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.scores = self.run(True)
            self.grads = [p.grad for p in self.all]
            assert all(p is not None for p in self.grads)
            check = True
        else:
            for dest,src in zip(self.inputs,inputs):
                dest.copy_(src)
        if check:
            self.opt.zero_grad(set_to_none=True)
            ref = self.run(False)
            grad = [p.grad.clone() for p in self.all]
        for p,g in zip(self.all,self.grads):
            p.grad = g
        self.graph.replay()
        if check:
            torch.testing.assert_close(self.scores,ref,atol=1e-6,rtol=1e-5)
            for g,old in zip(self.grads,grad):
                torch.testing.assert_close(g,old,atol=1e-6,rtol=1e-5)
            print('replay checked',self.t,len(grad),'gradients',flush=True)
        return self.scores


def fit(nets,t,f,source,r,mask,smoke=False):
    rows = r['rows'][mask]
    images, idx = np.unique(r['owners'][rows],return_inverse=True)
    if smoke:
        rows,idx = rows[:192],idx[:192]
        images,idx = np.unique(r['owners'][rows],return_inverse=True)
    ids = r['names'][images]
    if f>=0:
        assert set(ids).isdisjoint(source.folds['folds'][f]['holdout_images'])
    cache = TokenCache(nets[0],source,ids)
    crops = torch.from_numpy(r['crops'][rows]).cuda()
    face = torch.from_numpy(r['face'][rows]).cuda()
    targets = torch.from_numpy(r['targets'][mask][:len(rows)]).float().cuda()
    owners = torch.from_numpy(idx.reshape(-1)).long()
    cols = task_indices(t)
    params, groups, hist = [], [], []
    for m in nets:
        m.activate_task(t)
        m.pcps.requires_grad_(False)
        m.pcps[t].requires_grad_(True)
        main, adapter, pg = build_optimizer_groups(m,0.,adapter_learning_rate=.0004)
        params.append((list(main), list(adapter)))
        groups.extend(pg)
    opt = torch.optim.Adam(groups,lr=.0125,weight_decay=0.,foreach=True)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,30)
    print('start',gd.name(f),t,len(rows),'people',len(ids),'scenes',cache.hot,'on GPU',flush=True)
    replay = Replay(nets,t,params,opt)
    for e in range(1,2 if smoke else 31):
        start = time.monotonic()
        seq = schedule(np.arange(len(rows)), len(rows) if smoke else len(r['rows']),e).cpu()
        acc = targets.new_zeros((2,3))
        for j in seq.split(64):
            tokens = cache.get(owners[j])
            jj = j.cuda()
            y, c, h = targets[jj], crops[jj], face[jj]
            scores = replay.step((tokens,c,h,y),smoke)
            acc[:,:2].add_(scores[:,:2]*len(j))
            acc[:,2] = torch.maximum(acc[:,2],scores[:,2])
            grads = [p.grad for group in groups for p in group['params'] if p.grad is not None]
            assert torch.isfinite(torch.stack(torch._foreach_norm(grads))).all()
            opt.step()
            del tokens
        if smoke:
            for m in nets:
                assert all(p.grad is None for p in m.visual_encoder.parameters())
                for par in (m.selectors, m.pcps[t].up.weight, m.head.weight, *m.adapter_optimizer_parameters()):
                    assert par.grad is not None and par.grad.abs().max()>0
        acc[:,:2].div_(len(seq))
        assert acc.isfinite().all() and acc[1,2]<=.10001
        hist.append(dict(epoch=e, updates=len(seq.split(64)), scores=acc.tolist(),
                         seconds=round(time.monotonic()-start,3)))
        decay.step()
        if e==1 or e%5==0:
            print(gd.name(f),'task',t,'epoch',e,'B/C',hist[-1], 'peakMiB',
                  round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    if smoke:
        return
    p = joint(t,f)
    gd.train.save_atomic(p,{k:gd.train.compact(m) for k,m in zip(ARMS,nets)})
    gd.write_json(p.with_suffix('.json'),dict(task=t,fold=f,config=CONFIG,sha256=gd.sha256_file(p),
                  history=hist,people=len(rows),images=len(ids),conditions=source.digest,
                  folds=gd.sha256_file(ROOT/'folds.json')))


@torch.no_grad()
def capture(nets,t,f,source,r,take,dest):
    people = np.flatnonzero(take)
    rows, idx = np.unique(r['owners'][people],return_inverse=True)
    names = r['names'][rows]
    if f>=0:
        assert set(names)==set(gd.read(gd.SPLITS)['folds'][f]['task_holdouts'][str(t)]['holdout_images'])
    cache = TokenCache(nets[0],source,names)
    crops = torch.from_numpy(r['crops'][people]).cuda()
    face = torch.from_numpy(r['face'][people]).cuda()
    items = torch.from_numpy(idx.reshape(-1))
    cols = list(task_indices(t))
    result = []
    for j in range(0,len(people),64):
        sl = slice(j,j+64)
        x = cache.get(items[sl])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result.append(torch.stack([encode(m,t,k,x,crops[sl],face[sl])[0] for k,m in zip(ARMS,nets)]))
    z = torch.cat(result,1)
    assert torch.isfinite(z).all()
    gd.store(dest,dict(task=t,fold=f,split=source.split,weights=gd.checked(joint(t,f))['sha256']),
             ids=r['ids'][people],scene=z.cpu().numpy(),
             w=torch.stack([m.head.weight[cols] for m in nets]).cpu().numpy(),
             b=torch.stack([m.head.bias[cols] for m in nets]).cpu().numpy())
    print('captured',gd.name(f),t,source.split,len(people),flush=True)


def main(action,f):
    setup()
    if action=='test':
        assert SEAL.exists()
    else:
        assert not SEAL.exists()
    src = gd.Source('train' if action=='smoke' else action)
    nets = init_models()
    for t in range(8):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        r = src.roster(t)
        use, send = src.membership(r,t,f) if src.split=='train' else (None,np.ones(len(r['ids']),bool))
        if action=='smoke':
            fit(nets,t,f,src,r,use,True)
            print('paired training smoke passed',flush=True)
            return
        if action=='train' and not joint(t,f).with_suffix('.json').exists():
            fit(nets,t,f,src,r,use)
        rec = restore(nets,t,f)
        dest = scenes(src.split,t,f)
        if not dest.with_suffix('.json').exists():
            capture(nets,t,f,src,r,send,dest)
        assert gd.checked(dest)['weights']==rec['sha256']


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
