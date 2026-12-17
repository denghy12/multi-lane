"""Fit the shared selector on out-of-fold originals, never on in-fold activations."""
import copy
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from multi_lane.track_a.pcps import Offset
from multi_lane.track_a.pcps_guard import conditions, bounded, readout
from scripts.emotic.pcps_oof_joint import (gd, gf, BASE, ROOT, SEAL, setup, task_indices,
                                            read_data, cap, TASK_SIZES)
from scripts.emotic.guard_train import cache_images, schedule

LEARNED = ('E','F','G','G10')
JOINT = ('G','G10','G0')
CONFIG = dict(tasks=list(TASK_SIZES), seed=1, rank=32, block=10, batch=64,
              steps=100, phase1_epochs=30, text=.003, gate_lr=.003, gate_wd=.01,
              pcps_lr=.0004, pcps_seed=1701, caps=[None,.1,None,.1],
              G='fold native head, OOF PCA, equal original BCE, accumulated full batch')


def fitted(t):
    return BASE/f'crossfit/task{t}.pt'


class Shared(nn.Module):
    """Independent uncapped/capped paths, each shared across the seven held-out sets."""
    def __init__(self,t):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(CONFIG['pcps_seed'])
            mod = [Offset() for _ in range(t+1)][-1]
        self.paths = nn.ModuleList([mod,copy.deepcopy(mod)])

    def forward(self,q,image,cond):
        shifts = []
        for m in self.paths:
            h = m.down(q).tanh()
            shifts.append(m.up(h*F.gelu(m.cond(cond))[:,None,:]))
        shifts[1] = bounded(shifts[1],q,.10)
        change = torch.stack(shifts)
        k,b,n,d = change.shape
        queries = torch.cat((q[None]+change,q[None])).transpose(0,1).reshape(b,-1,d)
        att = ((queries @ image.transpose(-2,-1))*(d**-.5)).softmax(-1)
        values = (att @ image).reshape(b,k+1,n,d).transpose(0,1)
        rel = change.detach().norm(dim=-1)/q.detach().norm(dim=-1).clamp_min(1e-12)
        return values,rel,None


def pack(net, source,t,f,stage):
    # The source model for each row was trained without its entire original image.
    net, sha = gd.load_branch(t,f,net)
    names = stage.image_ids
    if f>=0:
        held = source.folds['folds'][f]['task_holdouts'][str(t)]
        assert sorted(names)==sorted(held['holdout_images'])
        assert sorted(stage.sample_ids)==sorted(held['holdout_score_ids'])
        assert set(names)<=set(source.folds['folds'][f]['holdout_images'])
    cache = cache_images(net,source,names,t)
    cond = torch.from_numpy(np.stack([source.table[p] for p in stage.roster_ids]))
    assert torch.equal(cond[:,1].ne(0).any(-1), stage.roster_reliable)
    cond = conditions(cond.cuda(),stage.roster_reliable.cuda())
    owner = stage.roster_inverse.cuda()
    anchor = stage.cls[:,0].float().cuda()
    drift = (cache['native'][owner]-anchor).abs().mean().item()
    assert drift < .001, drift
    return net, cache, cond, anchor, owner, sha, drift


def load_oof(t,source):
    net = None
    pieces, records, vars_ = [], [], []
    seen, scored = set(),set()
    counts = []
    for f in range(7):
        d = read_data('train',t,f,archive_only=True)
        s = d.stage
        assert seen.isdisjoint(s.image_ids) and scored.isdisjoint(s.sample_ids)
        seen.update(s.image_ids)
        scored.update(s.sample_ids)
        net, cache, c, base, owner, sha, drift = pack(net,source,t,f,s)
        np.testing.assert_array_equal(net.head.weight[list(task_indices(t))].cpu().numpy(),d.w[0])
        np.testing.assert_array_equal(net.head.bias[list(task_indices(t))].cpu().numpy(),d.b[0])
        g = gf.gates.build(torch.from_numpy(d.w),torch.from_numpy(d.b),1.)
        ready = gf.prepare(s,(d.w,d.b),g,d.q,'all')
        assert np.all(s.counts>0)
        pieces.append((cache,c,base,owner))
        # Preserve the fold-native classifier; the final all-TRAIN classifier
        # is only used at deployment, not as a target or query during this fit.
        vars_.append((s,ready,g,torch.from_numpy(d.q).double(),g.prepare(s)))
        counts.append([len(s.image_ids),len(s.roster_ids),len(s.sample_ids)])
        records.append(dict(fold=f, sources=d.src, checkpoint=sha, drift=drift))
    images, persons = cap.scope('train',t,-1)
    assert seen==set(images) and scored==set(persons)
    counts = np.array(counts)
    offsets = np.cumsum(counts,0)-counts
    def cat(items):
        return torch.cat(list(items),0).contiguous()
    cache = {k:cat(r[0][k] for r in pieces) for k in pieces[0][0]}
    base = cat(r[2] for r in pieces)
    cond = cat(r[1] for r in pieces)
    owner = cat(r[3]+int(o[0]) for r,o in zip(pieces,offsets))
    rows = cat(v[0].score_rows+int(o[1]) for v,o in zip(vars_,offsets)).cuda()
    fold = torch.repeat_interleave(torch.arange(7),torch.as_tensor(counts[:,1])).cuda()
    truth = cat(v[0].targets for v in vars_).cuda().double()
    q = cat(v[3] for v in vars_).cuda()
    aux = cat(v[1].aligned[:,1:] for v in vars_).cuda()
    w = torch.stack([v[2].head_weights[0] for v in vars_]).cuda()
    b = torch.stack([v[2].head_biases[0] for v in vars_]).cuda()
    means = cat(v[1].image_means for v in vars_)
    frac = cat(v[1].face_fraction for v in vars_)
    orig = cat(v[4].image_means for v in vars_)
    template = gf.gates.build(vars_[0][2].head_weights,vars_[0][2].head_biases,1.)
    mu, basis, _ = gf.shared_pca(SimpleNamespace(image_means=orig,face_fraction=frac))
    template.pca_center.copy_(mu)
    template.pca_basis.copy_(basis[:,:template.pca_basis.shape[1]])
    local = template._input(SimpleNamespace(image_means=means,face_fraction=frac))[:,template.pca_basis.shape[1]:]
    n = torch.bincount(owner.cpu()).cuda()
    im = owner[rows]
    scored_counts = torch.bincount(im.cpu(),minlength=len(n)).cuda()
    assert (scored_counts>0).all() and len(im)==len(truth)
    assert len(truth)==len(persons) and len(n)==len(images)
    valid = cat(v[0].reliable for v in vars_).cuda()
    assert (owner[1:]>=owner[:-1]).all()
    idx = torch.argsort(im,stable=True)
    reference = cat(v[1].reference for v in vars_).cuda()[idx]
    im,rows,truth,aux,valid = (a[idx] for a in (im,rows,truth,aux,valid))
    # Heads and prompts are fold-specific. The CLIP tail itself is identical.
    assert not any(p.requires_grad for p in net.parameters())
    info = SimpleNamespace(net=net,cache=cache,cond=cond,base=base,owner=owner,rows=rows,
        fold=fold,truth=truth,q=q,aux=aux,w=w,b=b,template=template,local=local.cuda(),
        count=n,im=im,weight=(scored_counts[im].double()*len(n)).reciprocal(),
        valid=valid,reference=reference,inputs=records,counts=counts.tolist(),task=t)
    print('held-out coverage',t,counts.sum(0).tolist(),'GPU MiB',
          round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    return info


def select(x,bank,j):
    return readout(x.net,bank,x.task,x.cache,x.owner[j],x.cond[j],x.base[j])


def fit_selectors(x,bank,smoke):
    opt = torch.optim.Adam(bank.parameters(),lr=.0004,foreach=True)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,30)
    hist = []
    for ep in range(1,2 if smoke else 31):
        order = schedule(np.arange(len(x.rows)),len(x.rows),ep)
        if smoke:
            order = order[:192]
        sums, peaks = x.base.new_zeros(2),x.base.new_zeros(2)
        for step,j in enumerate(order.split(64)):
            opt.zero_grad(set_to_none=True)
            row = x.rows[j]
            z,rel,_ = select(x,bank,row)
            if ep==1 and step==0:
                torch.testing.assert_close(z,x.base[row][None].expand_as(z),rtol=0,atol=1e-7)
            f = x.fold[row]
            logits = torch.einsum('abd,bcd->abc',z,x.w[f].float())+x.b[f].float()
            loss = F.binary_cross_entropy_with_logits(logits,x.truth[j].float()[None].expand_as(logits),
                                                       reduction='none').mean((1,2))
            loss.sum().backward()
            opt.step()
            sums.add_(loss.detach()*len(j))
            peaks = torch.maximum(peaks,rel.amax((1,2)))
        assert sums.isfinite().all() and peaks[1]<=.10001
        hist.append(dict(epoch=ep, steps=(len(order)+63)//64, loss=(sums/len(order)).tolist(),
                         maximum=peaks.tolist()))
        decay.step()
        if ep in (1,10,20,30):
            print('EF',x.task,hist[-1],flush=True)
    return hist


def groups(counts,score_counts,limit=384):
    # Bound memory without ever splitting a person from the rest of their scene.
    i = j = k = 0
    for block in range(len(counts)):
        if i+counts[block] > limit and i:
            yield i,j,k
            i = j = k = 0
        i += counts[block]
        j += score_counts[block]
        k += 1
    if i:
        yield i,j,k


def chunks(x):
    p=s=h=0
    for n,m,k in groups(x.count.tolist(),torch.bincount(x.im.cpu()).tolist()):
        rows = x.rows[s:s+m]-p
        owners = x.owner[p:p+n]-h
        assert torch.equal(owners[rows],x.im[s:s+m]-h)
        yield SimpleNamespace(people=torch.arange(p,p+n,device='cuda'),rows=rows,
             im=owners[rows],owners=owners,local=x.local[h:h+k],n=x.count[h:h+k],
             reference=x.reference[s:s+m],aux=x.aux[s:s+m],weight=x.weight[s:s+m],y=x.truth[s:s+m],valid=x.valid[s:s+m])
        p+=n
        s+=m
        h+=k
    assert (p,s,h)==(len(x.owner),len(x.rows),len(x.count))


def joint_loss(x,s,z,g,check=False):
    # Per-person direct_soft correction in each fold's native score space,
    # followed by complete-roster mean pooling and face-masked readout.
    f = x.fold[s.people]
    w,b = x.w[f],x.b[f]
    logits = torch.einsum('nd,ncd->nc',z.double(),w)+b
    corr = .003*torch.einsum('nc,ncd->nd',x.q[s.people]-logits.sigmoid(),w)
    scene = z.double()+corr
    pooled = scene.new_zeros((len(s.n),512)).index_add_(0,s.owners,scene)/s.n[:,None]
    u = torch.cat(((pooled-g.pca_center)@g.pca_basis,s.local),dim=1)
    gate = g._gate(u,len(pooled))[0]
    coeff = g.effective(gate[s.im],s.valid)
    fused = coeff[:,0]*scene[s.rows]+(coeff[:,1:]*s.aux).sum(1)
    output = torch.einsum('nd,ncd->nc',fused,w[s.rows])+b[s.rows]
    if check:
        torch.testing.assert_close(output,s.reference,atol=1e-7,rtol=0.)
    return (F.binary_cross_entropy_with_logits(output,s.y,reduction='none').mean(1)*s.weight).sum()


def fit_joint(x,bank,models,smoke,observe=None):
    opt = torch.optim.Adam(bank.parameters(),lr=.0004,foreach=True)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,100)
    nets = [p for g in models for p in g.network.parameters()]
    gate = torch.optim.AdamW(nets,lr=.003,weight_decay=.01,foreach=False)
    batches = list(chunks(x))
    hist = []
    for step in range(1,4 if smoke else 101):
        opt.zero_grad(set_to_none=True)
        gate.zero_grad(set_to_none=True)
        sums = x.w.new_zeros(3)
        peak = x.base.new_zeros(2)
        for s in batches:
            z,rel,_ = select(x,bank,s.people)
            loss = torch.stack([joint_loss(x,s,v,g,step==1) for v,g in
                                zip((z[0],z[1],x.base[s.people]),models)])
            loss.sum().backward()
            sums.add_(loss.detach())
            peak = torch.maximum(peak,rel.amax((1,2)))
            if smoke:
                break
        if step==1:
            torch.testing.assert_close(sums,sums[0].expand_as(sums),atol=1e-8,rtol=0)
        assert sums.isfinite().all() and peak[1]<=.10001
        if smoke or step==1:
            for p in [m.up.weight for m in bank.paths]+[m.network[-1].weight for m in models]:
                assert p.grad is not None and p.grad.abs().max()>0 and p.grad.isfinite().all()
        gate.step()
        opt.step()
        decay.step()
        if observe is not None:
            observe(step)
        hist.append(dict(step=step,loss=sums.tolist(),maximum=peak.tolist()))
        if step in (1,10,25,50,75,100):
            print('G/G10/G0',x.task,hist[-1],flush=True)
    return hist


def fit(t,smoke=False):
    assert not SEAL.exists()
    dest = fitted(t)
    if not smoke and dest.with_suffix('.json').exists():
        assert gd.checked(dest)['config']==CONFIG
        return
    start = time.monotonic()
    x = load_oof(t,gd.Source('train'))
    ef, gg = Shared(t).cuda(),Shared(t).cuda()
    gates = [copy.deepcopy(x.template).cuda() for _ in JOINT]
    h1 = fit_selectors(x,ef,smoke)
    h2 = fit_joint(x,gg,gates,smoke)
    for m in (ef,gg,*gates):
        assert all(p.isfinite().all() for p in m.parameters())
    assert all(p.grad is None for p in x.net.parameters())
    if smoke:
        print('PASS OOF smoke',flush=True)
        return
    params = dict(EF=ef.state_dict(),GG=gg.state_dict(),networks=[g.network.state_dict() for g in gates],
                  mu=gates[0].pca_center,basis=gates[0].pca_basis)
    gd.train.save_atomic(dest,params)
    gd.write_json(dest.with_suffix('.json'),dict(sha256=gd.sha256_file(dest),task=t,config=CONFIG,
          records=x.inputs,coverage=x.counts,ef=h1,g=h2,elapsed=time.monotonic()-start,
          peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=='__main__':
    setup()
    fit(int(sys.argv[2]),sys.argv[1]=='smoke')
