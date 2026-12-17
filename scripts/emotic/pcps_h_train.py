"""Warm-start the current full scene lane with one-way OOF selector updates."""
import copy
import sys
import time

import numpy as np
import torch
from scripts.emotic.pcps_h_path import j,cf,gd,gf,OUT,LOCK,setup,path,digest,PATH_CFG

ARMS = ('H','H10','H0')
CFG = dict(seed=1,batch=64,epochs=10,lr=.000125,adapter_lr=.000004,decay='cosine',
           optimizer='Adam',wd=0,loss='BCE / ASL for adapters',old='strictly fixed',
           input='canonical CLIP',full_init='current original CVEA',activation='bf16',
           schedule='linear by minibatch from OOF step 1 to 100',task_sizes=list(j.TASK_SIZES))


def dest(t,k):
    return OUT/k/f'task{t}.pt'


def traced(t):
    rec = gd.checked(path(t))
    assert rec['config']==PATH_CFG and rec['prior']==digest(t)['sha256']
    payload = torch.load(path(t),map_location='cpu',weights_only=True)
    assert len(payload['trace'])==100
    return payload,rec


def enable(net,t):
    # Restore trained values, never initialize the slot from its predecessor.
    net.restore_task(t)
    net.selectors.requires_grad_(True)
    net.prompts.requires_grad_(True)
    net.head.requires_grad_(True)
    base,adapter,pg = j.build_optimizer_groups(net,0.,adapter_learning_rate=CFG['adapter_lr'])
    assert adapter and base
    assert {id(p) for p in base+adapter}=={id(p) for p in net.parameters() if p.requires_grad}
    assert not any(p.requires_grad for p in net.visual_encoder.parameters())
    return (base,adapter),pg


def validate_update(m,t,initial):
    after = gd.train.compact(m)
    changes = {}
    assert after.keys()==initial.keys()
    a = sum(j.TASK_SIZES[:t])
    c = j.TASK_SIZES[t]
    allowed = {id(p) for p in m.adapter_optimizer_parameters()}
    adapters = {n for n,p in m.named_parameters() if id(p) in allowed}
    for k,before in initial.items():
        now = after[k]
        if torch.equal(now,before):
            continue
        diff = (now-before).abs()
        assert diff.isfinite().all()
        changes[k] = diff.max().item()
        if k in adapters:
            continue
        if k=='selectors':
            diff[t] = 0
        elif k.startswith('prompts.'):
            diff[:,t] = 0
        elif k in ('head.weight','head.bias'):
            diff[a:a+c] = 0
        else:
            raise ValueError('unexpected trainable parameter '+k)
        assert not diff.any(),k
    assert 'selectors' in changes and 'head.weight' in changes
    assert any(k.startswith('prompts.') for k in changes) and set(changes)&adapters
    assert not any(p.grad is not None or p.requires_grad for p in m.pcps[t].parameters())
    return after,changes


def train(t,arms,smoke=False):
    setup()
    assert not LOCK.exists()
    start = time.monotonic()
    payload,rec = traced(t)
    if not smoke:
        for k in arms:
            p = dest(t,k)
            if p.with_suffix('.json').exists():
                info = gd.checked(p)
                assert info['config']==CFG and info['trace']==rec['sha256']
        arms = [k for k in arms if not dest(t,k).with_suffix('.json').exists()]
        if not arms:
            return
    src = gd.Source('train')
    r = src.roster(t)
    rows = r['rows'][:192] if smoke else r['rows']
    assert len(rows)==len(r['targets'][:len(rows)])
    images,loc = np.unique(r['owners'][rows],return_inverse=True)
    if not smoke:
        assert len(images)==len(r['names'])
    model,sha = gd.load_branch(t,-1)
    initial = gd.train.compact(model)
    models = [model]+[copy.deepcopy(model,{id(model.visual_encoder):model.visual_encoder})
                     for _ in arms[1:]]
    bank = cf.Shared(t).cuda().eval().requires_grad_(False)
    zero = copy.deepcopy(bank.paths[0])
    assert zero.up.weight.count_nonzero()==0
    pc = dict(H=bank.paths[0],H10=bank.paths[1],H0=zero)
    params,pg = [],[]
    for k,m in zip(arms,models):
        pair,groups = enable(m,t)
        params.append(pair)
        pg.extend(groups)
        # Non-registered, immutable from the Full optimizer's point of view.
        m.pcps = {t:pc[k]}
    optim = torch.optim.Adam(pg,lr=CFG['lr'],weight_decay=0.,foreach=True)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optim,CFG['epochs'])
    rep = j.Replay(models,t,params,optim,tuple('C' if k=='H10' else 'B' for k in arms))
    assert not ({id(p) for p in bank.parameters()} & {id(p) for p in rep.all})
    print('cache',t,arms,len(images),len(rows),flush=True)
    cache = j.TokenCache(model,src,r['names'][images])
    owners = torch.from_numpy(loc.reshape(-1)).long()
    crops = torch.from_numpy(r['crops'][rows]).cuda()
    face = torch.from_numpy(r['face'][rows]).cuda()
    y = torch.from_numpy(r['targets'][:len(rows)]).float().cuda()
    total = 3 if smoke else ((len(rows)+63)//64)*CFG['epochs']
    assert smoke or total>=100
    seen = set()
    step = 0
    history = {k:[] for k in arms}
    seen_at = -1
    for ep in range(1,2 if smoke else CFG['epochs']+1):
        begin = time.monotonic()
        order = j.schedule(np.arange(len(rows)),len(rows),ep).cpu()
        sums = y.new_zeros((len(arms),3))
        for idx in order.split(64):
            slot = step*99//(total-1)
            if slot!=seen_at:
                bank.load_state_dict(payload['trace'][slot])
                seen.add(slot)
                seen_at = slot
            tokens = cache.get(owners[idx])
            u = idx.cuda()
            out = rep.step((tokens,crops[u],face[u],y[u]),smoke)
            sums[:,:2].add_(out[:,:2]*len(u))
            sums[:,2] = torch.maximum(sums[:,2],out[:,2])
            assert torch.isfinite(torch.stack(torch._foreach_norm([p.grad for p in rep.all]))).all()
            optim.step()
            step+=1
            del tokens
        decay.step()
        sums[:,:2]/=len(order)
        assert sums.isfinite().all()
        for k,(bce,asl,maximum) in zip(arms,sums.tolist()):
            assert k!='H10' or maximum<=.10001
            assert k!='H0' or maximum==0
            history[k].append(dict(epoch=ep,steps=step,bce=bce,asl=asl,max_ratio=maximum))
        if ep in (1,5,10):
            print('task',t,arms,'epoch',ep,'OOF step',seen_at+1,
                  'bce',sums[:,0].tolist(),'sec',round(time.monotonic()-begin,2),flush=True)
    assert step==total and seen_at==99 and (smoke or len(seen)==100)
    for key,v in bank.state_dict().items():
        assert torch.equal(v.cpu(),payload['trace'][-1][key])
    for k,m in zip(arms,models):
        after,changes = validate_update(m,t,initial)
        if k!='H0':
            assert history[k][-1]['max_ratio']>0
        if smoke:
            continue
        p = dest(t,k)
        gd.train.save_atomic(p,after)
        gd.write_json(p.with_suffix('.json'),dict(sha256=gd.sha256_file(p),task=t,arm=k,
                      trace=rec['sha256'],config=CFG,initial=sha,history=history[k],
                      people=len(rows),scenes=len(images),conditions=src.digest,
                      deltas=changes,seen_steps=len(seen),elapsed=time.monotonic()-start,
                      peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('PASS',('Full smoke' if smoke else 'Full train'),t,arms,step,'updates',
          len(seen),'OOF states, original slots checked',flush=True)


if __name__=='__main__':
    action,t = sys.argv[1],int(sys.argv[2])
    train(t,sys.argv[3:] or list(ARMS),action=='smoke')
