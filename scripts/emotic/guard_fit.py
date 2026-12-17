"""Independent gates on score-aligned, corrected K7 out-of-fold features."""
import argparse
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

from scripts.emotic.guard_data import (ROOT, PREV, ARMS, checked, feature, init, read, sha256_file,
                                       train, write_json)
from scripts.emotic import pcps_capture
from scripts.emotic.pcps_fit import (read_data,prepare,gates,original_gate,shared_pca,blank_capture,
                                     capture_rows,model_for)
from scripts.emotic.d9_direction_permutation import batch_map

# Use the exact verified local copy of folds.json for the prior loader's scope.
pcps_capture.ROOT=ROOT
METHODS=('E',*ARMS)


def load(split,t,f=-1):
    if split=='test':
        assert (ROOT/'validation_seal.json').exists()
    data=read_data(split,t,f,archive_only=True)
    path=feature(split,t,f)
    rec=checked(path)
    assert rec['arms']==list(ARMS) and rec['archive']==data.src[0]
    with np.load(path) as a:
        np.testing.assert_array_equal(a['ids'],data.stage.roster_ids)
        data.new=torch.from_numpy(a['scene'])
    data.src.append(rec['sha256'])
    return data


def view(data,k):
    if k=='E':
        return data.stage
    x=data.stage.cls.clone()
    x[:,0]=data.new[ARMS.index(k)]
    return replace(data.stage,cls=x)


def train_gate(g,ready,y):
    # Same FP64 objective, priors, reduction and update count as the CPU path.
    # Group by original so crowded scenes have no more weight than other images.
    n=len(ready.image_means)
    counts=torch.bincount(ready.score_inverse,minlength=n)
    assert (counts>0).all()
    weight=(counts[ready.score_inverse].double()*n).reciprocal().cuda()
    u=g._input(ready).cuda()
    targets=y.double().cuda()
    batch=replace(ready,aligned=ready.aligned.cuda(),score_inverse=ready.score_inverse.cuda(),
                  score_reliable=ready.score_reliable.cuda())
    g=g.cuda()
    opt=torch.optim.AdamW(g.network.parameters(),lr=.003,weight_decay=.01,foreach=False)
    history=[]
    for step in range(101):
        opt.zero_grad(set_to_none=True)
        gate,_=g._gate(u,n)
        logits=g._readout(batch,gate)
        if step==0:
            torch.testing.assert_close(logits.cpu(),ready.reference,atol=1e-8,rtol=0.)
        loss=(F.binary_cross_entropy_with_logits(logits,targets,reduction='none').mean(1)*weight).sum()
        history.append(loss.detach())
        if step!=100:
            loss.backward()
            opt.step()
    trace=torch.stack(history).cpu()
    assert trace.isfinite().all()
    g.cpu().eval()
    return trace.tolist()


def fit(t):
    dest=ROOT/f'fit/task{t}.pt'
    if dest.with_suffix('.json').exists():
        checked(dest)
        return
    dest.parent.mkdir(exist_ok=True,parents=True)
    data=load('train',t)
    sources=[data.src]
    models,ready={},{}
    for k in METHODS:
        g=gates.build(torch.from_numpy(data.w),torch.from_numpy(data.b),1.)
        ref=g.prepare(view(data,k))
        if k=='E':
            old=original_gate(t)
            g.pca_center.copy_(old['pca_center'])
            g.pca_basis.copy_(old['pca_basis'])
        else:
            mu,basis,_=shared_pca(ref)
            g.pca_center.copy_(mu)
            g.pca_basis.copy_(basis[:,:g.pca_basis.shape[1]])
        models[k]=g
        ready[k]=blank_capture(ref)
    seen=np.zeros(len(data.stage.image_ids),int)
    fold_scores=[]
    for f in range(7):
        u=load('train',t,f)
        sources.append(u.src)
        images=np.flatnonzero(np.isin(data.stage.image_ids,u.stage.image_ids))
        own,people,rows=capture_rows(data.stage,u.stage,images)
        seen[images]+=1
        predictions=[]
        for k in METHODS:
            s=view(u,k)
            pred=s.cls[s.score_rows,0].double().numpy()@u.w[0].T+u.b[0]
            predictions.append(pred)
            prepared=prepare(s,(u.w,u.b),models[k],u.q,'all')
            ready[k].aligned[people]=prepared.aligned[rows]
            ready[k].reference[people]=prepared.reference[rows]
            ready[k].image_means[images]=prepared.image_means[own]
        y=u.stage.targets.numpy()
        assert y.any(0).all()
        fold_scores.append(dict(zip(METHODS,batch_map(np.stack(predictions),y).tolist())))
        print('task',t,'held-out',f,len(people),'people',flush=True)
    assert (seen==1).all()
    archive=PREV/f'formal/fit/task{t}.pt'
    checked(archive)
    orig=torch.load(archive,map_location='cpu',weights_only=True)['E']
    tr={}
    for k in METHODS:
        tr[k]=train_gate(models[k],ready.pop(k),data.stage.targets)
        if k=='E':
            err=max((models[k].state_dict()[q]-v).abs().max().item() for q,v in orig.items())
            print('E gate max parameter difference',err,flush=True)
            assert err<1e-6
            models[k]=model_for(orig)
        print(t,k,tr[k][-1],flush=True)
    train.save_atomic(dest,{k:g.state_dict() for k,g in models.items()})
    write_json(dest.with_suffix('.json'),dict(task=t,sha256=sha256_file(dest),sources=sources,
               images=len(seen),people=len(data.stage.targets),heldout=fold_scores,
               gate_error=err,bce=tr))


if __name__=='__main__':
    init()
    parser=argparse.ArgumentParser()
    parser.add_argument('task',type=int)
    fit(parser.parse_args().task)
