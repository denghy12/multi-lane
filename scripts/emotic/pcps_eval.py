"""Per-person counterfactuals, cumulative metrics and within-image attribution."""
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import compute_metrics, CLASS_ORDER, TASK_SIZES, task_indices
from scripts.emotic.pcps_capture import ROOT, checked, store, ARCHIVE, write_json, read, sha256_file, path_for
from scripts.emotic.pcps_fit import ARMS, compose, prepare, read_data, model_for
from scripts.emotic.d9_direction_permutation import batch_map

METHODS=(*ARMS,'RawOld','RawPCPS','RawZero','FixedOld','FixedPCPS','Zero','FixedZero')
COMPARISONS=[('F','E'),('D','B'),('C','A'),('F','G'),('B','A'),('D','C'),
             ('F','Constant'),('F','BodyOnly'),('F','Late')]


def fixed_logits(stage,model):
    # These are protocol weights, independent of the OOF gate's softmax prior.
    keys = stage.reliable.long()
    w = model.head_weights
    fixed = w.new_tensor([[.80, .20, 0.], [.64, .16, .20]])[keys]
    native = torch.einsum('nvd,vcd->nvc',stage.cls[stage.score_rows].double(),w)+model.head_biases
    return (native*fixed[:,:,None]).sum(1).numpy()


def exchange(stage, heads, q, model, original_gate):
    # For the same deterministic scene and same face mask, swapping just the
    # query conditions is identical to exchanging pre-PAF Full rows. Duplicate
    # each roster once per pair so three-person images get independent trials.
    src,swapped,owners,pairs,score,pair_images=[],[],[],[],[],[]
    offsets=np.r_[0,np.cumsum(stage.counts)]
    to_score={r:i for i,r in enumerate(stage.score_rows.tolist())}
    valid=stage.roster_reliable.numpy()
    for im,(start,end) in enumerate(zip(offsets,offsets[1:])):
        for a,b in combinations(range(start,end),2):
            if a not in to_score or b not in to_score or valid[a]!=valid[b]:
                continue
            j=len(src)
            score.extend((j+a-start,j+b-start))
            src.extend(range(start,end))
            swapped.extend(range(start,end))
            swapped[j+a-start],swapped[j+b-start]=b,a
            owners.extend([len(pairs)]*(end-start))
            pair_images.append(im)
            pairs.append([to_score[a],to_score[b]])
    ix=np.asarray(src)
    xyz=stage.cls[ix].clone()
    xyz[:,0]=stage.cls[swapped,0]
    own=torch.tensor(owners)
    rows=torch.tensor(score)
    rep=replace(stage,cls=xyz,roster_inverse=own,score_rows=rows,roster_reliable=stage.roster_reliable[ix],
                reliable=stage.roster_reliable[ix][rows],inverse=own[rows],image_ids=stage.image_ids[pair_images])
    updated=prepare(rep,heads,model,q[ix],'all')
    swapped_prediction=model.forward_prepared(updated)[0]
    frozen=model._readout(updated,original_gate[pair_images])
    return dict(pairs=np.asarray(pairs), swap=swapped_prediction.numpy().reshape(len(pairs),2,-1),
                swap_fixed=frozen.numpy().reshape(len(pairs),2,-1))


@torch.no_grad()
def predict(split,t,check=False):
    dest=ROOT/('diagnostic' if check else 'predictions')/split/f'task{t}.npz'
    if not check and dest.with_suffix('.json').exists():
        checked(dest)
        return
    d=read_data(split,t,archive_only=check)
    p=ROOT/('audit' if check else 'fit')/f'task{t}.pt'
    tag=checked(p)
    states=torch.load(p,map_location='cpu',weights_only=True)
    labels=d.stage.targets.numpy()
    out=dict(ids=d.stage.sample_ids,targets=labels,images=d.stage.image_ids[d.stage.inverse.numpy()],
             face=d.stage.reliable.numpy())
    for name in (('E','B') if check else ARMS):
        stage,heads=compose(d,name)
        g=model_for(states[name])
        np.testing.assert_array_equal(g.head_weights.numpy(),heads[0])
        np.testing.assert_array_equal(g.head_biases.numpy(),heads[1])
        pre=prepare(stage,heads,g,d.q,ARMS[name][2])
        scores,weights=g.forward_prepared(pre)
        out[name]=scores.numpy()
        if name in ('E','F'):
            key='Old' if name=='E' else 'PCPS'
            out['Raw'+key]=torch.nn.functional.linear(stage.cls[stage.score_rows,0].double(),g.head_weights[0],g.head_biases[0]).numpy()
            out['Fixed'+key]=g.prepare(stage).reference.numpy() if check else fixed_logits(stage,g)
            if name=='F' or check:
                out.update(exchange(stage,heads,d.q,g,weights))
            if name=='F':
                zero,_=compose(d,name,zero=True)
                out['RawZero']=torch.nn.functional.linear(zero.cls[zero.score_rows,0].double(),g.head_weights[0],g.head_biases[0]).numpy()
                out['FixedZero']=fixed_logits(zero,g)
                out['Zero']=g.forward_prepared(prepare(zero,heads,g,d.q,'all'))[0].numpy()
    with np.load(ARCHIVE/f'formal/{split}_predictions.npz') as old:
        loc={key:i for i,key in enumerate(old['roster_ids'])}
        ref=old['G'][[loc[key] for key in out['ids']]][:,list(task_indices(t))]
        np.testing.assert_allclose(ref,out['E'],atol=2e-6,rtol=0)
    if not check:
        trace=d.z['attention']
        ref=d.z['baseline_attention']
        diff=trace[:,:,1:]-ref[:,:,1:]
        out.update(offset_ratio=d.z['offset'].mean(1),cls_mass=trace[:,:,0].mean(1),
                   patch_l1=np.abs(diff).sum(-1).mean(1))
    store(dest,dict(split=split,task=t,fit=tag['sha256'],sources=d.src),**out)
    print('Predicted',split,t,'pairs',len(out['pairs']),flush=True)


def groups(images):
    by={}
    for i,key in enumerate(images):
        by.setdefault(key,[]).append(i)
    return by


def rank(scores,y,images,pairs,swapped=False):
    i,j=pairs.T
    signs=y[i].astype(float)-y[j]
    valid=np.abs(signs)
    keep=valid.any(1)
    delta=scores[:,0]-scores[:,1] if swapped else scores[i]-scores[j]
    correct=0.5+0.5*np.sign(delta*signs)
    count=valid.sum(1)
    _,owner=np.unique(images[i[keep]],return_inverse=True)
    if not len(owner):
        return dict(images=0,pairs=0,comparisons=0,accuracy=None)
    means=np.bincount(owner,(correct*valid).sum(1)[keep])/np.bincount(owner,count[keep])
    return dict(images=len(means),pairs=int(keep.sum()),comparisons=int(count.sum()),
                accuracy=float(means.mean()*100))


def comparison(z,y,keep,offset=0):
    active=np.flatnonzero(y[keep].sum(0)>0)
    excluded=[CLASS_ORDER[c+offset] for c in range(y.shape[1]) if c not in active]
    maps={}
    if len(active):
        pred=np.stack([v[keep][:,active] for v in z.values()])
        maps=dict(zip(z, map(float,batch_map(pred,y[keep][:,active]))))
    return dict(people=int(keep.sum()),excluded=excluded,mAP=maps)


def report(split,upto,check=False):
    parent=ROOT/('diagnostic' if check else 'predictions')/split
    stages=[]
    merged={}
    for t in range(upto+1):
        path=parent/f'task{t}.npz'
        checked(path)
        with np.load(path) as a:
            entry=dict(a)
        if t==0:
            base=entry
        else:
            for k in ('ids','images','face','targets','pairs'):
                np.testing.assert_array_equal(entry[k],base[k])
        keys=('E','B','RawOld','FixedOld') if check else METHODS
        for key in (*keys,'swap','swap_fixed'):
            merged[key]=np.concatenate([merged[key],entry[key]],axis=-1) if t else entry[key]
        n=sum(TASK_SIZES[:t+1])
        keep=base['targets'][:,:n].any(1)
        y=base['targets'][keep,:n]
        z={k:merged[k][keep] for k in keys}
        images=base['images'][keep]
        mask=base['face'][keep]
        rosters=groups(images)
        pairs=np.array([p for rows in rosters.values() for p in combinations(rows,2)],int).reshape(-1,2)
        different=np.any(y[pairs[:,0]]!=y[pairs[:,1]],axis=1)
        conflict=np.zeros(len(y),bool)
        conflict[pairs[different].reshape(-1)]=True
        pp=base['pairs']
        valid=keep[pp].all(1)
        same=(np.cumsum(keep)-1)[pp[valid]]
        good=(y[same[:,0]]!=y[same[:,1]]).any(1)
        size=np.asarray([len(rosters[i]) for i in images])
        slices={}
        for key,selected in dict(single=size==1,two=size==2,many=size>=3,conflict=conflict,
                                 reliable=mask,missing=~mask).items():
            slices[key]=dict(images=len(set(images[selected])),**comparison(z,y,selected))
        stats={k:asdict(compute_metrics(t,torch.as_tensor(v,dtype=torch.float32).sigmoid(),
                           torch.as_tensor(y),.5)) for k,v in z.items()}
        ranks={k:rank(v,y,images,pairs) for k,v in z.items()}
        restricted={k:rank(v,y,images,same) for k,v in z.items()}
        if not check:
            restricted['raw_swapped']=rank(z['RawPCPS'][same[:,::-1]],y,images,same,True)
        correct='E' if check else 'F'
        donors={}
        chosen={}
        for pos,(a,b) in enumerate(same):
            if good[pos]:
                chosen.setdefault(images[a],pos)
        pos=np.array(list(chosen.values()),int)
        person=same[pos].reshape(-1)
        donors['correct']=z[correct][person]
        for key in ('swap','swap_fixed'):
            trial=merged[key][valid]
            restricted[key]=rank(trial,y,images,same,True)
            donors[key]=trial[pos].reshape(-1,n)
        if not check:
            donors['zero']=z['Zero'][person]
            donors['raw']=z['RawPCPS'][person]
            donors['raw_swapped']=z['RawPCPS'][same[pos,::-1].reshape(-1)]
        trial_map=comparison(donors,y[person],np.ones(len(person),bool))
        start=n-TASK_SIZES[t]
        fresh=comparison({k:v[:,start:] for k,v in z.items()},y[:,start:],y[:,start:].any(1),start)
        stages.append(dict(task=t,metrics=stats,slices=slices,rank=ranks,matched=restricted,
                           matched_mAP=trial_map,current_task=fresh))
    summary={k:dict(final_mAP=stages[-1]['metrics'][k]['mAP'],
                    average_mAP=float(np.mean([s['metrics'][k]['mAP'] for s in stages]))) for k in keys}
    old=read(ARCHIVE/f'formal/{split}_summary.json')
    np.testing.assert_allclose([s['metrics']['E']['mAP'] for s in stages],
                               [s['metrics']['G']['mAP'] for s in old['stages'][:upto+1]],atol=.001,rtol=0)
    if not check:
        for a,b in COMPARISONS:
            summary[a+'-'+b]={k:summary[a][k]-summary[b][k] for k in summary[a]}
        for gross,partial in [('F-E','D-B'),('D-B','C-A')]:
            summary[f'({gross})-({partial})']={k:summary[gross][k]-summary[partial][k] for k in summary[gross]}
    out=parent/f'prefix{upto+1}.json'
    protocol = dict(fixed_weights='legacy gate prior' if check else [[.80,.20,0.],[.64,.16,.20]])
    write_json(out,dict(methods=summary,stages=stages,**protocol))
    print(out,summary,flush=True)


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    split=sys.argv[1]
    if split=='check':
        for t in range(8):
            predict('val',t,True)
        report('val',7,True)
    else:
        t=int(sys.argv[2])
        if split=='test':
            assert (ROOT/'validation_seal.json').is_file()
        predict(split,t)
        if split=='val':
            report(split,t)
