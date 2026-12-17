"""Check old E exactly, then evaluate paired interventions under one validation lock."""
from dataclasses import asdict
from itertools import combinations
import sys
import numpy as np
import torch

from multi_lane.track_a.runner import compute_metrics, TASK_SIZES
from scripts.emotic.guard_data import (ROOT,PREV,ARMS,init,checked,feature,weights,
                                        store,read,write_json,sha256_file,name)
from scripts.emotic.guard_fit import load,view,METHODS,model_for,prepare
from scripts.emotic.pcps_eval import fixed_logits,exchange,rank,groups,comparison

SEAL=ROOT/'validation_seal.json'
OUT=ROOT/'predictions'


@torch.no_grad()
def predict(split,t):
    dest=OUT/split/f'task{t}.npz'
    if split=='test':
        assert SEAL.exists()
    if dest.with_suffix('.json').exists():
        checked(dest)
        return
    path=ROOT/f'fit/task{t}.pt'
    gate_sha=checked(path)['sha256']
    models=torch.load(path,map_location='cpu',weights_only=True)
    d=load(split,t)
    old=PREV/f'formal/predictions/{split}/task{t}.npz'
    checked(old)
    with np.load(old) as prev:
        np.testing.assert_array_equal(d.stage.sample_ids,prev['ids'])
        np.testing.assert_array_equal(d.stage.targets.numpy(),prev['targets'])
        out={k:prev[k] for k in ('ids','targets','images','face','pairs','F','RawPCPS')}
        expected=prev['E']
    original=model_for(models['E'])
    for k in METHODS:
        g=model_for(models[k])
        s=view(d,k)
        heads=(d.w,d.b)
        prep=prepare(s,heads,g,d.q,'all')
        pred,weight=g.forward_prepared(prep)
        out[k]=pred.numpy()
        out['raw_'+k]=torch.nn.functional.linear(s.cls[s.score_rows,0].double(),
                              g.head_weights[0],g.head_biases[0]).numpy()
        out['fixed_'+k]=fixed_logits(s,g)
        if k=='E':
            np.testing.assert_allclose(expected,out['E'],atol=1e-9,rtol=0.)
        else:
            out['original_gate_'+k]=original.forward_prepared(prep)[0].numpy()
            counter=exchange(s,heads,d.q,g,weight)
            np.testing.assert_array_equal(counter['pairs'],out['pairs'])
            out['swap_'+k]=counter['swap']
    assert all(np.isfinite(out[k]).all() for k in METHODS)
    store(dest,dict(task=t,split=split,gate_sha=gate_sha,sources=d.src,
          replay_error=float(np.abs(expected-out['E']).max())),**out)
    print(split,t,'confirmed original E and all seven arms',flush=True)


def report(split):
    dest=OUT/split
    keys=[*METHODS,'F','RawPCPS',*['raw_'+k for k in METHODS],
          *['fixed_'+k for k in METHODS],*['original_gate_'+k for k in ARMS]]
    swaps=['swap_'+k for k in ARMS]
    parts={k:[] for k in keys+swaps}
    history=[]
    for t in range(8):
        p=dest/f'task{t}.npz'
        checked(p)
        with np.load(p) as data:
            same=['ids','images','face','pairs','targets']
            if t==0:
                common={k:data[k] for k in same}
            for k in same:
                np.testing.assert_array_equal(data[k],common[k])
            for k in parts:
                parts[k].append(data[k])
        n=sum(TASK_SIZES[:t+1])
        keep=common['targets'][:,:n].any(1)
        y=common['targets'][keep,:n]
        images=common['images'][keep]
        pairs=np.asarray([p for people in groups(images).values() for p in combinations(people,2)],int)
        scores={k:np.concatenate(parts[k],axis=1)[keep] for k in keys}
        metrics={k:asdict(compute_metrics(t,torch.from_numpy(a).float().sigmoid(),
                     torch.from_numpy(y),.5)) for k,a in scores.items()}
        ranking={k:rank(z,y,images,pairs) for k,z in scores.items()}
        pp=common['pairs']
        valid=keep[pp].all(1)
        equal=(np.cumsum(keep)-1)[pp[valid]]
        match={k:rank(z,y,images,equal) for k,z in scores.items()}
        for k in swaps:
            match[k]=rank(np.concatenate(parts[k],axis=2)[valid],y,images,equal,True)
        conflict=np.zeros(len(y),bool)
        conflict[pairs[(y[pairs[:,0]]!=y[pairs[:,1]]).any(1)].flatten()]=True
        face=common['face'][keep]
        sizes=groups(images)
        count=np.array([len(sizes[v]) for v in images])
        subsets={k:comparison(scores,y,v) for k,v in dict(single=count==1,two=count==2,many=count>=3,
                    conflict=conflict,reliable=face,missing=~face).items()}
        history.append(dict(task=t,metrics=metrics,rank=ranking,matched=match,slices=subsets))
    summary={k:dict(final_mAP=history[-1]['metrics'][k]['mAP'],
                     average_mAP=float(np.mean([stage['metrics'][k]['mAP'] for stage in history]))) for k in keys}
    ref=read(PREV/f'formal/predictions/{split}/prefix8.json')
    for k in ('E','F'):
        for field in summary[k]:
            assert abs(summary[k][field]-ref['methods'][k][field])<1e-6
    write_json(dest/'prefix8.json',dict(methods=summary,stages=history))
    text=['# PCPS frozen Full · B5-C3 · seed 1 · '+split,'',
          '|Method|Last mAP|Avg mAP|Last vs E|Avg vs E|cF1|oF1|Same-image ranking|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in keys:
        last,avg=summary[k]['final_mAP'],summary[k]['average_mAP']
        a=history[-1]['metrics'][k]
        rankval=history[-1]['rank'][k]['accuracy']
        text.append(f"|{k}|{last:.4f}|{avg:.4f}|{last-summary['E']['final_mAP']:+.4f}|{avg-summary['E']['average_mAP']:+.4f}|{a['cF1']:.3f}|{a['oF1']:.3f}|{rankval:.3f}|")
    (dest/'summary.md').write_text('\n'.join(text)+'\n')
    print('\n'.join(text[:13]),flush=True)


def manifest():
    files=[ROOT/'config.json', ROOT/'folds.json',OUT/'val/prefix8.json']
    for t in range(8):
        gate=ROOT/f'fit/task{t}.pt'
        pred=OUT/f'val/task{t}.npz'
        assert checked(pred)['gate_sha']==checked(gate)['sha256']
        for f in range(-1,7):
            w=weights(t,f)
            info=checked(w)
            assert len(info['epochs'])==30 and info['origin']==read(ROOT/'config.json')['checkpoints'][name(f)][t]
            p=feature('train',t,f)
            assert checked(p)['weights']==info['sha256']
            files.extend([w,w.with_suffix('.json'),p.with_suffix('.json')])
        val=feature('val',t,-1)
        assert checked(val)['weights']==checked(weights(t,-1))['sha256']
        for p in (gate,pred,val):
            files.extend([p,p.with_suffix('.json')])
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in files}


def seal():
    timing={}
    for f in range(-1,7):
        meta=[checked(weights(t,f)) for t in range(8)]
        history=[h for m in meta for h in m['epochs']]
        updates=sum(h['updates'] for h in history)
        assert updates==13950 and all(np.isfinite(h['loss']).all() for h in history)
        timing[name(f)]=dict(updates=updates,epochs=len(history),seconds=sum(m['training_seconds'] for m in meta),
                             peak_mib=max(m['peak_mib'] for m in meta))
    write_json(ROOT/'training_cost.json',timing)
    if SEAL.exists():
        assert read(SEAL)==manifest()
    else:
        write_json(SEAL,manifest())
    print('Verified 64 checkpoints, 8 independent fits for every gate and Validation seal',flush=True)


if __name__=='__main__':
    init()
    action=sys.argv[1]
    if action=='seal':
        report('val')
        seal()
    elif action=='report':
        assert read(SEAL)==manifest()
        report('test')
    else:
        assert action in ('val','test')
        predict(action,int(sys.argv[2]))
