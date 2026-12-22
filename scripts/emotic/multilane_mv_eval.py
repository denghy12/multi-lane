"""Score independent MULTI-LANE crops with mean and Validation-selected late fusion."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from multi_lane.track_a.runner import (average_precision, compute_metrics, dataset_view, seen_indices,
                                       task_indices, TASK_SIZES)
from multi_lane.track_a.r1_crossvit_experiment import read, write, single_thread_worker
from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.run_r1_frozen_cross_view import input_paths
from scripts.emotic.multilane_mv import native_model, load_state, SCENE, MATCH, ROOT, CLIP_SHA

TEA = Path('../multi-lane-main-d9-protected-fixed-20261117/output/d9_protected_fixed/seed1_20261117/fixed')
PAPER = Path('../multi-lane-main-d9-vi-repair/output/d9_vi_repair/seed1/formal')
NOCVC = Path('../multi-lane-main-d9-k7-nocvc/output/d9_k7_nocvc/seed1/correction/formal/b5nocvc')
OUT = ROOT/'results'
SEAL = OUT/'validation_seal.json'
METHODS = ('scene','body','mean','weighted','tea_scene','no_cvc','ours')


def check(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f'Input digest changed: {path}')


def fuse(x, reliable, weights):
    """x is person by class by view. Use a single nonnegative vector per head."""
    w = np.asarray(weights, dtype=np.float64)
    if (w.shape!=(3,) or not np.isfinite(w).all() or w.min()<0 or w[:2].sum()<=0 or
            not np.isclose(w.sum(),1.0)):
        raise ValueError('Expected simplex weight vector with a fallback')
    a = np.broadcast_to(w,(len(x),3)).copy()
    a[~reliable,2] = 0
    a /= a.sum(axis=1,keepdims=True)
    return (np.einsum('ncv,nv->nc',x,a)).astype(np.float32)


def score(p,y):
    return 100*float(np.mean([average_precision(a,b) for a,b in zip(p.T,y.T)]))


def select(x, reliable, y):
    # Labels of this head only, on the current Validation prefix. No future labels.
    candidates = []
    for s in range(21):
        for b in range(21-s):
            if s+b==0:
                continue
            w = np.array([s,b,20-s-b],dtype=float)/20
            value = score(fuse(x,reliable,w),y)
            candidates.append((value,-float(w@w),w.tolist()))
    return max(candidates)[2]


def ranking(ids,y,preds):
    """Average pairs within each label, labels within each image, then images."""
    groups = {}
    for j,key in enumerate(ids):
        img,sep,_ = str(key).rpartition('#person=')
        if not sep:
            raise ValueError('Missing person ID')
        groups.setdefault(img,[]).append(j)
    stacked = np.stack(list(preds.values()))
    rows, names, pairs = [],[],0
    for name,ix in sorted(groups.items()):
        if len(ix)<2:
            continue
        labels = y[ix]
        cols = np.flatnonzero(labels.max(0)!=labels.min(0))
        if not len(cols):
            continue
        by_class = []
        for c in cols:
            z = stacked[:,ix,c]
            pos = labels[:,c].astype(bool)
            delta = z[:,pos,None]-z[:,None,~pos]
            pairs += delta.shape[1]*delta.shape[2]
            by_class.append(((delta>0)+.5*(delta==0)).mean((1,2)))
        rows.append(np.mean(by_class,axis=0)*100)
        names.append(name)
    return np.array(names),np.asarray(rows),pairs


def load_full(root, split, t):
    base = root/'evaluation'/split/f'task{t}'
    meta = read(base.with_suffix('.json'))
    check(base.with_suffix('.npz'),meta['scores_sha256'])
    check(root/'config.json',meta['protocol']['config_sha256'])
    with np.load(base.with_suffix('.npz')) as a:
        assert list(a['view_order']) == ['full','person','face']
        assert tuple(a['task_sizes']) == TASK_SIZES[:t+1]
        return a['sample_ids'],a['targets'],a['reliable'],a['branch_logits'][:,:,0].copy()


def align(keys, values, labels, ids, y):
    lookup = {k:i for i,k in enumerate(keys)}
    if len(lookup)!=len(keys) or len(set(ids)) != len(ids):
        raise ValueError('Duplicate target ID')
    rows = np.array([lookup[k] for k in ids])
    np.testing.assert_array_equal(labels[rows,:y.shape[1]],y)
    return values[rows,:y.shape[1]]


def reference(split, t, ids, y, mask):
    from scripts.emotic.d9_direction_permutation import batch_map
    out = {}
    fixture = PAPER/f'{split}_predictions.npz'
    meta = read(PAPER/f'{split}_summary.json')
    check(fixture,meta['prediction_sha256'])
    with np.load(fixture) as a:
        out['ours'] = align(a['roster_ids'],a['G'],a['targets26'],ids,y)
    np.testing.assert_allclose(batch_map(out['ours'][None],y)[0],meta['stages'][t]['metrics']['G']['mAP'],atol=1e-7)
    archive = NOCVC/f'{split}_predictions/task{t}.npz'
    baseline = read(NOCVC/f'{split}_metrics.json')['stages'][t]
    check(archive,baseline['prediction_sha256'])
    with np.load(archive) as a:
        np.testing.assert_array_equal(a['sample_ids'],ids)
        np.testing.assert_array_equal(a['reliable'],mask)
        np.testing.assert_array_equal(a['targets'],y)
        out['no_cvc'] = a['corrected']
    np.testing.assert_allclose(batch_map(out['no_cvc'][None],y)[0],baseline['metrics']['corrected']['mAP'],atol=1e-7)
    other_ids, other_y, other_mask, tea = load_full(TEA,split,t)
    np.testing.assert_array_equal(other_ids,ids)
    np.testing.assert_array_equal(other_mask,mask)
    np.testing.assert_array_equal(other_y,y)
    out['tea_scene'] = tea
    return out


def configuration():
    scene = read(SCENE/'config.json')
    full = scene['branches']['full']
    assert full['adapter_mode']=='disabled' and full['r1_kind']=='native' and scene['protect_branches']
    assert scene['seed']==1 and scene['precision']=='bf16' and scene['batch_size']==64 and scene['epochs']==30
    assert read(MATCH/'config.json')['clip_checkpoint_sha256']==CLIP_SHA
    digests={}
    for view in ('person','face'):
        folder=ROOT/'formal'/view
        assert read(folder/'complete.json') == dict(tasks=8,epochs=30,view=view)
        for t in range(8):
            m=read(folder/f'task{t}.json')
            assert len(m['history'])==30
            check(folder/f'task{t}.pth',m['sha256'])
            digests[f'{view}_{t}']=m['sha256']
            report = read(SCENE/'history'/f'task{t}.json')
            assert report['coverage']==read(MATCH/'history'/f'task{t}.json')['coverage']
            assert all(r['examples']==s['people'] and r['valid_face']==s['valid_face']
                       for r,s in zip(report['epochs'],m['history']))
    return dict(checkpoints=digests,scene_config=sha256_file(SCENE/'config.json'),
                eval_code=sha256_file(Path(__file__)),train_code=sha256_file(Path(__file__).with_name('multilane_mv.py')),
                sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())


def load_seal():
    seal=read(SEAL)
    if seal['config']!=configuration():
        raise ValueError('Frozen protocol or input changed')
    for name,digest in seal['files'].items():
        check(OUT/'val'/name,digest)
    return seal


def infer(split,view,smoke=False):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    if split=='test':
        if smoke:
            raise ValueError('Smoke is Validation only')
        load_seal()
    folder = ROOT/('smoke' if smoke else 'formal')/view
    out = folder/split
    out.mkdir(exist_ok=True)
    cfg = read(folder/'config.json')
    model=native_model()
    src=build_joint_source(input_paths(),split)
    for t in range(cfg['tasks']):
        state=folder/f'task{t}.pth'
        m=read(folder/f'task{t}.json')
        check(state,m['sha256'])
        load_state(model,state,t,cfg)
        model.eval()
        data=dataset_view(src,seen_indices(t),include_sample_id=True)
        if smoke:
            data=Subset(data,range(16))
        loader=DataLoader(data,batch_size=64,num_workers=4,worker_init_fn=single_thread_worker)
        all_logits, all_ids, targets, faces=[],[],[],[]
        with torch.inference_mode():
            for images,labels,ids in loader:
                with torch.autocast('cuda',dtype=torch.float16):
                    logits=model.seen_logits(images[view].cuda())
                all_logits.append(logits.float().cpu())
                targets.append(labels)
                all_ids.extend(ids)
                faces.append(images['evidence_face_reliable'])
        logits=torch.cat(all_logits)
        assert torch.isfinite(logits).all()
        ids,y,mask,scene=load_full(SCENE,split,t)
        np.testing.assert_array_equal(ids[:len(data)],all_ids)
        np.testing.assert_array_equal(y[:len(data)],torch.cat(targets).numpy())
        np.testing.assert_array_equal(mask[:len(data)],torch.cat(faces).numpy())
        path=out/f'task{t}.npz'
        np.savez_compressed(path,ids=all_ids,y=torch.cat(targets).numpy(),mask=torch.cat(faces).numpy(),
                            logits=logits.numpy(),checkpoint=m['sha256'])
        write(path.with_suffix('.json'),dict(digest=sha256_file(path),n=len(data)))
        print(view,split,t,len(data),'checked',flush=True)


def classify(split):
    if split=='val':
        weights=[]
        cfg=configuration()
    else:
        seal=load_seal()
        weights=seal['weights']
        cfg=seal['config']
    out=OUT/split
    out.mkdir(parents=True,exist_ok=True)
    history=[]
    for t in range(8):
        ids,y,mask,scene=load_full(SCENE,split,t)
        cols=[scene]
        for v in ('person','face'):
            p=ROOT/'formal'/v/split/f'task{t}.npz'
            check(p,read(p.with_suffix('.json'))['digest'])
            with np.load(p) as a:
                assert str(a['checkpoint'])==cfg['checkpoints'][f'{v}_{t}']
                for field,expected in [('ids',ids),('y',y),('mask',mask)]:
                    np.testing.assert_array_equal(a[field],expected)
                cols.append(a['logits'])
        raw=np.stack(cols,axis=2)
        probs=np.stack([torch.from_numpy(z).float().sigmoid().numpy() for z in cols],axis=2)
        active=list(task_indices(t))
        if split=='val':
            weights.append(select(probs[:,active],mask,y[:,active]))
        fused=np.concatenate([fuse(probs[:,list(task_indices(j))],mask,weights[j])
                              for j in range(t+1)],axis=1)
        p=dict(scene=probs[:,:,0],body=probs[:,:,1],mean=fuse(probs,mask,[1/3]*3),weighted=fused)
        ref=reference(split,t,ids,y,mask)
        p.update({k:torch.from_numpy(v).float().sigmoid().numpy() for k,v in ref.items()})
        metrics={k:score(p[k],y) for k in METHODS}
        for k in METHODS:
            official=compute_metrics(t,torch.from_numpy(p[k]),torch.from_numpy(y),.5)
            np.testing.assert_allclose(metrics[k],official.mAP,atol=1e-9)
        history.append(dict(stage=t+1,people=len(y),classes=y.shape[1],reliable=int(mask.sum()),
                            **metrics))
        np.savez_compressed(out/f'task{t}.npz',ids=ids,y=y,mask=mask,branch_logits=raw,**p)
        print(split,t,'weights',weights[t],metrics,flush=True)

    # Rank reference logits before sigmoid, as in Table 3. Late-fusion scores
    # are probabilities; do not convert them through a second sigmoid.
    rank_scores=dict(p)
    rank_scores.update(ref)
    images,acc,pairs=ranking(ids,y,{k:rank_scores[k] for k in METHODS})
    expected={'val':(2397,519,4408,53.38704606),'test':(5368,1185,9751,56.07415256)}[split]
    assert (len(y),len(images),pairs)==expected[:3]
    np.testing.assert_allclose(acc[:,-1].mean(),expected[-1],atol=1e-5)
    np.savez_compressed(out/'ranks.npz',images=images,scores=acc,methods=METHODS)
    results={k:dict(Last=history[-1][k],Avg=float(np.mean([r[k] for r in history])),
                    Ranking=float(acc[:,i].mean())) for i,k in enumerate(METHODS)}
    write(out/'metrics.json',dict(summary=results,weights=weights,stages=history,
                                  ranking_images=len(images),pairs=pairs,config=cfg))
    with (out/'stages.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    if split=='val':
        record=dict(config=cfg,weights=weights,
                    files={p.name:sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()})
        if SEAL.exists() and record!=read(SEAL):
            raise RuntimeError('Validation has already been locked with a different result')
        write(SEAL,record)
    else:
        load_seal()
        write(out/'test_audit.json',dict(validation_sha=sha256_file(SEAL),
              files={p.name:sha256_file(p) for p in out.iterdir() if p.name!='test_audit.json'}))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=('person','face','score','references'))
    cli.add_argument('split',choices=('val','test'))
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    if args.action=='references':
        if args.split!='val':
            raise ValueError('Only Validation in preflight')
        for t in range(8):
            ids,y,m,z=load_full(SCENE,'val',t)
            reference('val',t,ids,y,m)
        print('Preflight: all 8 Validation reference prefixes, SHA and mAP OK.')
    elif args.action=='score':
        classify(args.split)
    else:
        infer(args.split,args.action,args.smoke)
