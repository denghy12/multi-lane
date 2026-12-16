"""Extract fresh per-person features only for unseen originals or the full training path."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from multi_lane.track_a.pcps import FULL, LOCAL
from multi_lane.track_a.runner import set_seed, task_indices
from scripts.emotic.pcps_train import (ARCHIVE, BASE, K7, conditions, input_paths, read, require_digest,
                                      sha256_file, train)
from scripts.emotic.d9_image_gate_extract import OriginalImages, pack_images, keep_images
from scripts.emotic.evaluate_d9_relation import write_json

ROOT = BASE/'formal'
ORIGINAL = Path('../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/formal')
ZERO = Path('../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/formal')
K0 = Path('../multi-lane-main-d9-fold-count/output/d9_fold_count/seed1/k7/formal')
NAMES = FULL+LOCAL


def path_for(split, t, f):
    return ROOT/'features'/('full' if f < 0 else f'fold{f}')/split/f'task{t}.npz'


def original_path(split, t, f):
    if split!='train':
        assert f==-1
        return ORIGINAL/f'{split}.npz'
    if f==-1:
        return ORIGINAL/f'train/task{t}.npz' if t else ZERO/'train.npz'
    return K7/f'capture/fold{f}/train/task{t}.npz' if t else K0/f'capture/fold{f}/train.npz'


def scope(split, t, f):
    m = read(ROOT/'folds.json')
    if split!='train':
        assert f==-1
        return None, None
    if f<0:
        a=m['tasks'][str(t)]
        return a['all_image_ids'], a['all_score_ids']
    a=m['folds'][f]['task_holdouts'][str(t)]
    return a['holdout_images'], a['holdout_score_ids']


def store(path, meta, **arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream,**arrays)
    tmp.replace(path)
    write_json(path.with_suffix('.json'),dict(meta,sha256=sha256_file(path)))


def checked(path):
    record = read(path.with_suffix('.json'))
    require_digest(path,record['sha256'])
    return record


@torch.no_grad()
def capture(split, t, f, smoke=False):
    if split=='test' and not (ROOT/'validation_seal.json').exists():
        raise RuntimeError('Seal validation before Test')
    dest = path_for(split,t,f) if not smoke else BASE/'smoke/capture.npz'
    arm = 'full' if f==-1 else f'fold{f}'
    runs=ROOT/'branches'/arm
    cfg=read(runs/'config.json')
    checkpoint = runs/('epoch_recovery/latest.pth' if smoke else f'compact_checkpoints/task{t}.pth')
    weights_sha=sha256_file(checkpoint)
    if dest.with_suffix('.json').exists() and not smoke:
        assert checked(dest)['weights_sha']==weights_sha
        return
    state=train.read_state(checkpoint,cfg,t)
    if not smoke:
        assert len(state['history'])==30 and all(not h['skipped'] for h in state['history'])
    canonical=original_path(split,t,f)
    meta=checked(canonical)
    expected,_=scope(split,t,f)
    with np.load(canonical) as a:
        names=a['image_ids']
        keep=np.isin(names,expected) if expected is not None else np.ones(len(names),bool)
        if expected is not None:
            assert set(names[keep])==set(expected)
        if smoke:
            keep[np.flatnonzero(keep)[15:]]=False
        select=np.repeat(keep,a['counts'])
        people=a['roster_ids'][select]
        reliable=a['roster_reliable'][select]
    data=OriginalImages(input_paths(),split,np.array([],str),np.array([],bool),False,
                        original_ids=names[keep].tolist())
    np.testing.assert_array_equal(data.sample_ids,people)
    np.testing.assert_array_equal(data.face_reliable,reliable)
    table,digest=conditions(split)
    crops=torch.from_numpy(np.stack([table[p] for p in people]))
    np.testing.assert_array_equal(crops[:,1].numpy().any(1),reliable)
    set_seed(1,True)
    net=train.make_model(cfg)
    train.restore(net,state,t)
    net.eval()
    loader=DataLoader(data,batch_sampler=pack_images(map(len,data.rows),32),
                      num_workers=1,collate_fn=keep_images,worker_init_fn=train.single_thread_worker)
    cols=list(task_indices(t))
    payload={k:[] for k in NAMES}
    probe=split!='train' or smoke
    if probe:
        payload.update(zero=[],attention=[],offset=[],baseline_attention=[])
    cursor=0
    for groups in loader:
        ids,full,person,face,flags=zip(*groups)
        index=torch.repeat_interleave(torch.arange(len(ids)),torch.tensor(list(map(len,flags))))
        pixels=torch.stack(full)[index]
        person,face,flags=map(torch.cat,(person,face,flags))
        for start in range(0,len(index),32):
            sl=slice(start,start+32)
            n=len(flags[sl])
            x=dict(full=pixels[sl].cuda(),person=person[sl].cuda(),face=face[sl].cuda(),
                   condition=crops[cursor:cursor+n].cuda(),evidence_face_reliable=flags[sl].cuda())
            with torch.autocast('cuda'):
                trace={} if probe else None
                z=net.scene(x['full'],x['condition'],x['evidence_face_reliable'],[t],trace=trace)
                for v in LOCAL:
                    z[v]=net.branches[v].encode_lanes(x[v],False)
                if probe:
                    ref={}
                    z['zero']=net.scene(x['full'],x['condition'],x['evidence_face_reliable'],[t],
                                        variants=('full',),zero=True,trace=ref)['full']
                    payload['attention'].append(trace['attention'][0].cpu().numpy())
                    payload['baseline_attention'].append(ref['attention'][0].cpu().numpy())
                    payload['offset'].append(trace['relative_offset'][0].cpu().numpy())
                for key,value in z.items():
                    payload[key].append(value[:,0].cpu().numpy())
            cursor+=n
    assert cursor==len(people)
    arrays={k:np.concatenate(v) for k,v in payload.items()}
    for name in NAMES:
        np.testing.assert_allclose(np.linalg.norm(arrays[name],axis=1),1.,atol=1e-5)
    store(dest,dict(task=t,fold=f,split=split,weights_sha=weights_sha,archived_sha=meta['sha256'],
                    condition_sha=digest,names=list(NAMES),people=cursor),
          ids=people, face_mask=reliable,
          weights=np.stack([net.branches[v].head.weight[cols].cpu().numpy() for v in NAMES]),
          biases=np.stack([net.branches[v].head.bias[cols].cpu().numpy() for v in NAMES]),**arrays)
    print('Captured',split,t,arm,cursor,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['train','val','test'])
    parser.add_argument('task',type=int)
    parser.add_argument('fold',type=int)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    capture(args.split,args.task,args.fold,args.smoke)
