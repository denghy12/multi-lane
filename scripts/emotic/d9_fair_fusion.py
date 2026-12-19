"""Extract the same held + cyclic captures as the reference, fit only on held originals."""
import argparse
from pathlib import Path
from functools import partial
import hashlib
import os

import numpy as np
import torch

from multi_lane.track_a.runner import set_seed
from scripts.emotic import d9_full_train_oof_eight_capture as cap
from scripts.emotic import d9_k7_consistent_fit as gates
from scripts.emotic import run_d9_relation_training as train
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_fair_partition import (
    ROOT, BASE, SOURCE, OFFLINE, ANCHOR, MODES, read, sha, require_digest, write_identity, input_paths)
from scripts.emotic.d9_fair_teacher import setup, teacher, ORIGINAL


def paths(m,f,t):
    root=ROOT/m
    branch=root/f'branches/fold{f}'
    ckpt=branch/f'compact_checkpoints/task{t}.pth'
    dest=root/f'capture/fold{f}/train/task{t}.npz'
    return root,branch,ckpt,dest


def identity(m,f,t):
    root,branch,ckpt,dest=paths(m,f,t)
    require_digest(ckpt,read(branch/f'done/task{t}.json')['sha256'])
    return dict(task=t,mode=m,fold=f,weights=sha(ckpt),cohort=sha(branch/f'cohorts/task{t}.json'),
                plan=sha(root/'folds.json'),reference=sha(OFFLINE/f'fit/task{t}.json'))


@torch.inference_mode()
def capture(m,f,t,replay=False):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    set_seed(1,True)
    root,branch,ckpt,dest=paths(m,f,t)
    rec=identity(m,f,t)
    side=dest.with_suffix('.json')
    if side.exists() and not replay:
        assert read(side)['identity']==rec
        require_digest(dest,read(side)['sha256'])
        return
    spec=read(root/'folds.json')
    held=spec['folds'][f]['task_holdouts'][str(t)]
    cohort=read(branch/f'cohorts/task{t}.json')
    assert cohort['holdout']['sample_id_sha256']==hashlib.sha256(
        '\n'.join(sorted(held['holdout_score_ids'])).encode()).hexdigest()
    assert cohort['branch']['positives']==held['train_positives']
    if m=='online' and t==0:
        prior=BASE/f'capture/fold{f}/train.npz'
        seal=read(BASE/'validation_seal.json')['files']
        require_digest(prior,seal[str(prior.relative_to(BASE))])
        assert read(branch/'task0_reuse.json')['source_checkpoint_sha256']==read(
            prior.with_suffix('.json'))['identity']['checkpoint_sha256']
        if not replay:
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                os.link(prior,dest)
            require_digest(dest,sha(prior))
            write_identity(side,dict(identity=rec,sha256=sha(dest),reused=True))
            return
    src=SOURCE if t else ANCHOR
    rel=f'train/task{t}' if t else 'train'
    for ext in ('.npz','.json'):
        require_digest(src/(rel+ext),read(src/'validation_seal.json')['files'][rel+ext])
    full=(cap.source_stage(src,'train',t,'formal') if t else cap.task0.read_stage(src,'train',False))
    keep,roster,names=cap.capture_scope(full,spec,f,'train',t)
    ids,face=full.sample_ids[keep],full.reliable.numpy()[keep]
    data=cap.OriginalImages(input_paths(),'train',ids,face,False)
    assert data.names==names and data.scored_people==len(ids)
    np.testing.assert_array_equal(data.sample_ids,full.roster_ids[roster])
    np.testing.assert_array_equal(data.face_reliable,full.roster_reliable.numpy()[roster])
    cfg=read(branch/('adopted_config.json' if m=='online' and t==0 else f'configs/task{t}.json'))
    model=train.make_model(cfg)
    train.restore(model,train.read_state(ckpt,cfg,t),t)
    model.requires_grad_(False).eval()
    cols=cap.lane_columns((t,))
    weight,bias=[v.numpy() for v in cap.fold_heads(model,cols)]
    if t:
        cls,native=cap.capture_pixels(model,data,cols,False,64,2)
    else:
        cls,native=cap.task0.capture_pixels(model,data,64,2,True)
    pos={p:i for i,p in enumerate(data.sample_ids)}
    ix=np.array([pos[p] for p in ids])
    assert cls.shape==(len(data.sample_ids),3,512) and np.isfinite(cls).all()
    np.testing.assert_allclose(np.linalg.norm(cls,axis=-1),1.,atol=1e-5,rtol=0)
    logits=cap.cpu_readout(cls[ix],face,weight,bias,cols)
    reported=native[ix]
    reported[~face,:,2]=0
    np.testing.assert_allclose(logits,reported,rtol=0,atol=1e-5)
    arrays=dict(image_ids=np.asarray(names),counts=np.asarray([len(row) for row in data.rows]),
                roster_ids=np.asarray(data.sample_ids),roster_reliable=np.asarray(data.face_reliable,dtype=bool),
                cls=cls,sample_ids=ids,targets=full.targets.numpy()[keep],reliable=face,branch_logits=logits,
                head_weight=weight,head_bias=bias)
    if replay:
        with np.load(prior) as old:
            for k,v in arrays.items():
                np.testing.assert_array_equal(old[k],v)
        print('Matched archived Task 0 capture',f,flush=True)
        return
    save_npz(dest,**arrays)
    write_identity(side,dict(identity=rec,sha256=sha(dest),reused=False))
    print('TRAIN captured',m,f,t,len(ids),flush=True)


def fit(m,t):
    setup(m)
    root=ROOT/m
    meta=root/f'G/teacher/task{t}.json'
    require_digest(meta,read(meta.with_suffix('.ok'))['sha256'])
    inputs={}
    for f in range(7):
        path=paths(m,f,t)[-1]
        a=read(path.with_suffix('.json'))
        assert a['identity']==identity(m,f,t)
        require_digest(path,a['sha256'])
        inputs[str(f)]=sha(path.with_suffix('.json'))
    gates.train(t,False,'direct_soft',step=.003,root=root/'G',teacher_loader=partial(teacher.train_q,'G'),
                teacher_record=meta,fold_source=root)
    pt=root/f'G/formal/fit/task{t}.pt'
    record=read(pt.with_suffix('.json'))
    require_digest(pt,record['sha256'])
    with np.load(pt.with_suffix('.npz')) as audit:
        np.testing.assert_array_equal(audit['visual_fold'],audit['teacher_fold'])
    assert record['scored']==read(meta)['people']
    diff=None
    if m=='online' and t==0:
        def state(p):
            require_digest(p,read(p.with_suffix('.json'))['sha256'])
            return torch.load(p,map_location='cpu',weights_only=True)['state']
        a,b=state(pt),state(ORIGINAL/'G/formal/fit/task0.pt')
        diff=max(float((v-b[k]).abs().max()) for k,v in a.items())
        assert diff<1e-8,diff
        print('Task 0 gate max absolute difference',diff,flush=True)
    write_identity(pt.with_suffix('.ok'),dict(inputs=inputs,sha256=sha(pt.with_suffix('.json')),difference=diff))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['fit','capture','replay'])
    p.add_argument('mode',choices=MODES)
    p.add_argument('task',type=int)
    p.add_argument('fold',type=int,nargs='?',default=0)
    args=p.parse_args()
    if args.action=='fit':
        fit(args.mode,args.task)
    else:
        capture(args.mode,args.fold,args.task,args.action=='replay')
