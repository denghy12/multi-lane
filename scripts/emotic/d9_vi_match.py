"""Refit only the fusion weights from the archived sevenfold TRAIN predictions."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_k7_consistent_fit as first_fit
from scripts.emotic import d9_vi_step as previous
from scripts.emotic.d9_vi_step import (BASE, GRID, schedules, teacher, read, write_json,
                                       require_digest, save_npz, _paired_bootstrap)

TARGET = .0045
JOINT = 'joint26'
FIRST = 'b5c3'
TRAIN = (0., .0015, BASE, TARGET, .006, .009, .012)
SIZES = {**previous.SIZES, JOINT: (26,)}
OUT = Path('output/d9_vi_match/seed1')
JOINT_DIR = Path('../multi-lane-main-d9-joint26-vi/output/d9_joint26_vi/seed1')
SEVEN = schedules.SOURCE
STANDARD = previous.OTHER
PRIOR = Path('../multi-lane-main-d9-vi-step/output/d9_vi_step/seed1')
SEAL = OUT/'selection.json'


def configure(p):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    schedules.SIZES[JOINT] = SIZES[JOINT]
    schedules.SOURCE = JOINT_DIR if p == JOINT else SEVEN
    previous.OTHER = JOINT_DIR/'correction/formal' if p == JOINT else STANDARD
    teacher.ROOT = previous.FIRST if p == FIRST else previous.OTHER/p


def directory(p, eta, smoke=False):
    return OUT/('smoke' if smoke else 'gates')/p/f'train_{eta:.4f}'


def gate_path(p, eta, t, smoke=False):
    root = directory(p,eta,smoke)
    if p == FIRST:
        root = root/('smoke' if smoke else 'formal')
    return root/'fit'/f'task{t}.pt'


def train_one(job):
    p, eta, t, smoke = job
    configure(p)
    if SEAL.exists():
        raise ValueError('Cannot train after validation seal')
    dest = gate_path(p,eta,t,smoke)
    info = dest.with_suffix('.json')
    arm = 'G' if p == FIRST else 'strict'
    record = teacher.ROOT/arm/'teacher'/f'task{t}.json'
    meta = read(record)
    if meta['kind'] != 'align' or meta['task'] != t:
        raise ValueError('Unexpected teacher')
    if p == FIRST:
        first_fit.train(t,smoke,'direct_soft',step=eta,root=directory(p,eta,smoke),
                        teacher_loader=partial(teacher.train_q,arm),teacher_record=record)
        with np.load(dest.with_suffix('.npz')) as check:
            np.testing.assert_array_equal(check['teacher_fold'],check['visual_fold'])
        scored = read(info)['scored']
    else:
        run = schedules.Run(p)
        run.out = directory(p,eta,smoke)
        scored = len(run.manifest['tasks'][str(t)]['all_score_ids'])
        if not info.exists():
            run.fit_from_teacher(t,eta,5 if smoke else 100)
    data = read(info)
    require_digest(dest,data['sha256'])
    if (meta['people'] != scored or data['step'] != eta or
            data['history']['steps'] != (5 if smoke else 100)):
        raise ValueError(f'Supervision or fit mismatch {p,t,eta}')
    if p==JOINT and eta==BASE and not smoke:
        # Require the original training recipe to reproduce its saved model.
        old = previous.load_gate(previous.OTHER/p/'fit/task0.pt',False)
        new = previous.load_gate(dest,False)
        for name, value in old.state_dict().items():
            torch.testing.assert_close(new.state_dict()[name],value,atol=1e-8,rtol=0)
    print('verified',p,t,eta,scored,flush=True)


def fit_jobs():
    # Start large jobs first. A worker always operates on a distinct checkpoint.
    jobs = [(JOINT,step,0,False) for step in TRAIN]
    bins = []
    for p in previous.SIZES:
        for t in range(len(SIZES[p])):
            folder = previous.FIRST/'G' if p==FIRST else STANDARD/p/'strict'
            bins.append((read(folder/'teacher'/f'task{t}.json')['people'],p,t))
    return jobs + [(p,TARGET,t,False) for _,p,t in sorted(bins,reverse=True)]


def pick(rows):
    if len(rows)!=len(TRAIN)*len(GRID) or {(r['train'],r['step']) for r in rows} != {
            (eta,h) for eta in TRAIN for h in GRID} or not np.isfinite([r['last'] for r in rows]).all():
        raise ValueError('Incomplete Joint validation')
    def winner(pool):
        return max(pool,key=lambda r:(r['last'],r['train']==BASE,-abs(r['step']-BASE),-r['train'],-r['step']))
    inference = winner([r for r in rows if r['train']==BASE])
    combo = winner(rows)
    return [(BASE,BASE),(BASE,inference['step']),(combo['train'],combo['step'])]


def identity():
    files = [Path(__file__),Path(previous.__file__),Path(schedules.__file__)]
    for p,eta,t,smoke in fit_jobs():
        files.append(gate_path(p,eta,t))
    files.extend(OUT/p/'val.json' for p in SIZES)
    return {str(path):sha256_file(path) for path in files}


def lock():
    if SEAL.exists():
        raise ValueError('Already sealed')
    pairs = pick(read(OUT/JOINT/'val.json')['results'])
    if any(h == max(GRID) for _,h in pairs):
        raise ValueError('Review upper search boundary before opening Test')
    write_json(SEAL,dict(joint=pairs,incremental=[(BASE,TARGET),(TARGET,TARGET)],files=identity()))
    print('sealed',pairs,flush=True)


def eval_pairs(p,phase):
    if phase=='test':
        seal=read(SEAL)
        if seal['files']!=identity():
            raise ValueError('Sealed inputs changed')
        return [tuple(pair) for pair in seal['joint' if p==JOINT else 'incremental']]
    if SEAL.exists():
        raise ValueError('Already sealed')
    if phase=='smoke':
        return [(BASE,BASE),(BASE,TARGET)]
    if p==JOINT:
        return [(a,b) for a in TRAIN for b in GRID]
    return [(BASE,TARGET),(TARGET,TARGET)]


@torch.inference_mode()
def evaluate(job):
    p,phase=job
    configure(p)
    pairs=eval_pairs(p,phase)
    split='val' if phase=='smoke' else phase
    src=previous.legacy_inputs(split) if p==FIRST else previous.other_inputs(p,split)
    by_train={}
    for eta,h in [(BASE,BASE),*pairs]:
        by_train.setdefault(eta,set()).add(h)
    results={pair:[] for pair in set(pairs)|{(BASE,BASE)}}
    for t,(stage,original,q,ix,ref) in enumerate(src):
        for eta,hs in by_train.items():
            model=original
            if eta!=BASE:
                model=previous.load_gate(gate_path(p,eta,t),p==FIRST,eta)
                for key,v in original.state_dict().items():
                    if not key.startswith('network.'):
                        torch.testing.assert_close(v,model.state_dict()[key],atol=0,rtol=0)
            grid=sorted(hs)
            zz=previous.all_steps(stage,model,q,ix,grid)
            for h,z in zip(grid,zz):
                results[eta,h].append(z)
    ids,images,y,old,old_map=ref
    def join(pair):
        return np.concatenate(results[pair],axis=1)
    np.testing.assert_allclose(join((BASE,BASE)),old,atol=1e-9,rtol=0)
    if p!=JOINT:
        srcpath=PRIOR/p/f'{split}.npz'
        require_digest(srcpath,read(srcpath.with_suffix('.json'))['prediction_sha256'])
        with np.load(srcpath) as prior:
            np.testing.assert_array_equal(ids,prior['ids'])
            np.testing.assert_array_equal(y,prior['targets'])
            i,=np.flatnonzero(prior['steps']==TARGET)
            np.testing.assert_allclose(join((BASE,TARGET)),prior['logits'][i],atol=1e-9,rtol=0)
    z=np.stack([join(k) for k in pairs])
    rows,own,counts,loss=previous.metrics(z,y,images,SIZES[p],[h for _,h in pairs])
    for row,(eta,_) in zip(rows,pairs):
        row['train']=eta
        if p==JOINT:
            del row['average']
    if p==JOINT:
        base=rows[pairs.index((BASE,BASE))]
        np.testing.assert_allclose(base['last'],old_map,rtol=0,atol=1e-8)
    report=dict(protocol=p,phase=phase,people=len(ids),images=len(counts),results=rows,
                baseline_replayed=True,seed=1)
    if phase=='test':
        names=['original','inference','both'] if p==JOINT else ['inference','both']
        contrasts={'both_minus_inference':{'both':1.,'inference':-1.}}
        if p==JOINT:
            for name in names[1:]:
                contrasts[name+'_minus_original']={name:1.,'original':-1.}
        scores={name:dict(mAP=r['last'],image_bce=r['bce']) for name,r in zip(names,rows)}
        report['diff']=_paired_bootstrap(z,y,own,counts,loss,scores,400,names,contrasts)
        report['seal_sha256']=sha256_file(SEAL)
    out=OUT/p
    out.mkdir(parents=True,exist_ok=True)
    if phase!='smoke':
        dest=out/f'{phase}.npz'
        save_npz(dest,ids=ids,images=images,targets=y,pairs=np.asarray(pairs),logits=z)
        report['prediction_sha256']=sha256_file(dest)
    write_json(out/f'{phase}.json',report)
    print(p,phase,'scored',len(rows),'pairs',[(r['train'],r['step'],r['last']) for r in rows[:3]],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['smoke','fit','val','test','seal'])
    ap.add_argument('--workers',type=int,default=10)
    cfg=ap.parse_args()
    phase=cfg.phase
    if phase=='seal':
        lock()
        return
    with ProcessPoolExecutor(max_workers=cfg.workers,mp_context=mp.get_context('spawn')) as pool:
        if phase=='fit':
            list(pool.map(train_one,fit_jobs()))
        elif phase=='smoke':
            list(pool.map(train_one,[(JOINT,TARGET,0,True),(FIRST,TARGET,6,True)]))
            list(pool.map(evaluate,[(p,phase) for p in SIZES]))
        else:
            list(pool.map(evaluate,[(p,phase) for p in SIZES]))


if __name__=='__main__':
    main()
