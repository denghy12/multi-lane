"""B5-C3 seed 1. Only the audit uses the complete TRAIN label matrix."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, task_indices
from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.openai_clip_loader import sha256_file as sha
from scripts.emotic import d9_full_train_oof_eight_stage1 as stage1
from scripts.emotic import d9_full_train_oof_eight_partition as extension
from scripts.emotic import d9_full_train_oof_partition as first
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_equal_update_sampler import EqualUpdateSampler
from scripts.emotic.d9_full_train_oof_stage1 import write_identity
from scripts.emotic.d9_sample_training import image_key
from scripts.emotic.run_r1_frozen_cross_view import input_paths

ROOT = Path('output/d9_fold_fair/seed1')
LOG = Path('logs/d9_fold_fair/seed1')
ARCHIVE = Path('../multi-lane-main-d9-fold-count/output')
OFFLINE = ARCHIVE/'d9_fold_count_eight/seed1/k7/formal'
BASE = ARCHIVE/'d9_fold_count/seed1/k7/formal'
SOURCE = Path('../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/formal')
ANCHOR = Path('../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/formal')
MODES = ('random', 'online')
K = extension.FOLDS = first.FOLDS = stage1.FOLDS = 7


def digest(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def stage(images, y):
    active = np.flatnonzero(y.any(1))
    names, inv = np.unique(images[active], return_inverse=True)
    return SimpleNamespace(image_ids=names, inverse=torch.from_numpy(inv),
                           targets=torch.from_numpy(y[active]), active=active)


def frozen(plan, names):
    return dict(folds=[dict(fold=f,holdout_images=[n for n in names if plan.get(n)==f]) for f in range(K)])


def advance(mode, plan, current):
    """One call per arriving task. Never sees later images, classes or targets."""
    names = current.image_ids.tolist()
    if mode == 'random':
        here = {n:int.from_bytes(hashlib.sha256(('1:'+n).encode()).digest(),'big') % K for n in names}
    elif mode == 'online':
        here = extension.balanced_extension([current], frozen(plan,names))
    else:
        raise ValueError(mode)
    if any(plan.get(n,f) != f for n,f in here.items()):
        raise ValueError('Original reassigned')
    plan.update(here)
    return here


def simulate(mode, stages):
    if mode == 'offline':
        base = stages[0]
        slots = first.balanced_origins(base.targets.numpy(),base.inverse.numpy(),len(base.image_ids))
        initial = dict(zip(base.image_ids.tolist(), slots.tolist()))
        return extension.balanced_extension(stages,frozen(initial,sorted(initial)))
    plan = {}
    for s in stages:
        advance(mode,plan,s)
    return plan


def population(source, current, here, fold, task):
    indices = current.active.tolist()
    ids = [str(source.sample_ids[i]) for i in indices]
    names = current.image_ids
    hit = np.array([here[n]==fold for n in names])
    mask = hit[current.inverse.numpy()]
    labels = current.targets.numpy().astype(int)
    roles = {n:('fusion' if f==fold else 'branch') for n,f in here.items()}
    held = dict(holdout_images=names[hit].tolist(), holdout_people=int(mask.sum()),
                holdout_score_ids=np.asarray(ids)[mask].tolist(),
                holdout_positives=labels[mask].sum(0).tolist(),
                train_images=int((~hit).sum()), train_people=int((~mask).sum()),
                train_positives=labels[~mask].sum(0).tolist())
    return held, stage1.task_population(source, indices, roles, held, task)


def columns(targets,t):
    cols = list(task_indices(t))
    return np.array([[int(c in row) for c in cols] for row in targets],dtype=np.uint8)


def statistics(mode, task, images, labels, cols, plan, summary, outcomes):
    slots = np.array([plan[img] for img in images])
    for fold in range(K):
        mask = slots==fold
        p = labels[mask].sum(0).astype(int)
        n = int(mask.sum())-p
        summary.append(dict(method=mode,task=task,fold=fold,images=len(set(images[mask])),people=int(mask.sum()),
                            missing_positive=int((p==0).sum()),missing_negative=int((n==0).sum())))
        for c,a,b in zip(cols,p,n):
            outcomes.append(dict(method=mode,task=task,fold=fold,emotion=CLASS_ORDER[c],positive=a,negative=b))
        if task!='all':
            for keep in [~mask, (~mask)&(slots!=(fold+1)%K)]:
                if not keep.any() or not labels[keep].any(0).all() or not (labels[keep]==0).any(0).all():
                    raise ValueError(('Insufficient supervision',mode,task,fold))


def table(name, rows):
    with (ROOT/'audit'/name).open('w',newline='') as out:
        writer = csv.DictWriter(out,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit():
    assert tuple(TASK_SIZES)==(5,3,3,3,3,3,3,3)
    torch.set_num_threads(2)
    (ROOT/'audit').mkdir(parents=True,exist_ok=True)
    source = build_joint_source(input_paths(),'train')
    ids = np.array(source.sample_ids)
    images = np.array([image_key(p) for p in ids])
    ys = [columns(source.targets,t) for t in range(8)]
    stages = [stage(images,y) for y in ys]
    y = np.concatenate(ys,axis=1)
    eligible = y.any(1)
    assert len(set(ids))==len(ids) and eligible.sum()==16001
    archived, old, _ = stage1.load_partition(OFFLINE/'folds.json','formal',source)
    require_digest(OFFLINE/'folds.json','8d0050702ddd9e0c6d4c7025b56c122eaa7da76ed879f0811b789e69cab6e9c6')
    assert digest(old)=='62f22c62aa61f4b9aef7643f2c028dbe91a53c11628f591a08f660a0f5f8eb2f'
    summary,outcomes,checks,proofs = [],[],[],[]
    result = {}
    for mode in ('offline',*MODES):
        plan = simulate(mode,stages)
        assert set(plan)==set(old) and (mode!='offline' or plan==old)
        if mode=='online':
            assert all(plan[n]==old[n] for n in stages[0].image_ids)
        print(mode,len(plan),digest(plan),flush=True)
        statistics(mode,'all',images[eligible],y[eligible],range(26),plan,summary,outcomes)
        seen = set()
        folds = frozen(plan,sorted(plan))['folds']
        for f,row in enumerate(folds):
            row.update(cyclic_seen_fold=(f+1)%7,task_holdouts={})
        for t,s in enumerate(stages):
            seen.update(s.image_ids)
            # Truncation physically removes every later label and later-only original.
            hidden = simulate(mode,stages[:t+1])
            changed = sum(plan[n]!=hidden[n] for n in seen)
            assert set(hidden)==seen and (mode=='offline' or not changed)
            checks.append(dict(method=mode,through_task=t,seen_images=len(seen),changed=changed,
                               changed_current=sum(plan[n]!=hidden[n] for n in s.image_ids),
                               prefix_sha256=digest(hidden)))
            statistics(mode,t,images[s.active],s.targets.numpy(),task_indices(t),plan,summary,outcomes)
            spec = archived['tasks'][str(t)]
            assert set(spec['all_score_ids'])==set(ids[s.active])
            for f,row in enumerate(folds):
                held,(indices,cohort,coverage) = population(source,s,plan,f,t)
                held['holdout_score_ids'] = [p for p in spec['all_score_ids'] if plan[image_key(p)]==f]
                row['task_holdouts'][str(t)] = held
                if mode=='offline' or (mode=='online' and t==0):
                    ref = archived['folds'][f]['task_holdouts'][str(t)]
                    assert all(ref[k]==v for k,v in held.items())
                if mode=='offline':
                    continue
                if mode=='online' and t==0:
                    branch = BASE/f'branches/fold{f}'
                    cfg = read(branch/'config.json')
                    meta = BASE/f'capture/fold{f}/train.json'
                    require_digest(meta,read(BASE/'validation_seal.json')['files'][str(meta.relative_to(BASE))])
                    files = read(meta)['identity']['branch_files']
                    for path,h in files.items():
                        require_digest(branch/path,h)
                    assert read(branch/'cohorts/task0.json')==cohort
                    assert cfg['workers']==2 and cfg['deterministic_algorithms']
                    assert read(branch/'history/task0.json')['coverage']==coverage
                    proofs.append(dict(fold=f,checkpoint=files['compact_checkpoints/task0.pth'],config=files['config.json']))
                for epoch in range(1,31):
                    seed=1+t*10000
                    rng=torch.Generator().manual_seed(seed+epoch)
                    torch.empty((),dtype=torch.int64).random_(generator=rng)
                    sampler=EqualUpdateSampler(len(indices),len(s.active),64,rng,seed,epoch)
                    list(sampler)
                    assert not sampler.audit['duplicate_within_batches'],(mode,t,f,epoch)
        groups = [set(row['holdout_images']) for row in folds]
        assert sum(map(len,groups))==len(set.union(*groups))==len(old)
        result[mode]=dict(sha256=digest(plan),cross_fold_images=0,
                          hidden_changes=[r['changed'] for r in checks if r['method']==mode])
        if mode!='offline':
            root=ROOT/mode
            manifest={k:archived[k] for k in ('mode','task_sizes','seed','task_count','n_folds','tasks')}
            manifest.update(strategy=mode,all_image_ids=sorted(plan),folds=folds,plan_sha256=digest(plan))
            write_identity(root/'folds.json',manifest)
            assert stage1.load_partition(root/'folds.json','formal',source)[1]==plan
        print(mode,result[mode],flush=True)
    table('folds.csv',summary)
    table('class_counts.csv',outcomes)
    table('future_mask.csv',checks)
    write_identity(ROOT/'audit/pass.json',dict(plans=result,task0=proofs,epochs_checked=3360,
                   clip=sha(input_paths().clip_checkpoint),partition_code=sha(Path(__file__))))
    print('CPU audit passed',flush=True)


if __name__=='__main__':
    audit()
