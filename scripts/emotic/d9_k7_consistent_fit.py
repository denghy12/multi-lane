"""Fit seven-fold fusion gates using corrected held-out TRAIN rosters."""
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_dual_prompt_teacher as teacher
from scripts.emotic import d9_oof_shrink_model as gates
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_b_refine_predict import refine_features
from scripts.emotic.d9_cls_anchored_gate_eval import training_mean_gates
from scripts.emotic.d9_cls_anchored_gate_model import Prepared
from scripts.emotic.d9_full_train_oof_fit import prepare_for_model
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_k7_text import K7
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json

ROOT = Path('output/d9_k7_consistent/seed1')
FOLD_REPO = Path('../multi-lane-main-d9-fold-count')
TEXT = Path('../multi-lane-main-d9-k7-dual-prompt/output/d9_k7_dual_prompt/seed1')
PRIOR = Path('../multi-lane-main-d9-k7-hard-loss/output/d9_k7_hard_loss/seed1/formal')


FAMILIES = ('hard_equal','soft','hard')
DIRECT_SOFT = 'direct_soft'
DIRECT_SOFT_STEP = .003


def output_root(family):
    if family == DIRECT_SOFT:
        return Path('output/d9_soft_direct_consistent/seed1')
    if family not in FAMILIES:
        raise ValueError(f'Unknown correction: {family}')
    if family == 'hard_equal':
        return ROOT
    return Path('output/d9_k7_consistent_two/seed1')/family


def train_teacher(task):
    seal = read(TEXT/'validation_seal.json')['files']
    for name in ('train_scores.npz', f'fit/task{task}.npz', f'fit/task{task}.json'):
        require_digest(TEXT/name,seal[name])
    with np.load(TEXT/'train_scores.npz') as raw:
        ids, face = raw['roster_ids'],raw['roster_reliable']
        x = teacher.bank({'positive':raw['positive']},slice(None),list(task_indices(task)),'A')
    with np.load(TEXT/f'fit/task{task}.npz') as calibration:
        groups = dict(zip(calibration['images'],calibration['image_folds']))
        fits = read(TEXT/f'fit/task{task}.json')['arms']['A']
        # -1 originals never contributed labels to this task's calibrator.
        slot = np.array([groups.get(group_key(p,'train'),-1) for p in ids])
        q = np.full(x.shape[:2],np.nan)
        for i in (-1,0,1,2):
            rows = slot == i
            model = fits['model'] if i == -1 else fits['fold_models'][i]
            if rows.any():
                q[rows] = teacher.predict(model,x[rows],face[rows])
        index = {p:i for i,p in enumerate(ids)}
        ix = [index[p] for p in calibration['ids']]
        np.testing.assert_array_equal(slot[ix],calibration['person_fold'])
        np.testing.assert_allclose(q[ix],calibration['A'],rtol=0,atol=1e-12)
        if len(index)!=len(ids) or not np.isfinite(q).all():
            raise ValueError('Missing TRAIN predictions')
    return index,face,q,slot


def prepare_pair(stage,gate,heads,q,family='hard_equal',step=.001,class_gain=None):
    raw = prepare_for_model(stage,gate,heads)
    w = gate.head_weights[0].numpy()
    h = raw.aligned.numpy()
    face = stage.roster_reliable.numpy()
    refined = refine_features(h,w,gate.head_biases[0].numpy(),q,face,family,step,class_gain)
    delta = refined-h
    pinv = gate.full_pseudoinverse.numpy()
    # Fold Full also has its own trained classifier. Invert each fold's affine
    # alignment into the deployment Full-head frame for gate input pooling.
    shift = delta.copy()
    for view in range(3):
        diff = heads[0][view].astype(np.float64)-w
        core = np.eye(len(w))+diff@pinv
        shift[:,view] -= (pinv@np.linalg.solve(core,diff@delta[:,view].T)).T
    np.testing.assert_array_equal(shift[~face,2],0.)
    updated = prepare_for_model(SimpleNamespace(**{**vars(stage),'cls':stage.cls.double()+torch.from_numpy(shift)}),gate,heads)
    np.testing.assert_allclose(updated.aligned.numpy(),refined,rtol=0,atol=1e-9)
    return raw,replace(updated,aligned=torch.from_numpy(refined))


def train(task, smoke=False, family='hard_equal', *, step=.001, root=None,
          teacher_loader=train_teacher, teacher_record=None, fold_gains=None,
          fold_source=None):
    if root is None:
        root = output_root(family)
    teacher_digest = sha256_file(teacher_record or TEXT/'validation_seal.json')
    out = root/('smoke' if smoke else 'formal')/'fit'
    out.mkdir(parents=True,exist_ok=True)
    pt = out/f'task{task}.pt'
    if pt.with_suffix('.json').is_file():
        detail=read(pt.with_suffix('.json'))
        if (detail.get('family','hard_equal') != family or detail.get('step', .001) != step
                or detail['task'] != task or detail['smoke'] != smoke
                or detail['teacher_seal'] != teacher_digest):
            raise ValueError('Cached fit configuration mismatch')
        require_digest(pt,detail['sha256'])
        require_digest(pt.with_suffix('.npz'),detail['audit_sha256'])
        return
    signed = read(K7/'eight/validation_seal.json')['inputs']
    name = f'fit/task{task}'
    for ext in ('.pt','.json'):
        require_digest(K7/(name+ext),signed[name+ext])
    report = read(K7/(name+'.json'))
    for rel,digest in report['identity']['sources'].items():
        require_digest(FOLD_REPO/rel,digest)
    saved = torch.load(K7/(name+'.pt'),map_location='cpu',weights_only=True)['models']['B']
    def fresh():
        gate = gates.build(saved['head_weights'],saved['head_biases'],1.)
        for key in ('pca_center','pca_basis'):
            getattr(gate,key).copy_(saved[key])
        return gate
    gate = fresh()
    manifest = read((fold_source or K7)/'folds.json')
    cohort = manifest['tasks'][str(task)]
    images, people = cohort['all_image_ids'],cohort['all_score_ids']
    oi,pi = {k:i for i,k in enumerate(images)},{k:i for i,k in enumerate(people)}
    inds,face_table,all_q,slot = teacher_loader(task)
    n,m,c = len(images),len(people),len(task_indices(task))
    def empty():
        return Prepared(torch.empty((m,3,512),dtype=torch.float64),torch.empty(m,dtype=torch.bool),
                        torch.empty(m,dtype=torch.long),torch.empty((n,3,512),dtype=torch.float64),
                        torch.empty(n,dtype=torch.float64),torch.empty((m,c),dtype=torch.float64))
    complete = empty()
    control = empty() if task == 0 and manifest.get('strategy')!='random' else None
    labels = torch.empty((m,c),dtype=torch.float64)
    patterns = [None]*n
    visited = np.zeros(m,bool)
    audit_ids, audit_folds, teacher_slots = [], [], []
    for fold,entry in enumerate(manifest['folds']):
        held = entry['task_holdouts'][str(task)]['holdout_images']
        directory = K7 if task else FOLD_REPO/'output/d9_fold_count/seed1/k7/formal'
        path = directory/f'capture/fold{fold}'/(f'train/task{task}.npz' if task else 'train.npz')
        if fold_source is not None:
            path = fold_source/f'capture/fold{fold}/train/task{task}.npz'
            require_digest(path,read(path.with_suffix('.json'))['sha256'])
        elif str(path.relative_to(FOLD_REPO)) not in report['identity']['sources']:
            raise ValueError('Capture missing from signed original gate inputs')
        with np.load(path) as cap:
            keys,counts = cap['image_ids'],cap['counts']
            take = np.isin(keys,held)
            keep = np.repeat(take,counts)
            keys,counts = keys[take],counts[take]
            np.testing.assert_array_equal(np.sort(keys),np.sort(held))
            ids = cap['roster_ids'][keep]
            face = cap['roster_reliable'][keep]
            qrows = [inds[p] for p in ids]
            np.testing.assert_array_equal(face,face_table[qrows])
            owners = torch.from_numpy(np.repeat(np.arange(len(keys)),counts))
            np.testing.assert_array_equal([group_key(p,'train') for p in ids],keys[owners.numpy()])
            stage = SimpleNamespace(cls=torch.from_numpy(cap['cls'][keep]),roster_reliable=torch.from_numpy(face),
                                    image_ids=keys,roster_inverse=owners,inverse=owners,score_rows=torch.arange(len(ids)))
            native_heads=(cap['head_weight'],cap['head_bias'])
            gain = None if fold_gains is None else fold_gains[fold]
            raw, updated = prepare_pair(stage,gate,native_heads,all_q[qrows],family,step,gain)
            local = {p:i for i,p in enumerate(ids)}
            samples = cap['sample_ids']
            take_score = np.isin(samples,ids)
            ix = np.array([local[p] for p in samples[take_score]])
            dest = np.array([pi[p] for p in samples[take_score]])
            im = np.array([oi[k] for k in keys])
            if visited[dest].any() or any(patterns[j] is not None for j in im):
                raise ValueError('Duplicate TRAIN image or scored person')
            visited[dest] = True
            labels[dest] = torch.from_numpy(cap['targets'][take_score]).double()
            starts=np.r_[0,np.cumsum(counts)]
            for i,j in enumerate(im):
                patterns[j]=tuple(face[starts[i]:starts[i+1]].tolist())
            for target,source in ((complete,updated),(control,raw)):
                if target is None:
                    continue
                target.aligned[dest]=source.aligned[ix]
                target.reference[dest]=source.reference[ix]
                target.image_means[im]=source.image_means
                target.face_fraction[im]=source.face_fraction
                target.score_reliable[dest]=source.score_reliable[ix]
                target.score_inverse[dest]=torch.from_numpy(im[owners[ix].numpy()])
            audit_ids.extend(ids.tolist())
            audit_folds.extend([fold]*len(ids))
            teacher_slots.extend(slot[qrows].tolist())
    if not visited.all() or any(p is None for p in patterns) or len(set(audit_ids)) != len(audit_ids):
        raise ValueError('Incomplete or duplicated task roster')
    parity = None
    if control is not None:
        original = fresh()
        gates.train_prepared(control,original,labels,100)
        parity=max(float((v-saved[k]).abs().max()) for k,v in original.state_dict().items())
        if parity>1e-8:
            raise ValueError(f'Uncorrected Task 0 training does not replay ({parity})')
    history = gates.train_prepared(complete,gate,labels,5 if smoke else 100)
    with torch.no_grad():
        _,raw=gate.forward_prepared(complete)
        means=training_mean_gates(patterns,raw)
    tmp=pt.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(state=gate.state_dict(),means=means),tmp)
    tmp.replace(pt)
    audit=pt.with_suffix('.npz')
    save_npz(audit,ids=np.array(audit_ids),visual_fold=np.array(audit_folds),teacher_fold=np.array(teacher_slots))
    write_json(pt.with_suffix('.json'),dict(task=task,family=family,step=step,smoke=smoke,sha256=sha256_file(pt),audit_sha256=sha256_file(audit),
               images=n,scored=m,roster=len(audit_ids),teacher_slots={str(k):teacher_slots.count(k) for k in sorted(set(teacher_slots) | {-1,0,1,2})},
               raw_replay=parity,history=history,source_gate_sha=signed[name+'.pt'],
               teacher_seal=teacher_digest))
    print('fit',task,n,m,history['final_bce'],'raw replay',parity,flush=True)
