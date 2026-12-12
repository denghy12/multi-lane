"""Replay A/B and compare corrected features under common and refitted gates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_k7_consistent_fit as fitting
from scripts.emotic import d9_vi_repair_teacher as teacher
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_cocoer_vi_eval import baseline
from scripts.emotic.d9_dual_prompt_teacher import quality
from scripts.emotic.d9_k7_consistent import new_gate
from scripts.emotic.d9_vi_repair_capture import ROOT, PRIOR, FEATURES, context
from scripts.emotic.evaluate_d9_relation import write_json

ARMS = ('A', 'B', *teacher.VARIANTS)
STEP = .003
FAMILY = 'direct_soft'
FORMAL = ROOT / 'formal'
COMPARISONS = [('C','B'), ('D','B'), ('E','D'), ('F','E'), ('G','F'), ('H','G')]


def fit_gate(job):
    arm, task, smoke = job
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    path = ROOT/arm/'teacher'/f'task{task}.json'
    fitting.train(task, smoke, FAMILY, step=STEP, root=ROOT/arm,
                  teacher_loader=partial(teacher.train_q, arm), teacher_record=path)
    checkpoint = ROOT/arm/('smoke' if smoke else 'formal')/'fit'/f'task{task}.json'
    record = read(checkpoint)
    audit = checkpoint.with_suffix('.npz')
    require_digest(audit, record['audit_sha256'])
    with np.load(audit, allow_pickle=False) as data:
        if arm != 'C':
            np.testing.assert_array_equal(data['visual_fold'], data['teacher_fold'])
        if sum(record['teacher_slots'].values()) != len(data['ids']):
            raise ValueError('Incomplete teacher fold audit')
    print('gate verified', arm, task, flush=True)


def run_gates(arms, workers):
    jobs = [(arm, task, False) for task in (3,0,1,4,5,7,2,6) for arm in arms]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fit_gate, jobs):
            pass


def prior_results(split):
    directory = PRIOR/'formal'
    path = directory/f'{split}_predictions.npz'
    meta = directory/f'{split}_summary.json'
    seal = directory/'validation_seal.json'
    if split == 'val':
        require_digest(meta, read(seal)['files'][meta.name])
    else:
        require_digest(seal, read(meta)['validation_seal_sha256'])
    record = read(meta)
    require_digest(path, record['prediction_sha256'])
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}, record


def checked_gate(root, task, heads, signed):
    meta = read(root/'formal/fit'/f'task{task}.json')
    require_digest(root/'teacher'/f'task{task}.json', meta['teacher_seal'])
    return new_gate(task, heads, signed, family=FAMILY, step=STEP, root=root)


def predict(job):
    arm, split, smoke = job
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = context(split)
    index = {person: i for i, person in enumerate(data['ids'])}
    if arm in ('A', 'B'):
        old = baseline(split)[0] if arm == 'A' else prior_results(split)[0]
        np.testing.assert_array_equal(old['roster_ids'], data['ids'])
    else:
        x = teacher.inputs(data, teacher.VARIANTS[arm], split)

    def provide(name, task, ids, face):
        rows = [index[p] for p in ids]
        np.testing.assert_array_equal(data['face'][rows], face)
        if arm in ('A', 'B'):
            return old['teacher_prob'][rows][:,list(task_indices(task))]
        return teacher.deploy(arm, task, x[rows])

    # B's learned parameters stay fixed. We recompute the ratios for the
    # corrected features so this matches the intended deployment order.
    def forward(name, root):
        return visual.predict_split(split, {name: (FAMILY, STEP)}, 100 if smoke else None,
                                    gate_source=fitting.K7, gate_reader=partial(checked_gate, root),
                                    teacher_provider=provide)

    frozen = 'fixed_' + arm
    heads, fixed_source = forward(frozen, PRIOR)
    sources = {'fixed': fixed_source}
    if arm in teacher.VARIANTS:
        updated, sources['refit'] = forward(arm, ROOT/arm)
        for h, other in zip(heads, updated):
            for key in ('roster_ids','row_ids','targets26','image_ids'):
                np.testing.assert_array_equal(h[key], other[key])
            np.testing.assert_array_equal(h['q_'+frozen], other['q_'+arm])
            h[arm] = other[arm]
    for h in heads:
        h['teacher_prob'] = h['q_'+frozen]
    print('forward completed', split, arm, flush=True)
    return heads, sources


def configuration():
    fit_files = {}
    for arm in teacher.VARIANTS:
        for task in range(8):
            for part in ('teacher', 'formal/fit'):
                key = f'{arm}/{part}/task{task}.json'
                fit_files[key] = sha256_file(ROOT/key)
    return dict(seed=1, protocol='B5-C3', epochs=teacher.TRAINING['epochs'], step=STEP,
                training=teacher.TRAINING, family=FAMILY, steps=100, folds=7, arms=list(ARMS),
                fixed_gate='B', bootstrap=400, fit_files=fit_files,
                baseline=sha256_file(PRIOR/'formal/validation_seal.json'),
                val_crops=sha256_file(FEATURES/'val.npz'),
                code={p.name: sha256_file(p) for p in (Path(__file__), Path(teacher.__file__),
                      Path(visual.__file__), Path(fitting.__file__), Path(metrics.__file__))})


def stats(heads, arm, counts):
    h = heads[0]
    rows = np.flatnonzero(h['row_ids'] >= 0)
    rows = rows[np.argsort(h['row_ids'][rows])]
    q = np.concatenate([part['q_fixed_'+arm] for part in heads], axis=1)[rows]
    y = h['targets26'][rows]
    result = {}
    for name, subset in [('all', np.ones(len(rows), bool)), ('single', counts[rows] == 1),
                         ('multi', counts[rows] > 1)]:
        if not subset.any():
            continue
        probabilities, labels = q[subset], y[subset]
        grades = [quality(p, t) for p, t in zip(probabilities.T, labels.T)]
        logits = np.concatenate([part[arm] for part in heads], axis=1)[rows][subset]
        result[name] = dict(people=int(subset.sum()), mean_ap=float(np.mean([g['ap'] for g in grades])),
                            mean_bce=float(np.mean([g['bce'] for g in grades])),
                            extreme_false_high=int(((probabilities > .99) & (labels == 0)).sum()),
                            extreme_false_low=int(((probabilities < .01) & (labels == 1)).sum()),
                            fusion_map=float(metrics.batch_map(logits[None], labels)[0]))
    return result


def evaluate(split, smoke):
    if smoke and split != 'val':
        raise ValueError('Smoke only uses Validation')
    root = ROOT/'smoke' if smoke else FORMAL
    root.mkdir(parents=True, exist_ok=True)
    config = configuration()
    seal = root/'validation_seal.json'
    digest = verify_seal(root, config) if split == 'test' or seal.exists() else None
    if split == 'val' and digest:
        print('Existing Validation verified')
        return
    previous, ref = prior_results(split)
    with ProcessPoolExecutor(max_workers=6) as pool:
        predictions = pool.map(predict, [(a, split, smoke) for a in ARMS])
        results = dict(zip(ARMS, predictions))
    heads = results['B'][0]
    lookup = {p: i for i, p in enumerate(previous['roster_ids'])}
    rows = [lookup[p] for p in heads[0]['roster_ids']]
    if not smoke and len(rows) != len(lookup):
        raise ValueError('Incomplete split')
    _, inverse, counts = np.unique(previous['image_ids'], return_inverse=True, return_counts=True)
    for task, h in enumerate(heads):
        for key in ('roster_ids','image_ids','row_ids','targets26'):
            np.testing.assert_array_equal(h[key], previous[key][rows])
        cols = list(task_indices(task))
        h['A'] = previous['logistic'][rows][:,cols]
        h['B'] = previous['vi'][rows][:,cols]
        np.testing.assert_allclose(h['fixed_B'], h['B'], atol=1e-9, rtol=0)
        for arm in ARMS:
            other = results[arm][0][task]
            for key in ('roster_ids','row_ids','image_ids','targets26'):
                np.testing.assert_array_equal(h[key], other[key])
            h['fixed_'+arm] = other['fixed_'+arm]
            h['q_fixed_'+arm] = other['q_fixed_'+arm]
            if arm in teacher.VARIANTS:
                h[arm] = other[arm]
    contrasts = {}
    for new, old in COMPARISONS + [(a, 'A') for a in ARMS if a != 'A']:
        for prefix in ('', 'fixed_'):
            contrasts[prefix+new+'_vs_'+old] = {prefix+new: 1., prefix+old: -1.}
    for arm in teacher.VARIANTS:
        contrasts[arm+'_gate'] = {arm: 1., 'fixed_'+arm: -1.}
    methods = (*ARMS, *['fixed_'+a for a in ARMS])
    result = metrics.summarize(heads, draws=5 if smoke else 400, methods=methods,
                               contrasts=contrasts, with_teacher=False)
    if not smoke:
        for arm, old in [('A', 'logistic'), ('B','vi')]:
            for key, value in ref['aggregate'][old].items():
                np.testing.assert_allclose(result['aggregate'][arm][key], value, rtol=0, atol=1e-9)
    result['teacher_quality'] = {a:stats(heads, a, counts[inverse[rows]]) for a in ARMS}
    archive = root/f'{split}_predictions.npz'
    archive_predictions(archive, heads, (*methods, *['q_fixed_'+a for a in ARMS]))
    summary = root/f'{split}_summary.json'
    write_json(summary, dict(result, config=config, prediction_sha256=sha256_file(archive),
                             validation_seal_sha256=digest, sources={a: results[a][1] for a in ARMS}))
    if split == 'val':
        best = max(ARMS, key=lambda a: result['aggregate'][a]['final_mAP'])
        write_json(seal, dict(config=config, selected=best,
                             files={p.name: sha256_file(p) for p in (archive, summary)}))
    print(split, result['aggregate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('gates','gate_smoke','val','val_smoke','test'))
    parser.add_argument('--arms', nargs='+', choices=list(teacher.VARIANTS), default=list(teacher.VARIANTS))
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if args.phase == 'gates':
        run_gates(args.arms, args.workers)
    elif args.phase == 'gate_smoke':
        fit_gate(('E', 6, True))
    else:
        evaluate('val' if args.phase == 'val_smoke' else args.phase, args.phase == 'val_smoke')
