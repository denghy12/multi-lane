"""Compare direct hard-BCE CLS steps with affine correction in both fusion phases."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_k7_consistent_fit as fitting
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight_metrics import summarize
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_k7_consistent import new_gate
from scripts.emotic.evaluate_d9_relation import write_json

ROOT = Path('output/d9_hard_direct/seed1')
BASE = Path('../multi-lane-main-d9-k7-consistent/output/d9_k7_consistent/seed1')
GRID = {f'direct_{i:03d}': i / 1000 for i in range(1, 5)}
FAMILY = 'direct_hard_equal'


def compare_reference(split, heads, smoke):
    root = BASE/'formal'
    report = root/f'{split}_summary.json'
    seal = root/'validation_seal.json'
    if split == 'val':
        require_digest(report, read(seal)['files'][report.name])
    else:
        require_digest(seal, read(report)['validation_seal_sha256'])
    archive = root/f'{split}_predictions.npz'
    require_digest(archive, read(report)['prediction_sha256'])
    with np.load(archive) as ref:
        index = {p: i for i, p in enumerate(ref['roster_ids'])}
        rows = [index[p] for p in heads[0]['roster_ids']]
        if not smoke and len(rows) != len(index):
            raise ValueError('Changed evaluation roster')
        for key in ('roster_ids', 'image_ids', 'targets26', 'row_ids'):
            np.testing.assert_array_equal(heads[0][key], ref[key][rows])
        teacher = np.concatenate([h['teacher_prob'] for h in heads], axis=1)
        np.testing.assert_array_equal(teacher, ref['teacher_prob'][rows])
        affine = np.concatenate([h['affine'] for h in heads], axis=1)
        np.testing.assert_allclose(affine, ref['new'][rows], rtol=0, atol=1e-9)
        return float(np.max(np.abs(affine - ref['new'][rows])))


def evaluate(split, smoke):
    root = ROOT/('smoke' if smoke else 'formal')
    root.mkdir(parents=True, exist_ok=True)
    config = dict(seed=1, protocol='B5-C3', folds=7, threshold=.30, family=FAMILY, steps=GRID,
                  affine_step=.001, optimizer_steps=100, smoke=smoke,
                  selection='max final Validation mAP, tie smaller step',
                  baseline=sha256_file(BASE/'formal/validation_seal.json'),
                  fits={arm: [sha256_file(ROOT/arm/'formal/fit'/f'task{t}.json') for t in range(8)]
                        for arm in GRID},
                  code=[sha256_file(Path(p)) for p in (__file__, fitting.__file__, visual.__file__)])
    seal = root/'validation_seal.json'
    seal_sha = None
    if split == 'test' or seal.exists():
        seal_sha = verify_seal(root, config)
        if split == 'val':
            return
    arms = list(GRID) if split == 'val' else [read(root/'val_summary.json')['selected']]
    candidates = dict(affine=('hard_equal', .001, BASE))
    candidates.update({arm: (FAMILY, GRID[arm], ROOT/arm) for arm in arms})
    heads, provenance = None, {}
    for arm, (family, step, fit_root) in candidates.items():
        reader = partial(new_gate, family=family, root=fit_root, step=step)
        predictions, provenance[arm] = visual.predict_split(
            split, {arm: (family, step)}, 100 if smoke else None,
            gate_source=fitting.K7, gate_reader=reader)
        if heads is None:
            heads = predictions
            continue
        for head, other in zip(heads, predictions):
            for key in ('roster_ids', 'image_ids', 'row_ids', 'targets26', 'teacher_prob'):
                np.testing.assert_array_equal(head[key], other[key])
            head[arm] = other[arm]
    replay = compare_reference(split, heads, smoke)
    contrast = {} if split == 'val' else {'direct_minus_affine': {arms[0]: 1., 'affine': -1.}}
    methods = tuple(candidates)
    result = summarize(heads, draws=1 if split == 'val' else 400, methods=methods,
                       contrasts=contrast, with_teacher=False)
    selected = min(arms, key=lambda arm: (-result['aggregate'][arm]['final_mAP'], GRID[arm]))
    path = root/f'{split}_predictions.npz'
    archive_predictions(path, heads, methods)
    summary = root/f'{split}_summary.json'
    write_json(summary, dict(result, split=split, config=config, selected=selected, step=GRID[selected],
                             inputs=provenance, baseline_logit_max_error=replay,
                             prediction_sha256=sha256_file(path), validation_seal_sha256=seal_sha))
    if split == 'val':
        write_json(seal, dict(config=config, files={p.name: sha256_file(p) for p in (path, summary)}))
    print(split, selected, result['aggregate'], result['final_comparisons'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('fit', 'val', 'test'))
    parser.add_argument('--task', type=int, choices=range(8))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.phase == 'fit':
        if args.task is None:
            parser.error('Fit requires a task')
        for arm, step in GRID.items():
            fitting.train(args.task, args.smoke, FAMILY, step=step, root=ROOT/arm)
    elif args.phase == 'test' and args.smoke:
        parser.error('Smoke uses Validation')
    else:
        evaluate(args.phase, args.smoke)
