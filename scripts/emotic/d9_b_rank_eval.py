"""Evaluate TRAIN-locked per-emotion trust on the mentor's B5-C3 classifier."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_b_refine_predict as predictor
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_cocoer_full_gate as archive
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json


BASE = Path('../multi-lane-main-d9-b-text-refine/output/d9_b_text_refine/seed1/formal')
OUT = Path('output/d9_b_rank_trust/seed1')
STEP = .001
METHODS = {
    'b_off': ('hard', 0.), 'hard': ('hard', STEP), 'uniform': ('soft', STEP),
    'rank': ('soft', STEP), 'head_shrink': ('soft', STEP),
    'conditional_mean': ('soft', STEP),
}
CONTRASTS = {
    'rank_minus_uniform': {'rank': 1., 'uniform': -1.},
    'rank_minus_head_mean': {'rank': 1., 'head_shrink': -1.},
    'rank_minus_b_off': {'rank': 1., 'b_off': -1.},
    'rank_minus_conditional_mean': {'rank': 1., 'conditional_mean': -1.},
    'rank_minus_hard': {'rank': 1., 'hard': -1.},
}


def task_gains(rule):
    if rule['protocol'] != 'b5c3' or len(rule['gains']) != len(TASK_SIZES):
        raise ValueError('Expected a locked B5-C3 rule with eight task heads')
    gains = []
    for values, size in zip(rule['gains'], TASK_SIZES):
        w = np.asarray(values, dtype=np.float64)
        if w.shape != (size,) or not np.isfinite(w).all() or ((w < 0) | (w > 1)).any():
            raise ValueError('One finite reliability in [0,1] is required per emotion')
        gains.append(w.tolist())
    return dict(rank=gains, conditional_mean=gains,
                head_shrink=[[float(np.mean(row))] * len(row) for row in gains])


def source_replay(split, path):
    """Check every row against the original archive, including people outside the score set."""
    summary_path = BASE/f'{split}_summary.json'
    baseline = read(summary_path)
    prior = BASE/f'{split}_predictions.npz'
    require_digest(prior, baseline['prediction_sha256'])
    seal_path = BASE/'validation_seal.json'
    if split == 'val':
        signed = read(seal_path)['files']
        for p in (summary_path, prior):
            require_digest(p, signed[p.name])
    else:
        require_digest(seal_path, baseline['validation_seal_sha256'])
    if baseline['selected'] != 'soft_001' or baseline['smoke'] or baseline['split'] != split:
        raise ValueError('Previous frozen-B soft-BCE reference is incompatible')
    errors = {}
    with np.load(path, allow_pickle=False) as current, np.load(prior, allow_pickle=False) as old:
        lookup = {person: i for i, person in enumerate(old['roster_ids'])}
        indices = [lookup[person] for person in current['roster_ids']]
        for name in ('roster_ids', 'image_ids', 'row_ids', 'targets26'):
            np.testing.assert_array_equal(current[name], old[name][indices])
        same = [('teacher_prob', 'teacher_prob'), ('uniform', 'winner'),
                ('hard', 'original'), ('b_off', 'b_off')]
        for name, original in same:
            reference = old[original][indices]
            np.testing.assert_allclose(current[name], reference, rtol=0., atol=1e-9)
            errors[name] = float(np.abs(current[name] - reference).max())
    return errors


def evaluate(split, rule_path, output, smoke=False):
    if smoke and split != 'val':
        raise ValueError('Only Validation can be used for the preflight')
    root = output/'smoke' if smoke else output
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rule = read(rule_path)
    if rule['seed'] != 1:
        raise ValueError('Expected the TRAIN rule fitted for seed 1')
    weights = task_gains(rule)
    code = [Path(__file__), Path(predictor.__file__), Path(metrics.__file__)]
    config = dict(protocol='b5c3', native_cls_seed=1, teacher_seed=1, gate_seed=1,
                  rule_seed=rule['seed'], rule_sha256=sha256_file(rule_path), gains=rule['gains'],
                  order='correct_then_route', inside_lr=STEP, task_sizes=list(TASK_SIZES),
                  methods=list(METHODS), contrasts=CONTRASTS, smoke=smoke,
                  source_seal=sha256_file(BASE/'validation_seal.json'),
                  code_sha256={p.name: sha256_file(p) for p in code})
    seal_sha = None
    if split == 'test' or (root/'validation_seal.json').is_file():
        seal_sha = archive.verify_seal(root, config)
        if split == 'val':
            return
    heads, provenance = predictor.predict_split(split, METHODS, 100 if smoke else None,
                                               task_gains=weights)
    if split == 'test':
        prev = read(root/'val_summary.json')['input_provenance']['per_head']
        if [h['gate_sha256'] for h in prev] != [h['gate_sha256'] for h in provenance['per_head']]:
            raise ValueError('One or more trained gates changed after Validation')
    result = metrics.summarize(heads, draws=10 if smoke else 400, methods=tuple(METHODS),
                               contrasts=CONTRASTS, with_teacher=False)
    predictions = root/f'{split}_predictions.npz'
    archive.archive_predictions(predictions, heads, methods=tuple(METHODS))
    replay = source_replay(split, predictions)
    require_digest(rule_path, config['rule_sha256'])
    summary = root/f'{split}_summary.json'
    result.update(split=split, smoke=smoke, config=config, input_provenance=provenance,
                  validation_seal_sha256=seal_sha, prediction_sha256=sha256_file(predictions),
                  replay_max_abs=replay)
    write_json(summary, result)
    if split == 'val':
        write_json(root/'validation_seal.json', dict(config=config, files={
            p.name: sha256_file(p) for p in (summary, predictions)}))
    print(split, result['aggregate'], flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('split', choices=('val', 'test'))
    ap.add_argument('--rule', type=Path, default=OUT/'train'/'rule.json')
    ap.add_argument('--output', type=Path, default=OUT/'eight')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    evaluate(args.split, args.rule, args.output, args.smoke)
