"""Audit the three formal Full crop runs on Task 0; all comparisons are paired."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import average_precision
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.summarize_d9_full_crop import MODES


PROTECTED = Path('../multi-lane-main-d9-protected-fixed-20261117/output/d9_protected_fixed/seed1_20261117/fixed')
REPETITIONS = 1000
SEED = 1


def training_audit(root):
    reference = None
    totals = {}
    for mode in MODES:
        arm = root / mode
        cfg = read(arm / 'config.json')
        history = read(arm / 'history/task0.json')
        epochs = history['epochs']
        if (cfg['mode'] != mode or cfg['smoke'] or cfg['seed'] != SEED or cfg['epochs'] != 30
                or history['task'] != 0 or [row['epoch'] for row in epochs] != list(range(1, 31))):
            raise ValueError(f'Incomplete or unexpected formal run: {arm}')
        matched = dict(train_ids_sha256=history['train_ids_sha256'], epochs=[])
        counts = Counter()
        for row in epochs:
            crop = row['crop_counts']
            if crop['final_miss'] != crop['first_miss'] - crop['rescued'] + crop['lost']:
                raise ValueError(f'Inconsistent crop counts: {mode}, epoch {row["epoch"]}')
            if ((mode == 'historical' and crop['replaced'] != 0) or
                    (mode == 'miss_retry' and (crop['first_miss'] != crop['replaced_first_miss']
                                               or crop['first_miss'] != crop['replaced']))):
                raise ValueError(f'Unexpected retry behavior: {mode}, epoch {row["epoch"]}')
            matched['epochs'].append({k: row[k] for k in ('epoch', 'people', 'updates', 'order_sha256',
                                                          'observed_order_ids_sha256', 'class_positives')}
                                     | {k: crop[k] for k in ('first_miss', 'bbox_valid')})
            counts.update(crop)
            counts.update(people_exposures=row['people'], optimizer_updates=row['updates'])
        if reference is not None and reference != matched:
            raise ValueError(f'Person order, first misses, or update counts differ: {mode}')
        reference = matched
        totals[mode] = dict(counts, final_miss_rate_among_valid=counts['final_miss'] / counts['bbox_valid'],
                            replaced_rate=counts['replaced'] / counts['people_exposures'])
    return dict(matched=reference, totals=totals)


def per_class(scores, targets):
    return np.array([100 * average_precision(s, y) for s, y in zip(scores.T, targets.T)])


def split_audit(root, split):
    reference_root = PROTECTED / 'evaluation' / split
    historical_meta = read(reference_root / 'task0.json')
    ref_path = reference_root / 'task0.npz'
    require_digest(ref_path, historical_meta['scores_sha256'])
    with np.load(ref_path, allow_pickle=False) as archive:
        ids, targets = archive['sample_ids'], archive['targets']
        full_col = archive['view_order'].tolist().index('full')
        protected_full = archive['branch_logits'][..., full_col]
    if len(set(ids.tolist())) != len(ids):
        raise ValueError(f'Duplicate person IDs on {split}')
    names, owner = np.unique([group_key(person, split) for person in ids], return_inverse=True)
    scores, point, aps = {}, {}, {}
    sources = {}
    mask = torch.ones(len(ids), dtype=torch.bool)
    for mode in MODES:
        directory = root / mode / 'evaluation' / split
        report = read(directory / 'result.json')
        identity = report['identity']
        if (identity['mode'] != mode or identity['readout'] != 'full_only' or identity['smoke']
                or identity['seed'] != SEED or identity['last_task'] != 0 or report['split'] != split):
            raise ValueError(f'Unexpected evaluator identity: {directory}')
        stage, = report['stages']
        path = directory / 'task0.npz'
        require_digest(path, stage['scores_sha256'])
        sources[mode] = stage['scores_sha256']
        with np.load(path, allow_pickle=False) as arch:
            np.testing.assert_array_equal(arch['sample_ids'], ids)
            np.testing.assert_array_equal(arch['targets'], targets)
            logits = arch['full']
        if logits.shape != targets.shape or not np.isfinite(logits).all():
            raise ValueError(f'Invalid logits: {path}')
        scores[mode] = torch.from_numpy(logits)[mask].sigmoid().numpy()
        ap = per_class(scores[mode], targets)
        point[mode] = float(ap.mean())
        np.testing.assert_allclose(ap, stage['metrics']['full']['per_class_ap'], rtol=0, atol=1e-8)
        aps[mode] = dict(zip(stage['classes'], ap.tolist()))
        if mode == 'historical':
            gaps = np.abs(logits - protected_full)
            protected_map = historical_meta['metrics']['full']['all']['mAP']
            replay = dict(source=str(ref_path), sha256=historical_meta['scores_sha256'],
                          matching_logits=int((gaps == 0).sum()), logits=int(gaps.size),
                          max_abs_logit_gap=float(gaps.max()), mean_abs_logit_gap=float(gaps.mean()),
                          protected_mAP=protected_map, historical_minus_protected_mAP=point[mode] - protected_map)
    rng = np.random.default_rng(SEED)
    sampled = []
    for _ in range(REPETITIONS):
        count = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
        # Keep the official person order; duplicate all people of a drawn image together by multiplicity.
        rows = np.repeat(np.arange(len(ids)), count[owner])
        y = targets[rows]
        sampled.append([per_class(scores[mode][rows], y).mean() for mode in MODES])
    sampled = np.asarray(sampled)
    comparisons = {}
    for base in ('historical', 'random_retry'):
        diff = sampled[:, MODES.index('miss_retry')] - sampled[:, MODES.index(base)]
        comparisons['miss_retry_minus_' + base] = dict(delta_mAP=point['miss_retry'] - point[base],
                                                       percentile95=np.percentile(diff, [2.5, 97.5]).tolist())
    return dict(people=len(ids), images=len(names), positives=targets.sum(0).astype(int).tolist(),
                score_files_sha256=sources, baseline_replay=replay,
                mAP=point, per_class_AP=aps, comparisons=comparisons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = dict(bootstrap=dict(repetitions=REPETITIONS, seed=SEED, cluster='original_image',
                                 method='paired percentile', unit='mAP points'),
                  training=training_audit(args.root), splits={})
    for split in ('val', 'test'):
        result['splits'][split] = split_audit(args.root, split)
        print(split, result['splits'][split]['comparisons'], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
