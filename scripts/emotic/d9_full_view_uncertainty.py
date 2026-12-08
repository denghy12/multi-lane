"""Paired original-image bootstrap of Task 7 Validation mAP on the shared eligible people."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER, average_precision
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_full_view_rank import SHIFTS, VIEWS
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.evaluate_d9_relation import write_json


def view_maps(scores, targets):
    # Use the same sigmoid score ranking, tie handling and zero-positive behavior as compute_metrics.
    return {v: 100.0 * np.mean([average_precision(p[:, c], targets[:, c])
                                for c in range(targets.shape[1])])
            for v, p in zip(VIEWS, scores)}


def differences(maps):
    shifts = np.mean([maps[v] for v in SHIFTS])
    result = {f'{v}_minus_center': maps[v] - maps['center'] for v in ('flip', *SHIFTS)}
    result['mean_shift_minus_center'] = shifts - maps['center']
    result['flip_minus_mean_shift'] = maps['flip'] - shifts
    return result


def run(root):
    path = root / 'task7.npz'
    meta = read(path.with_suffix('.json'))
    if (meta['task'] != 7 or meta['split'] != 'val' or meta['smoke']
            or meta['center_max_abs_logit_error'] != 0):
        raise ValueError('Expected formal Task 7 Validation scores with verified center logits')
    require_digest(path, meta['scores_sha256'])
    with np.load(path, allow_pickle=False) as data:
        ids, labels, mask = data['sample_ids'], data['targets'], data['eligible']
        logits, names = data['logits'], tuple(data['view_names'])
    if (names != VIEWS or ids.shape != (meta['people'],) or len(np.unique(ids)) != len(ids)
            or mask.dtype != np.bool_ or mask.shape != ids.shape or not mask.any()
            or int(mask.sum()) != meta['eligible_people'] or labels.shape != (len(ids), len(CLASS_ORDER))
            or logits.shape != (len(VIEWS), *labels.shape) or not np.isfinite(logits).all()
            or not np.isin(labels, (0, 1)).all()):
        raise ValueError('Invalid six-view final-stage capture')
    keys = np.array([group_key(key, 'val') for key in ids])
    groups, owner = np.unique(keys[mask], return_inverse=True)
    targets = labels[mask]
    scores = np.stack([torch.from_numpy(np.ascontiguousarray(v[mask])).float().sigmoid().numpy() for v in logits])
    maps = view_maps(scores, targets)
    observed = differences(maps)
    replicates = {name: [] for name in observed}
    rng = np.random.default_rng(1)
    zero_positives = np.zeros(len(CLASS_ORDER), dtype=int)
    rows = np.arange(len(owner))
    for _ in range(1000):
        draws = rng.integers(len(groups), size=len(groups))
        multiplicity = np.bincount(draws, minlength=len(groups))
        # Reuse the image multiplicity for every member and every view; retain archive person order.
        idx = np.repeat(rows, multiplicity[owner])
        y = targets[idx]
        zero_positives += ~np.any(y, axis=0)
        delta = differences(view_maps(scores[:, idx], y))
        for name, value in delta.items():
            replicates[name].append(value)
    return dict(task=7, split='val', scores_sha256=meta['scores_sha256'],
                captured_people=len(ids), captured_images=len(np.unique(keys)),
                eligible_people=len(targets), eligible_images=len(groups),
                positive_people=dict(zip(CLASS_ORDER, targets.sum(0).astype(int).tolist())),
                replicates_without_positive=dict(zip(CLASS_ORDER, zero_positives.tolist())),
                method='Pointwise percentile interval, original images sampled with replacement, '
                       'shared multiplicities for all views and people; archive person order retained. '
                       'Each shift enters separately with equal weight after mAP calculation.',
                metric='Official mean class AP on float32 sigmoid probabilities, in points',
                replicates=1000, seed=1, view_mAP=maps,
                contrasts={name: dict(estimate=value, ci95=np.percentile(replicates[name], [2.5, 97.5]).tolist())
                           for name, value in observed.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = run(args.root)
    write_json(args.root / 'final_intervals.json', result)
    for name, comparison in result['contrasts'].items():
        print(name, comparison, flush=True)
