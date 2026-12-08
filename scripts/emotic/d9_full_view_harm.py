"""Image-cluster bootstrap for strict flips of initially correct cross-image person pairs."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


VIEWS = ('center', 'flip', 'left', 'right', 'up', 'down')
COUNTS = ('center_right', *VIEWS[1:], 'at_least_two_shifts')


def pair_counts(targets, scores, owner, groups):
    matrices = np.zeros((len(COUNTS), groups * groups), np.int64)
    for c in range(targets.shape[1]):
        pos, neg = np.flatnonzero(targets[:, c]), np.flatnonzero(targets[:, c] == 0)
        good = (owner[pos, None] != owner[neg]) & (scores[0, pos, c, None] > scores[0, neg, c])
        p, n = np.nonzero(good)
        p, n = pos[p], neg[n]
        pair = owner[p] * groups + owner[n]
        harmed = scores[1:, p, c] < scores[1:, n, c]
        matrices[0] += np.bincount(pair, minlength=groups * groups)
        for i, take in enumerate([*harmed, harmed[1:].sum(0) >= 2], start=1):
            matrices[i] += np.bincount(pair[take], minlength=groups * groups)
    return matrices.reshape(len(COUNTS), groups, groups)


def summarize(counts):
    if np.any(counts[0] == 0):
        raise ValueError('Undefined harm rate: no correctly ranked center pairs')
    rates = {name: 100 * x / counts[0] for name, x in zip(COUNTS[1:], counts[1:])}
    rates['mean_shift'] = np.mean([rates[v] for v in VIEWS[2:]], axis=0)
    rates['mean_shift_minus_flip'] = rates['mean_shift'] - rates['flip']
    return rates


def run(root):
    path = root / 'task7.npz'
    meta = json.loads(path.with_suffix('.json').read_bytes())
    ranking_path = root / 'ranking.json'
    raw_ranking = ranking_path.read_bytes()
    reference = json.loads(raw_ranking)['stages']['7']
    if (meta['task'] != 7 or meta['smoke'] or meta['split'] != 'val' or meta['center_max_abs_logit_error'] != 0
            or hashlib.sha256(path.read_bytes()).hexdigest() != meta['scores_sha256']):
        raise ValueError('Invalid final-stage Validation capture or digest')
    with np.load(path, allow_pickle=False) as data:
        mask = data['eligible']
        if tuple(data['view_names']) != VIEWS or mask.dtype != np.bool_:
            raise ValueError('Unexpected capture views or common-eligibility mask')
        ids, targets, scores = data['sample_ids'][mask], data['targets'][mask], data['logits'][:, mask]
    keys = np.char.rpartition(ids.astype(str), '#person=')
    if not (np.all(keys[:, 1] == '#person=') and np.char.startswith(keys[:, 0], 'val:').all()
            and np.char.isdecimal(keys[:, 2]).all() and len(np.unique(ids)) == len(ids)):
        raise ValueError('Invalid original image/person roster')
    groups, owner = np.unique(keys[:, 0], return_inverse=True)
    if (len(ids) != reference['eligible_people'] or len(groups) != reference['eligible_images']
            or not np.isin(targets, (0, 1)).all() or not np.isfinite(scores).all()
            or targets.shape != (len(ids), 26) or scores.shape != (len(VIEWS), *targets.shape)):
        raise ValueError('Final-stage cohort or scores do not match the ranking audit')
    mats = pair_counts(targets, scores, owner, len(groups))
    total = mats.sum(axis=(1, 2))
    pooled = reference['pooled_counts']
    expected = [pooled['center_right'], *(pooled['views'][v]['strict_harmed'] for v in VIEWS[1:]),
                sum(pooled['shift_multiplicity']['harms_on_center_right'][2:])]
    np.testing.assert_array_equal(total, expected)
    np.testing.assert_array_equal(mats.diagonal(axis1=1, axis2=2), 0)
    rng = np.random.default_rng(1)
    # Same draw of original images for all metrics. Pair weight is the product of its two owners' counts.
    multiplicities = np.stack([np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
                               for _ in range(1000)]).astype(np.float64)
    draws = np.stack([((multiplicities @ m.astype(np.float64)) * multiplicities).sum(axis=1)
                      for m in mats])
    points, samples = summarize(total), summarize(draws)
    return dict(task=7, split='val', eligible_people=len(ids), eligible_original_images=len(groups),
                scores_sha256=meta['scores_sha256'], ranking_sha256=hashlib.sha256(raw_ranking).hexdigest(),
                counts=dict(zip(COUNTS, total.tolist())), replicates=1000, seed=1,
                metric='Pooled across classes; denominator is all strictly correct center positive/negative '
                       'person pairs of the same class from different original images. Ties are never reversals.',
                interval='Pointwise percentile 95%, image-cluster paired bootstrap, percentage points',
                estimates={name: dict(point=value, ci95=np.percentile(samples[name], [2.5, 97.5]).tolist())
                           for name, value in points.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root)
    output = args.root / 'harm_intervals.json'
    temporary = output.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temporary.replace(output)
    print(json.dumps(result['estimates'], indent=2), flush=True)
