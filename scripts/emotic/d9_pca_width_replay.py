"""Check all cumulative predictions against their sources and bootstrap final mAP contrasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.evaluate_d9_relation import write_json


METHODS = ('fixed_anchor', 'pca32', 'pca128', 'pca512')
CONTRASTS = ((1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2))


def interval(samples):
    return np.quantile(samples, [.025, .975], axis=0).T.tolist()


def replay(out, source, draws):
    result = {}
    for split in ('val', 'test'):
        report = json.loads((out / f'{split}_metrics.json').read_text())
        if len(report['stages']) != len(TASK_SIZES):
            raise ValueError(f'Incomplete stage coverage for {split}')
        for task, node in enumerate(report['stages']):
            name = f'{split}_predictions/task{task}.npz'
            with np.load(out / name) as new, np.load(source / name) as old:
                for field in ('image_ids', 'sample_ids', 'inverse', 'reliable', 'labels'):
                    np.testing.assert_array_equal(new[field], old[field])
                np.testing.assert_allclose(new['fixed_anchor'], old['fixed_anchor'], atol=1e-9, rtol=0)
                targets, owners = new['labels'], new['inverse']
                scores = np.stack([new[k] for k in METHODS])
                reference_error = np.abs(new['pca32'] - old['image_channel']).max()
            width = sum(TASK_SIZES[:task + 1])
            if targets.shape != (len(owners), width):
                raise ValueError(f'Incorrect prefix width for {split}/{task}')
            for method, logits in zip(METHODS, scores):
                truth = node['metrics'][method]
                probs = torch.from_numpy(logits).float().sigmoid().numpy()
                aps = [100 * average_precision(p, y) for p, y in zip(probs.T, targets.T)]
                np.testing.assert_allclose(aps, [truth['class_AP'][c] for c in CLASS_ORDER[:width]], atol=1e-7, rtol=0)
                np.testing.assert_allclose(np.mean(aps), truth['mAP'], atol=1e-7, rtol=0)
                logits = logits.astype(np.float32).astype(np.float64)
                per_person = (np.logaddexp(0, logits) - targets * logits).mean(1)
                per_image = np.bincount(owners, weights=per_person) / np.bincount(owners)
                np.testing.assert_allclose(np.mean(per_image), truth['image_bce'], atol=2e-7, rtol=0)
            print(f'{split} task {task}, old 32D max logit difference {reference_error:.3g}', flush=True)
        order = np.argsort(owners, kind='stable')
        members = np.split(order, np.cumsum(np.bincount(owners))[:-1])
        rng = np.random.default_rng(1)
        diffs = []
        for _ in range(draws):
            chosen = rng.integers(len(members), size=len(members))
            rows = np.concatenate([members[i] for i in chosen])
            ap = batch_map(scores[:, rows], targets[rows])
            diffs.append([ap[i] - ap[j] for i, j in CONTRASTS])
        cis = interval(diffs)
        result[split] = {f'{METHODS[i]}_minus_{METHODS[j]}': ci for (i, j), ci in zip(CONTRASTS, cis)}
    write_json(out / 'independent_replay.json', dict(final_mAP_95pct=result, draws=draws, seed=1))
    print('Replayed 8 cumulative stages, 4 methods, per-class AP and original-image BCE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=400)
    args = parser.parse_args()
    torch.set_num_threads(1)
    replay(args.out, args.source, args.draws)
