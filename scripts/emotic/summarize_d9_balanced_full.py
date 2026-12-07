"""Verify the paired training histories and recompute Full and fusion mAP."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from multi_lane.track_a.runner import average_precision


def read(path):
    return json.loads(path.read_text())


def training_comparison(first, second):
    gaps = np.zeros(2, dtype=int)
    updates = 0
    for task in range(8):
        a, b = [read(path / 'history' / f'task{task}.json') for path in (first, second)]
        assert a['train_ids_sha256'] == b['train_ids_sha256']
        assert len(a['epochs']) == len(b['epochs']) == 30
        for left, right in zip(a['epochs'], b['epochs']):
            for key in ('epoch', 'people', 'class_positives', 'updates', 'lr'):
                assert left[key] == right[key]
            before, after = [np.asarray(r['zero_batches']) for r in (left, right)]
            assert np.all(after <= before)
            if before.sum() == 0:
                assert left['order_sha256'] == right['order_sha256']
            gaps += [before.sum(), after.sum()]
            updates += left['updates']
    assert updates == 13950
    return dict(updates=updates, random_gaps=int(gaps[0]), balanced_gaps=int(gaps[1]))


def checked_split(first, second, split):
    dirs = [p / 'evaluation' / split for p in (first, second)]
    reports = [read(p / 'result.json') for p in dirs]
    for task in range(8):
        paths = [p / f'task{task}.npz' for p in dirs]
        for report, p in zip(reports, paths):
            assert hashlib.sha256(p.read_bytes()).hexdigest() == report['stages'][task]['scores_sha256']
        with np.load(paths[0]) as a, np.load(paths[1]) as b:
            for key in ('sample_ids', 'targets', 'reliable', 'historical_branch_logits'):
                np.testing.assert_array_equal(a[key], b[key])
            for data, report in zip((a,b), reports):
                targets = data['targets']
                for method in ('full', 'fixed'):
                    logits = data[method]
                    assert logits.shape == targets.shape and np.isfinite(logits).all()
                    all_people = torch.ones(len(targets), dtype=torch.bool)
                    scores = torch.from_numpy(logits)[all_people].sigmoid().numpy()
                    ap = [100 * average_precision(s, y) for s,y in zip(scores.T, targets.T)]
                    expected = report['stages'][task]['metrics'][method]
                    np.testing.assert_allclose(ap, expected['per_class_ap'], rtol=0, atol=1e-8)
    result = {}
    for method in ('full', 'fixed'):
        metrics = {}
        for key in ('final_mAP', 'average_mAP'):
            a,b = [report['summary'][method][key] for report in reports]
            metrics[key] = dict(random=a, balanced=b, delta=b-a)
        result[method] = metrics
    return result


def summarize(root):
    torch.set_num_threads(2)
    result = {}
    for seed in (0,1,2):
        random, balanced = [root / f'seed{seed}' / arm for arm in ('random','balanced')]
        result[seed] = dict(train=training_comparison(random, balanced))
        for split in ('val','test'):
            result[seed][split] = checked_split(random, balanced, split)
    averages = {
        split: {method: {key: {arm: mean(row[split][method][key][arm] for row in result.values())
                               for arm in ('random','balanced','delta')}
                         for key in ('final_mAP','average_mAP')} for method in ('full','fixed')}
        for split in ('val','test')}
    return dict(seeds=result, mean=averages)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    result = summarize(args.root)
    (args.root / 'paired_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result['mean'], indent=2))
