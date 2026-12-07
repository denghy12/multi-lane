"""Independently replay the shrinkage-gate scores and bootstrap whole original images."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES


ARMS = ('A', 'B', 'C', 'D')
METHODS = ('fixed', *ARMS, *(f'{arm}_train_mean' for arm in ARMS))
REPEATS = 20
SEED = 1


def class_ap(probability, truth):
    # The official per-class AP sorts float32 sigmoid probabilities in descending
    # NumPy quicksort order. The final axis here is the original person order.
    order = np.argsort(np.ascontiguousarray(probability.T), axis=-1)[:, ::-1]
    hit = np.take_along_axis(truth.T, order, axis=1) == 1
    precision = hit.cumsum(axis=1) / np.arange(1, len(truth) + 1)
    return 100. * (precision * hit).sum(axis=1) / (hit.sum(axis=1) + 1.e-8)


def bootstrap_rows(owners, draws):
    # Every method and swap receives the same draws, including images with repeats.
    n = len(np.unique(owners))
    np.testing.assert_array_equal(np.unique(owners), np.arange(n))
    count = np.bincount(owners)
    groups = np.split(np.argsort(owners, kind='stable'), count.cumsum()[:-1])
    selections = np.random.default_rng(SEED).integers(n, size=(draws, n))
    rows = [np.concatenate([groups[i] for i in selection]) for selection in selections]
    return selections, rows


def score_one(logits, truth, owners, selections, rows):
    values = np.asarray(logits, dtype=np.float32)
    if values.shape != truth.shape or not np.isfinite(values).all():
        raise ValueError('Invalid prediction scores')
    probabilities = torch.from_numpy(np.ascontiguousarray(values)).sigmoid().numpy()
    class_scores = class_ap(probabilities, truth)
    values = values.astype(np.float64)
    per_person = (np.logaddexp(0., values) - truth * values).mean(axis=1)
    per_image = np.bincount(owners, weights=per_person) / np.bincount(owners)
    bounds_input = np.empty((len(rows), 2))
    for j, subset in enumerate(rows):
        bounds_input[j, 0] = class_ap(probabilities[subset], truth[subset]).mean()
    if rows:
        bounds_input[:, 1] = per_image[selections].mean(axis=1)
    return class_scores, np.array([class_scores.mean(), per_image.mean()]), bounds_input


def task6_diagnostics(z, truth, indices):
    col = indices.index(CLASS_ORDER.index('Sadness'))
    absent = ~np.any(truth[:, [indices.index(j) for j in (20, 21, 22)]], axis=1)
    values = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32)).sigmoid().numpy()
    order = np.argsort(values[:, col])[::-1]
    k = min(100, len(order))
    hit = values[:, [indices.index(j) for j in (20, 21, 22)]].max(axis=1) >= .9
    return dict(all_three_unmarked=int(absent.sum()), high_emotion_unmarked=int((absent & hit).sum()),
                top_count=k, sadness_positives=int(truth[:, col].sum()),
                sadness_hits_in_top=int(truth[order[:k], col].sum()))


def contrast(left, right, samples_l, samples_r):
    diff = left - right
    low, high = np.percentile(samples_l - samples_r, [2.5, 97.5], axis=0)
    return {name: dict(delta=float(diff[i]), interval_95=[float(low[i]), float(high[i])])
            for i, name in enumerate(('mAP', 'image_bce'))}


def replay_stage(out, split, tier, stage, draws, workers):
    task = stage['task']
    path = out / f'{split}_predictions/task{task}.npz'
    if sha256_file(path) != stage['prediction_sha256']:
        raise ValueError(f'Prediction archive changed: {path}')
    with np.load(path, allow_pickle=False) as data:
        truth = data['labels']
        owners = data['inverse']
        n = len(data['image_ids'])
        if (len(set(data['sample_ids'].tolist())) != len(truth) or len(truth) != len(owners)
                or len(set(data['image_ids'].tolist())) != n or not np.isin(truth, [0, 1]).all()):
            raise ValueError(f'Invalid cohort in {path}')
        np.testing.assert_array_equal(np.unique(owners), np.arange(n))
        past = sum(TASK_SIZES[:task])
        indices = list(range(past if tier == 'pilot' else 0, past + TASK_SIZES[task]))
        if truth.shape != (len(owners), len(indices)):
            raise ValueError(f'Wrong label columns in {path}: {truth.shape}')
        names = [CLASS_ORDER[j] for j in indices]
        if names != stage['classes'] or len(truth) != stage['people'] or n != stage['images']:
            raise ValueError(f'Scored cohort does not match summary for {path}')
        selections, rows = bootstrap_rows(owners, draws)
        vals, sims, per_method, diagnostic = {}, {}, {}, {}
        for name in METHODS:
            logits = data[name]
            ap, point, sampled = score_one(logits, truth, owners, selections, rows)
            expected = stage['metrics'][name]
            np.testing.assert_allclose(ap, [expected['class_AP'][c] for c in names], atol=2e-8, rtol=0)
            np.testing.assert_allclose(point, [expected['mAP'], expected['image_bce']], atol=2e-8, rtol=0)
            vals[name], sims[name] = point, sampled
            per_method[name] = dict(mAP=float(point[0]), image_bce=float(point[1]))
            if task in (6, 7):
                diagnostic[name] = task6_diagnostics(logits, truth, indices)
                if task == 6:
                    diag = diagnostic[name]
                    ref = expected['current_task_diagnostics']
                    np.testing.assert_array_equal(
                        [diag['all_three_unmarked'], diag['high_emotion_unmarked'], diag['sadness_hits_in_top']],
                        [ref['none_marked']['people'], ref['none_marked']['any_p90_people'], ref['Sadness_top100']['marked']])
        for arm in ARMS:
            key = f'{arm}_swap'
            all_swaps = data[key]
            if all_swaps.shape != (REPEATS, *truth.shape):
                raise ValueError(f'Wrong swap score shape in {path}: {all_swaps.shape}')
            def replay(scores):
                return score_one(scores, truth, owners, selections, rows)[1:]
            with ThreadPoolExecutor(max_workers=workers) as executor:
                points, sampled = zip(*executor.map(replay, all_swaps))
            vals[key] = np.mean(points, axis=0)
            sims[key] = np.mean(sampled, axis=0)
            expected = stage['swaps'][arm]
            np.testing.assert_allclose(points, np.column_stack([expected['per_repeat_mAP'],
                                                               expected['per_repeat_image_bce']]), atol=2e-7, rtol=0)
            np.testing.assert_allclose(vals[key], [expected['mean_mAP'], expected['mean_image_bce']],
                                       atol=2e-7, rtol=0)
            per_method[key] = dict(mAP=float(vals[key][0]), image_bce=float(vals[key][1]))
        pairs = [(arm, control) for arm in ARMS for control in ('fixed', arm+'_train_mean', arm+'_swap')]
        pairs.extend([('A', 'B'), ('C', 'D'), ('B', 'D')])
        paired = {f'{a}_minus_{b}': contrast(vals[a], vals[b], sims[a], sims[b]) for a, b in pairs} if draws else {}
        return dict(task=task, images=n, people=len(truth), class_order=names, metrics=per_method,
                    task6_diagnostics=diagnostic, paired=paired, draws=draws)


def run(out, tier, split, workers):
    report = json.loads((out / f'{split}_metrics.json').read_text())
    tasks = (0, 6) if tier == 'pilot' else tuple(range(8))
    if tuple(s['task'] for s in report['stages']) != tasks:
        raise ValueError('Unexpected stage coverage')
    draws = 12 if out.parent.name == 'smoke' else 400
    stages = []
    for stage in report['stages']:
        # Pilot head-only endpoints and final 26-class endpoint have paired intervals.
        n = draws if tier == 'pilot' or stage['task'] == 7 else 0
        stages.append(replay_stage(out, split, tier, stage, n, workers))
        print(f"{split} {tier} task{stage['task']} independently verified", flush=True)
    if tier == 'eight':
        for name in METHODS:
            points = [x['metrics'][name] for x in stages]
            expected = report['aggregate'][name]
            actual = [np.mean([p['mAP'] for p in points]), points[-1]['mAP'], points[-1]['image_bce']]
            np.testing.assert_allclose(actual, [expected['average_mAP'], expected['final_mAP'],
                                               expected['final_image_bce']], atol=2e-8, rtol=0)
    result = dict(split=split, tier=tier, draws=draws, seed=SEED, stages=stages,
                  paired_unit='original image with all its scored people',
                  swap_control='mean of 20 independently scored same-roster swaps in each draw')
    target = out / f'{split}_independent_audit.json'
    tmp = target.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(target)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='tier directory, e.g. .../formal/pilot')
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--workers', default=4, type=int)
    args = parser.parse_args()
    if args.out.name not in ('pilot', 'eight') or args.out.parent.name not in ('smoke', 'formal') or args.workers < 1:
        parser.error('Expected output ending in {smoke,formal}/{pilot,eight} and positive worker count')
    torch.set_num_threads(1)
    run(args.out, args.out.name, args.split, args.workers)
