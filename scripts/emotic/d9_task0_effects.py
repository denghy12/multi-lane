"""Audit raw predictions and estimate paired, original-level uncertainty of Task 0 effects."""
import argparse
import json
import itertools
from pathlib import Path
import numpy as np


ARMS = [''.join(bits) for bits in itertools.product('01', repeat=3)]
FACTORS = ('normalization', 'sampling_and_augmentation', 'precision')


def read(path):
    return json.loads(path.read_text())


def ap(predictions, labels):
    # Project convention uses numpy argsort on the sigmoid probabilities.
    index = np.argsort(predictions, axis=-1)[..., ::-1]
    y = np.take_along_axis(labels[None], index, axis=-1)
    rank = np.arange(1, y.shape[-1] + 1)
    return 100 * (y.cumsum(-1) * y / rank).sum(-1) / (y.sum(-1, dtype=np.float64) + 1e-8)


def contrasts(scores):
    result = {'111-000': scores[7]-scores[0]}
    for bit, name in enumerate(FACTORS):
        mask = 4 >> bit
        pairs = []
        for i, a in enumerate(ARMS):
            if not i & mask:
                key = ARMS[i+mask] + '-' + a
                result[key] = scores[i+mask] - scores[i]
                pairs.append(result[key])
        result[name] = np.mean(pairs, axis=0)
    return result


def analyze(root, split, repeats):
    observed = []
    for arm in ARMS:
        with np.load(root / arm / (split+'.npz')) as z:
            if not observed:
                ids, targets = z['ids'], z['targets']
            np.testing.assert_array_equal(ids, z['ids'])
            np.testing.assert_array_equal(targets, z['targets'])
            observed.append(z['scores'].T)
    labels = targets.T
    scores = np.stack(observed)
    individual_ap = ap(scores, labels)
    for i, arm in enumerate(ARMS):
        stored = read(root / arm / (split+'.json'))
        np.testing.assert_allclose(individual_ap[i], stored['per_class_ap'], atol=1e-9, rtol=0)
    original = [person.rsplit('#person=', 1)[0] for person in ids]
    groups = {}
    for i, key in enumerate(original):
        groups.setdefault(key, []).append(i)
    people = [np.array(row, dtype=np.int32) for row in groups.values()]
    rng = np.random.default_rng(1)
    # The same resampled original roster is used in every arm, including all its people.
    draws = []
    for _ in range(repeats):
        rows = np.concatenate([people[i] for i in rng.integers(len(people), size=len(people))])
        draws.append(ap(scores[..., rows], labels[:, rows]).mean(-1))
    estimates = contrasts(individual_ap.mean(-1))
    distribution = contrasts(np.asarray(draws).T)
    bounds = {key:dict(delta=float(delta), ci95=np.percentile(distribution[key],[2.5,97.5]).tolist())
              for key, delta in estimates.items()}
    return dict(people=len(ids), images=len(groups), estimates=bounds,
                class_differences={k:v.tolist() for k,v in contrasts(individual_ap).items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['smoke','formal'])
    args = p.parse_args()
    root = Path('output/d9_task0_factors/seed1') / args.phase
    summary = read(root/'summary.json')
    repeats = 1000 if args.phase == 'formal' else 5
    report = dict(repeats=repeats, seed=1, classes=read(root/'000/config.json')['classes'],
                  unit='original image, fixed fitted models', arms=summary['scores'])
    for split in ('val', 'test'):
        report[split] = analyze(root, split, repeats)
        print(split, report[split]['estimates'], flush=True)
    (root/'effects.json').write_text(json.dumps(report, indent=2)+'\n')
