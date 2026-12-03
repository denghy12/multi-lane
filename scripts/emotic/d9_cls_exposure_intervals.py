"""Recompute locked scores and paired image-bootstrap intervals on each official split."""
from pathlib import Path

import numpy as np
import torch

from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.evaluate_d9_relation import write_json


ROOT = Path('output/d9_cls_exposure/seed1/formal')
ARMS = ['fixed_old'] + [f'{role}_{arm}' for role in ('seen', 'unseen') for arm in
                         ('fixed_new', 'full_new', 'visible_new', 'full_new_train_mean', 'visible_new_train_mean')]
CONTRASTS = {f'unseen_minus_seen_{arm}': (f'unseen_{arm}', f'seen_{arm}')
             for arm in ('fixed_new', 'full_new', 'visible_new')}
for role in ('seen', 'unseen'):
    for arm, ref in [('fixed_new','fixed_old'), ('full_new','fixed_new'), ('visible_new','full_new'), ('visible_new','fixed_new'),
                     ('full_new','full_new_train_mean'), ('visible_new','visible_new_train_mean')]:
        target = f'{role}_{arm}'
        control = ref if ref == 'fixed_old' else f'{role}_{ref}'
        CONTRASTS[f'{target}_minus_{ref}'] = target, control


def evaluate(split):
    predictions = f'{split}_predictions.npz'
    manifest = 'validation_seal.json' if split == 'val' else 'test_manifest.json'
    require_digest(ROOT / predictions, read(ROOT / manifest)['files'][predictions])
    summary = read(ROOT / f'{split}_metrics.json')['metrics']
    with np.load(ROOT / predictions, allow_pickle=False) as data:
        labels, inverse, image_ids = [data[key] for key in ('targets', 'inverse', 'image_ids')]
        logits = np.stack([data[f'{arm}_logits'] for arm in ARMS])
        image_bce = np.stack([data[f'{arm}_image_bce'] for arm in ARMS])
    people = [np.flatnonzero(inverse == img) for img in range(len(image_ids))]
    scores = batch_map(logits, labels)
    for i, arm in enumerate(ARMS):
        np.testing.assert_allclose([scores[i], image_bce[i].mean()],
                                   [summary[arm]['mAP'], summary[arm]['image_bce']], rtol=0, atol=1e-6)
    rng = np.random.default_rng(20261203)
    draws = 400
    boot_ap, boot_bce = (np.empty((draws, len(ARMS))) for _ in range(2))
    for i in range(draws):
        sampled = rng.integers(len(image_ids), size=len(image_ids))
        rows = np.concatenate([people[j] for j in sampled])
        boot_ap[i] = batch_map(logits[:, rows], labels[rows])
        boot_bce[i] = image_bce[:, sampled].mean(axis=1)
    result = {}
    for name, (new, base) in CONTRASTS.items():
        i, j = ARMS.index(new), ARMS.index(base)
        result[name] = dict(mAP=float(scores[i]-scores[j]), mAP_ci95=np.quantile(
            boot_ap[:, i] - boot_ap[:, j], [.025,.975]).tolist(),
            image_bce=float((image_bce[i]-image_bce[j]).mean()), image_bce_ci95=np.quantile(
                boot_bce[:, i] - boot_bce[:, j], [.025,.975]).tolist())
    for arm in ('full_new', 'visible_new'):
        names = [f'unseen_{arm}', 'unseen_fixed_new', f'seen_{arm}', 'seen_fixed_new']
        cols = [ARMS.index(item) for item in names]
        signs = np.array([1., -1., -1., 1.])
        result[f'unseen_minus_seen_increment_of_{arm}'] = dict(
            mAP=float(scores[cols] @ signs),
            mAP_ci95=np.quantile(boot_ap[:, cols] @ signs, [.025,.975]).tolist(),
            image_bce=float(image_bce[cols].mean(axis=1) @ signs),
            image_bce_ci95=np.quantile(boot_bce[:, cols] @ signs, [.025,.975]).tolist())
    return result


if __name__ == '__main__':
    torch.set_num_threads(1)
    results = {split: evaluate(split) for split in ('val', 'test')}
    write_json(ROOT / 'paired_intervals.json', dict(draws=400, seed=20261203, unit='original image', splits=results))
    print('Replayed mAP and image BCE; paired intervals finished.', flush=True)
