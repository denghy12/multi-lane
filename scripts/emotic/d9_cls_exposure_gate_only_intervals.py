"""Recompute official scores and image-paired differences for the frozen-head gate."""
from pathlib import Path

import numpy as np
import torch

from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.evaluate_d9_relation import write_json


ROOT = Path('output/d9_cls_exposure_gate_only/seed1/formal')
SEED = 20261203
DRAWS = 400
SHUFFLES = 20
SINGLE = ('fixed_old', 'seen', 'unseen', 'seen_mean', 'unseen_mean')
METHODS = (*SINGLE, 'seen_shuffle', 'unseen_shuffle')


def collapse_repetitions(values):
    """Use the mean of 20 metrics, preserving each shuffle's independent ranking."""
    return np.concatenate((values[:len(SINGLE)], [values[len(SINGLE):len(SINGLE) + SHUFFLES].mean()],
                           [values[len(SINGLE) + SHUFFLES:].mean()]))


def image_losses(logits, targets, inverse, images):
    counts = np.bincount(inverse, minlength=images)
    if len(counts) != images or (counts == 0).any():
        raise ValueError('Every original must have at least one scored person')
    # The official evaluator casts predictions to float32 before computing BCE in float64.
    x = logits.astype(np.float32).astype(np.float64)
    per_person = (np.logaddexp(0, x) - targets * x).mean(axis=-1)
    return np.stack([np.bincount(inverse, weights=row, minlength=images) / counts for row in per_person])


def contrasts(scores):
    fixed, seen, unseen, seen_mean, unseen_mean, seen_shuffle, unseen_shuffle = scores.T
    return {
        'seen_minus_fixed': seen - fixed, 'unseen_minus_fixed': unseen - fixed,
        'unseen_minus_seen': unseen - seen,
        'seen_minus_mean': seen - seen_mean, 'unseen_minus_mean': unseen - unseen_mean,
        'seen_minus_shuffle': seen - seen_shuffle, 'unseen_minus_shuffle': unseen - unseen_shuffle,
        'unseen_minus_seen_own_minus_shuffle': (unseen - unseen_shuffle) - (seen - seen_shuffle),
        'unseen_minus_seen_own_minus_mean': (unseen - unseen_mean) - (seen - seen_mean),
    }


def read_split(split):
    manifest_name = 'validation_seal.json' if split == 'val' else 'test_manifest.json'
    manifest = read(ROOT / manifest_name)
    if split == 'test':
        require_digest(ROOT / 'validation_seal.json', manifest['validation_seal_sha256'])
    prediction_file = f'{split}_predictions.npz'
    metrics_file = f'{split}_metrics.json'
    for name in (prediction_file, metrics_file):
        require_digest(ROOT / name, manifest['files'][name])
    with np.load(ROOT / prediction_file, allow_pickle=False) as data:
        targets, inverse, ids = (data[name] for name in ('targets', 'inverse', 'image_ids'))
        single = np.stack([data[name + '_logits'] for name in SINGLE])
        shuffles = [data[name + '_shuffle_logits'] for name in ('seen', 'unseen')]
    if (targets.shape != (len(inverse), 5) or single.shape[1:] != targets.shape
            or any(values.shape != (SHUFFLES, *targets.shape) for values in shuffles)
            or ids.shape != (len(set(ids.tolist())),) or inverse.ndim != 1 or inverse.dtype.kind not in 'iu'
            or np.any(inverse >= len(ids)) or np.any(inverse < 0)):
        raise ValueError(f'Invalid original-image or saved prediction dimensions in {split}')
    return np.concatenate((single, *shuffles)), targets, inverse, len(ids), read(ROOT / metrics_file)['metrics']


def evaluate(split):
    logits, targets, inverse, images, summary = read_split(split)
    people = [np.flatnonzero(inverse == image) for image in range(images)]
    by_image = image_losses(logits, targets, inverse, images)
    full_maps = collapse_repetitions(batch_map(logits, targets))
    full_bces = collapse_repetitions(by_image.mean(axis=1))
    metrics = {}
    for name, ap, bce in zip(METHODS, full_maps, full_bces):
        recorded = summary[name].get('mean', summary[name])
        np.testing.assert_allclose((ap, bce), (recorded['mAP'], recorded['image_bce']), rtol=0, atol=1e-6)
        metrics[name] = dict(mAP=float(ap), image_bce=float(bce))

    rng = np.random.default_rng(SEED)
    maps, bces = (np.empty((DRAWS, len(METHODS))) for _ in range(2))
    for draw in range(DRAWS):
        selected = rng.integers(images, size=images)
        indices = np.concatenate([people[image] for image in selected])
        maps[draw] = collapse_repetitions(batch_map(logits[:, indices], targets[indices]))
        bces[draw] = collapse_repetitions(by_image[:, selected].mean(axis=1))
    ap_draws, bce_draws = contrasts(maps), contrasts(bces)
    ap_obs, bce_obs = contrasts(full_maps), contrasts(full_bces)
    intervals = {name: dict(mAP=float(ap_obs[name]),
                            mAP_ci95=np.quantile(ap_draws[name], [.025, .975]).tolist(),
                            image_bce=float(bce_obs[name]),
                            image_bce_ci95=np.quantile(bce_draws[name], [.025, .975]).tolist())
                 for name in ap_obs}
    return dict(images=images, scored_people=len(inverse), recomputed=metrics, contrasts=intervals)


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = {split: evaluate(split) for split in ('val', 'test')}
    write_json(ROOT / 'paired_intervals.json', dict(seed=SEED, draws=DRAWS, shuffles=SHUFFLES,
               unit='original image', conditioning='fixed models, training samples and shuffle assignments',
               splits=result))
    print('Recomputed locked metrics and paired intervals for both evaluation splits.', flush=True)
