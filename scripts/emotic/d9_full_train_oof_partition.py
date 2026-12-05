"""Seal a balanced original-image partition of the official Task 0 TRAIN cohort."""

import argparse
from pathlib import Path

import numpy as np

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import read_stage
from scripts.emotic.evaluate_d9_relation import write_json


FOLDS = 5
SEED = 1


def balanced_origins(labels, inverse, image_count):
    """Balance original count, scored people, and each class's two outcomes."""
    if image_count < FOLDS or not np.array_equal(np.unique(inverse), np.arange(image_count)):
        raise ValueError('Each of the five original-image folds needs scored people')
    if labels.ndim != 2 or len(labels) != len(inverse) or not np.isin(labels, [0, 1]).all():
        raise ValueError('Expected binary class outcomes with one TRAIN original per scored row')
    count = np.bincount(inverse, minlength=image_count)
    positive = np.zeros((image_count, labels.shape[1]), dtype=np.float64)
    np.add.at(positive, inverse, labels)
    load = np.column_stack((positive, count[:, None] - positive, count, np.ones(image_count)))
    load /= np.maximum(load.sum(axis=0), 1)
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(image_count)
    order = shuffled[np.argsort(-load[shuffled].sum(axis=1), kind='stable')]
    totals = np.zeros((FOLDS, load.shape[1]), dtype=np.float64)
    folds = np.empty(image_count, dtype=np.int64)
    for image in order:
        candidates = rng.permutation(FOLDS)
        chosen = candidates[(totals[candidates] @ load[image]).argmin()]
        folds[image] = chosen
        totals[chosen] += load[image]
    return folds


def manifest(anchored, mode):
    seal = anchored / 'validation_seal.json'
    archived = read(seal)['files']
    for name in ('train.npz', 'train.json'):
        require_digest(anchored / name, archived[name])
    stage = read_stage(anchored, 'train', mode == 'smoke')
    labels, inverse = stage.targets.numpy(), stage.inverse.numpy()
    folds = balanced_origins(labels, inverse, len(stage.image_ids))
    assignment = folds[inverse]
    parts = []
    for fold in range(FOLDS):
        held = assignment == fold
        train = labels[~held]
        if not held.any() or (mode == 'formal' and (not train.any(axis=0).all()
                                                    or not (train == 0).any(axis=0).all())):
            raise ValueError(f'Fold {fold} has insufficient TRAIN supervision')
        parts.append(dict(fold=fold, holdout_images=stage.image_ids[folds == fold].tolist(),
                          holdout_score_ids=stage.sample_ids[held].tolist(),
                          holdout_people=int(held.sum()),
                          holdout_full_roster_people=int(stage.counts[folds == fold].sum()),
                          holdout_positives=labels[held].sum(axis=0).astype(int).tolist(),
                          train_images=int((folds != fold).sum()), train_people=len(train),
                          train_positives=train.sum(axis=0).astype(int).tolist(),
                          cyclic_seen_fold=(fold + 1) % FOLDS))
    return dict(task=0, mode=mode, seed=SEED, n_folds=FOLDS,
                source_seal_sha256=sha256_file(seal), source_train_sha256=archived['train.npz'],
                all_image_ids=stage.image_ids.tolist(), all_score_ids=stage.sample_ids.tolist(),
                folds=parts)


def run(args):
    config = manifest(args.anchored, args.mode)
    path = args.out / 'folds.json'
    args.out.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != config:
            raise ValueError('Existing TRAIN partition differs from the replay')
    else:
        write_json(path, config)
    for row in config['folds']:
        print(f"Fold {row['fold']}: hold out {len(row['holdout_images'])} images, "
              f"{row['holdout_people']} scored people. TRAIN complement: {row['train_people']} people.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--anchored', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
