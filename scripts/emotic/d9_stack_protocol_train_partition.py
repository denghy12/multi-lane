"""Build one persistent, whole-original sevenfold assignment across an incremental schedule."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.runner import TASK_SIZES, fit_calibration_indices, task_indices
from scripts.emotic.d9_full_train_oof_eight_partition import balanced_extension
from scripts.emotic.d9_full_train_oof_partition import FOLDS, SEED, balanced_origins
from scripts.emotic.d9_sample_training import image_key


def smoke_images(image_ids, owners, folds, labels, reliable):
    """Keep complete originals, both outcomes where available, and several originals per fold."""
    features = np.column_stack((labels, 1 - labels, reliable, ~reliable))
    counts = np.zeros((len(image_ids), features.shape[1]), dtype=np.int64)
    np.add.at(counts, owners, features)
    rng = np.random.default_rng(SEED)
    keep = []
    for fold in range(FOLDS):
        available = rng.permutation(np.flatnonzero(folds == fold))
        present = counts[available] > 0
        missing = present.any(axis=0)
        chosen = []
        while missing.any():
            best = int(np.argmax(present[:, missing].sum(axis=1)))
            chosen.append(available[best])
            missing &= ~present[best]
        chosen = list(dict.fromkeys([*chosen, *available[:6]]))
        keep.extend(chosen)
    return np.isin(owners, keep)


def make_manifest(source, protocol, mode, *, assignment=None):
    sample_ids = np.asarray(source.sample_ids)
    images = np.array([image_key(person) for person in sample_ids])
    if len(np.unique(sample_ids)) != len(sample_ids):
        raise ValueError('Duplicate TRAIN person IDs')
    rows_by_task, stages = [], []
    counts = Counter(images)
    for task in range(len(TASK_SIZES)):
        columns = task_indices(task)
        rows, _ = fit_calibration_indices(source, columns, 0.)
        rows_by_task.append(np.array(rows))
        u, owners = np.unique(images[rows], return_inverse=True)
        y = np.array([[int(c in source.targets[i]) for c in columns] for i in rows])
        stages.append(SimpleNamespace(image_ids=u, inverse=torch.from_numpy(owners),
                                      targets=torch.from_numpy(y)))
    if assignment is None:
        first = stages[0]
        assignment0 = balanced_origins(first.targets.numpy(), first.inverse.numpy(), len(first.image_ids), FOLDS)
        frozen = [dict(fold=f, holdout_images=first.image_ids[assignment0 == f].tolist()) for f in range(FOLDS)]
        assignment = balanced_extension(stages, dict(folds=frozen))
    elif set(assignment) != set(images) or set(assignment.values()) != set(range(FOLDS)):
        raise ValueError('Expected the entire archived TRAIN image partition')
    tasks = {}
    folds = [dict(fold=f, cyclic_seen_fold=(f + 1) % FOLDS, holdout_images=[], task_holdouts={})
             for f in range(FOLDS)]
    union = set()
    for task, (rows, stage) in enumerate(zip(rows_by_task, stages)):
        y = stage.targets.numpy()
        owner = stage.inverse.numpy()
        local_fold = np.array([assignment[image] for image in stage.image_ids])
        if mode == 'smoke':
            mask = smoke_images(stage.image_ids, owner, local_fold, y,
                                np.asarray(source.face_reliable, dtype=bool)[rows])
            rows, y = rows[mask], y[mask]
        which = np.array([assignment[img] for img in images[rows]])
        chosen_images = sorted(set(images[rows].tolist()))
        union.update(chosen_images)
        tasks[str(task)] = dict(all_score_ids=sample_ids[rows].tolist(), all_image_ids=chosen_images,
                                official_people=len(rows), official_images=len(chosen_images))
        for row in folds:
            mask = which == row['fold']
            held_images = sorted(set(images[rows[mask]].tolist()))
            train_images = set(images[rows[~mask]].tolist())
            remaining = y[~mask]
            if (not mask.any() or not remaining.any(axis=0).all() or not (remaining == 0).any(axis=0).all()
                    or train_images.intersection(held_images)):
                raise ValueError(f"Empty or incompatible TRAIN outcomes at task {task}, fold {row['fold']}")
            row['task_holdouts'][str(task)] = dict(
                holdout_images=held_images, holdout_score_ids=sample_ids[rows[mask]].tolist(),
                holdout_positives=y[mask].sum(axis=0).tolist(), holdout_people=int(mask.sum()),
                holdout_full_roster_people=sum(counts[img] for img in held_images),
                train_images=len(train_images), train_people=len(remaining), train_positives=remaining.sum(0).tolist())
    # Smoke also obeys the full trajectory assignment if an image enters more than one task.
    for img in sorted(union):
        folds[assignment[img]]['holdout_images'].append(img)
    return dict(protocol=protocol, mode=mode, seed=SEED, n_folds=FOLDS, task_count=len(stages),
                task_sizes=list(TASK_SIZES), all_image_ids=sorted(union), folds=folds, tasks=tasks)
