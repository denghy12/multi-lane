"""Task-specific TRAIN folds and scoring for the existing rank-four gate."""

from functools import partial

import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision, task_indices
from scripts.emotic import d9_cls_anchored_gate_model as gate
from scripts.emotic import d9_cls_linear_probe as probe
from scripts.emotic.d9_box_attention_fit import image_mean
from scripts.emotic.d9_direction_permutation import batch_map


def _task_labels(task):
    if not 0 <= task < len(TASK_SIZES):
        raise ValueError(f'Invalid EMOTIC task: {task}')
    return tuple(CLASS_ORDER[index] for index in task_indices(task))


def _supervision(stage, labels):
    targets = np.asarray(stage.targets, dtype=np.float64)
    inverse = np.asarray(stage.inverse, dtype=np.int64)
    size = len(stage.image_ids)
    if (targets.shape != (len(inverse), len(labels)) or not len(inverse)
            or not np.isin(targets, [0, 1]).all() or (inverse < 0).any() or (inverse >= size).any()):
        raise ValueError('Expected one binary target view and image owner per scored person')
    if not (np.bincount(inverse, minlength=size) > 0).all():
        raise ValueError('Every selected original image must have a scored person')
    return targets, inverse, size


def make_task_folds(stage, task, smoke=False):
    """Use the earlier positive, negative and image-count balance for each task."""
    if task == 0:
        return probe.make_folds(stage, smoke=smoke)
    labels = _task_labels(task)
    targets, inverse, size = _supervision(stage, labels)
    if size < probe.FOLD_COUNT:
        raise ValueError('At least three original images are required')
    positive = np.zeros((size, len(labels)), dtype=np.float64)
    np.add.at(positive, inverse, targets)
    negative = np.bincount(inverse, minlength=size)[:, None] - positive
    load = np.column_stack((positive, negative, np.ones(size)))
    load /= np.maximum(load.sum(axis=0), 1)
    rng = np.random.default_rng(probe.SEED)
    shuffled = rng.permutation(size)
    order = shuffled[np.argsort(-load[shuffled].sum(axis=1), kind='stable')]
    fold_totals = np.zeros((probe.FOLD_COUNT, load.shape[1]), dtype=np.float64)
    folds = np.empty(size, dtype=np.int64)
    for image in order:
        trial = rng.permutation(probe.FOLD_COUNT)
        slot = trial[(fold_totals[trial] @ load[image]).argmin()]
        folds[image] = slot
        fold_totals[slot] += load[image]
    if not np.array_equal(np.unique(folds), np.arange(probe.FOLD_COUNT)):
        raise ValueError('Expected three nonempty original-image folds')
    if not smoke:
        for slot in range(probe.FOLD_COUNT):
            train = targets[folds[inverse] != slot]
            counts = train.sum(axis=0).astype(int)
            if ((counts == 0) | (counts == len(train))).any():
                raise ValueError(f'Task {task} TRAIN fold {slot} lacks positives or negatives: '
                                 f'{counts.tolist()} / {(len(train) - counts).tolist()}')
    return folds


def task_metrics(stage, logits, task):
    """Measure the classes newly introduced by a single head."""
    if task == 0:
        return probe.metrics(stage, logits)
    labels = _task_labels(task)
    targets, inverse, size = _supervision(stage, labels)
    logits = np.asarray(logits, dtype=np.float32)
    if logits.shape != targets.shape:
        raise ValueError('Expected one logit per person and current-task class')
    scores = torch.from_numpy(logits).sigmoid().numpy()
    bce_logits = logits.astype(np.float64)
    losses = np.logaddexp(0.0, bce_logits) - targets * bce_logits
    return dict(mAP=float(batch_map(logits[None], targets)[0]),
                image_bce=float(image_mean(losses.mean(axis=1), inverse, size).mean()),
                class_AP={name: 100 * average_precision(score, outcome)
                          for name, score, outcome in zip(labels, scores.T, targets.T)})


def fit_task(stage, weights, biases, task, smoke=False, folds=None):
    """Fit only the anchored rank-four per-image gate for this task head."""
    labels = _task_labels(task)
    if weights.shape != (gate.N_VIEWS, len(labels), gate.CLS_DIM) or biases.shape != weights.shape[:2]:
        raise ValueError(f'Head shapes must match the {len(labels)} classes in Task {task}')
    folds = make_task_folds(stage, task, smoke=smoke) if folds is None else folds
    return gate.fit('image_channel', stage, weights, biases, smoke=smoke, folds=folds,
                    score_fn=partial(task_metrics, task=task))
