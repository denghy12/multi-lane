"""Task 0 linear CLS readouts with image-grouped cross-validation on TRAIN."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from multi_lane.track_a.runner import CLASS_ORDER, average_precision, task_indices
from scripts.emotic.d9_box_attention_fit import image_mean
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.r1_asymmetric_forward import fuse_logits


MODES = ('full', 'fixed_cls', 'concat')
L2_GRID = (1e-5, 1e-4, 1e-3, 1e-2)
SMOKE_L2_GRID = (1e-3, 1e-2)
MAX_ITER = 250
SMOKE_MAX_ITER = 30
FOLD_COUNT = 3
SEED = 1
LABELS = tuple(CLASS_ORDER[index] for index in task_indices(0))


def design_matrix(mode, stage):
    """Read native 512-d CLS values in their existing normalized coordinates."""
    if mode not in MODES:
        raise ValueError(f'Unrecognized linear readout: {mode}')
    rows = np.asarray(stage.score_rows, dtype=np.int64)
    cls = np.asarray(stage.cls, dtype=np.float32)[rows]
    if mode == 'full':
        return np.ascontiguousarray(cls[:, 0], dtype=np.float64)
    reliable = np.asarray(stage.roster_reliable, dtype=bool)[rows]
    cls[~reliable, 2] = 0
    if mode == 'fixed_cls':
        fixed = fuse_logits(*(torch.from_numpy(cls[:, slot]) for slot in range(3)),
                            torch.from_numpy(reliable))
        return fixed.numpy().astype(np.float64)
    return cls.reshape(len(rows), -1).astype(np.float64)


def _supervision(stage):
    targets = np.asarray(stage.targets, dtype=np.float64)
    inverse = np.asarray(stage.inverse, dtype=np.int64)
    size = len(stage.image_ids)
    if (targets.shape != (len(inverse), len(LABELS)) or not len(inverse)
            or not np.isin(targets, [0, 1]).all() or (inverse < 0).any() or (inverse >= size).any()):
        raise ValueError('Expected aligned binary labels and one image owner per supervised person')
    if not (np.bincount(inverse, minlength=size) > 0).all():
        raise ValueError('Every image in the fitting set must have a supervised row')
    return targets, inverse, size


def _fold_support(folds, targets, inverse, size, smoke):
    if (folds.shape != (size,) or folds.dtype.kind not in 'iu'
            or not np.array_equal(np.unique(folds), np.arange(FOLD_COUNT))):
        raise ValueError('Expected three nonempty original-image folds')
    rows = folds[inverse]
    summary = []
    for slot in range(FOLD_COUNT):
        held = rows == slot
        train_targets, fold_targets = targets[~held], targets[held]
        positive_counts = train_targets.sum(axis=0).astype(int)
        negative_counts = len(train_targets) - positive_counts
        if not smoke and ((positive_counts == 0) | (negative_counts == 0)).any():
            raise ValueError(f'Original-image fold {slot} lacks TRAIN positives or negatives: '
                             f'{positive_counts.tolist()} / {negative_counts.tolist()}')
        summary.append(dict(fold=slot, train_images=int((folds != slot).sum()),
                            held_images=int((folds == slot).sum()), train_people=len(train_targets),
                            held_people=len(fold_targets), train_positives=positive_counts.tolist(),
                            train_negatives=negative_counts.tolist(),
                            held_positives=fold_targets.sum(axis=0).astype(int).tolist()))
    return summary


def make_folds(stage, smoke=False):
    """Balance class positives and negatives and the image count deterministically."""
    targets, inverse, size = _supervision(stage)
    if size < FOLD_COUNT:
        raise ValueError('At least three original images are required')
    positive = np.zeros((size, len(LABELS)), dtype=np.float64)
    np.add.at(positive, inverse, targets)
    negative = np.bincount(inverse, minlength=size)[:, None] - positive
    load = np.column_stack((positive, negative, np.ones(size)))
    load /= np.maximum(load.sum(axis=0), 1)
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(size)
    order = shuffled[np.argsort(-load[shuffled].sum(axis=1), kind='stable')]
    fold_totals = np.zeros((FOLD_COUNT, load.shape[1]), dtype=np.float64)
    folds = np.empty(size, dtype=np.int64)
    for image in order:
        # The rest of the increase in squared imbalance is constant across folds.
        trial = rng.permutation(FOLD_COUNT)
        slot = trial[(fold_totals[trial] @ load[image]).argmin()]
        folds[image] = slot
        fold_totals[slot] += load[image]
    _fold_support(folds, targets, inverse, size, smoke)
    return folds


def _image_weights(inverse, size):
    counts = np.bincount(inverse, minlength=size)
    return 1.0 / (counts[inverse] * np.count_nonzero(counts))


def _fit_linear(features, targets, weights, images, l2, max_iter, smoke):
    width = features.shape[1]
    active = (targets != targets[0]).any(axis=0)
    if not smoke and not active.all():
        raise ValueError('Every label must have both outcomes in a formal fit')
    # A finite starting intercept is also the fitted constant for one-outcome
    # labels in smoke runs. Formal fits leave all intercepts unpenalized.
    prevalence = (weights @ targets * images + 0.5) / (images + 1)
    bias = np.log(prevalence / (1.0 - prevalence))
    kernel = np.zeros((width, len(LABELS)), dtype=np.float64)
    active_count = int(active.sum())
    if not active_count:
        return dict(kernel=kernel, bias=bias), dict(iterations=0, status=0, missing_labels=list(LABELS))
    outcomes = np.ascontiguousarray(targets[:, active])
    person_weights = weights[:, None] / len(LABELS)

    def objective(flat):
        matrix = flat[:-active_count].reshape(width, active_count)
        logits = features @ matrix + flat[-active_count:]
        values = np.logaddexp(0.0, logits) - outcomes * logits
        loss = (values * person_weights).sum() + 0.5 * l2 * np.square(matrix).sum()
        difference = (expit(logits) - outcomes) * person_weights
        grad = features.T @ difference + l2 * matrix
        return loss, np.concatenate((grad.ravel(), difference.sum(axis=0)))

    initial = np.concatenate((kernel[:, active].ravel(), bias[active]))
    result = minimize(objective, initial, method='L-BFGS-B', jac=True,
                      options={'maxiter': max_iter, 'ftol': 1e-10, 'gtol': 1e-6})
    maxed = result.status == 1 and result.nit == max_iter
    if not (result.success or maxed) or not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise RuntimeError(f'Linear fit failed: {result.message}')
    kernel[:, active] = result.x[:-active_count].reshape(width, active_count)
    bias[active] = result.x[-active_count:]
    return dict(kernel=kernel, bias=bias), dict(iterations=int(result.nit), status=int(result.status),
                                              missing_labels=[name for name, flag in zip(LABELS, active) if not flag])


def _predict(features, params):
    return (features @ params['kernel'] + params['bias']).astype(np.float32)


def predict(mode, stage, params):
    return _predict(design_matrix(mode, stage), params)


def metrics(stage, logits):
    targets, inverse, size = _supervision(stage)
    logits = np.asarray(logits, dtype=np.float32)
    scores = torch.from_numpy(logits).sigmoid().numpy()
    bce_logits = logits.astype(np.float64)
    losses = np.logaddexp(0.0, bce_logits) - targets * bce_logits
    return dict(mAP=float(batch_map(logits[None], targets)[0]),
                image_bce=float(image_mean(losses.mean(axis=1), inverse, size).mean()),
                class_AP={name: 100 * average_precision(score, outcome)
                          for name, score, outcome in zip(LABELS, scores.T, targets.T)})


def fit(mode, stage, smoke=False, folds=None):
    """Rank L2 strengths by pooled original-image OOF predictions; then refit."""
    features = design_matrix(mode, stage)
    targets, inverse, size = _supervision(stage)
    if len(features) != len(targets):
        raise ValueError('The design matrix must align with the supervised labels')
    folds = make_folds(stage, smoke=smoke) if folds is None else np.asarray(folds)
    support = _fold_support(folds, targets, inverse, size, smoke)
    row_folds = folds[inverse]
    strengths = SMOKE_L2_GRID if smoke else L2_GRID
    steps = SMOKE_MAX_ITER if smoke else MAX_ITER
    oof = {l2: np.empty(targets.shape, dtype=np.float32) for l2 in strengths}
    fold_fit = {l2: [] for l2 in strengths}
    for slot in range(FOLD_COUNT):
        held = row_folds == slot
        train_features, train_targets = features[~held], targets[~held]
        held_features = features[held]
        train_weights = _image_weights(inverse[~held], size)
        for l2 in strengths:
            params, stats = _fit_linear(train_features, train_targets, train_weights, support[slot]['train_images'],
                                        l2, steps, smoke)
            oof[l2][held] = _predict(held_features, params)
            fold_fit[l2].append(stats)
    scores = {l2: metrics(stage, oof[l2]) for l2 in strengths}
    selected = max(strengths, key=lambda l2: (scores[l2]['mAP'], -scores[l2]['image_bce'], l2))
    params, refit = _fit_linear(features, targets, _image_weights(inverse, size), size, selected, steps, smoke)
    report = dict(selected_l2=selected, oof_metrics=scores[selected], train_metrics=metrics(stage, _predict(features, params)),
                  candidates=[dict(l2=l2, oof_metrics=scores[l2], folds=fold_fit[l2]) for l2 in strengths],
                  fold_support=support, refit=refit, parameters=params['kernel'].size + params['bias'].size)
    return params, report, oof[selected]
