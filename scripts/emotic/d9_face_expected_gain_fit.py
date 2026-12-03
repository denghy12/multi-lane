"""Fit visual and text-assisted Face gain forecasts without training on evaluation originals."""
import numpy as np

from scripts.emotic.d9_clip_face_signal_eval import FOLDS, LABELS, apply_calibration, fit_calibration, fold_ids
from scripts.emotic.d9_face_expected_gain_model import fit_model, make_features, predict


ARMS = ('visual', 'visual_text')


def _fit_inputs(rows):
    ids = np.asarray(rows['image_ids'])
    x = np.asarray(rows['text_cosine'], dtype=np.float64)
    targets = np.asarray(rows['targets'])
    inverse = np.asarray(rows['inverse'])
    reliable = np.asarray(rows['reliable'])
    gain = np.asarray(rows['bce_gain'], dtype=np.float64)
    folds = np.asarray(rows['fold_ids'])
    if (ids.ndim != 1 or x.shape != (len(ids), len(LABELS)) or not np.isfinite(x).all()
            or not np.array_equal(folds, fold_ids(ids)) or folds.dtype.kind not in 'iu'
            or inverse.ndim != 1 or inverse.dtype.kind not in 'iu' or not len(inverse)
            or np.any(inverse < 0) or np.any(inverse >= len(ids))
            or targets.shape != (len(inverse), len(LABELS)) or not np.isin(targets, [0, 1]).all()
            or reliable.shape != inverse.shape or reliable.dtype != np.bool_
            or gain.shape != (len(ids),) or not np.isfinite(gain).all()):
        raise ValueError('Expected sealed Task 0 TRAIN original folds, scored people, and action gains')
    sizes = np.bincount(inverse, minlength=len(ids))
    if np.any(sizes == 0):
        raise ValueError('Missing scored person for a TRAIN original')
    fraction_positive = np.zeros_like(x)
    np.add.at(fraction_positive, inverse, targets)
    fraction_positive /= sizes[:, None]
    usable = np.bincount(inverse[reliable], minlength=len(ids)) > 0
    return x, fraction_positive, gain, folds, usable


def _fit_models(visual, rows, reference, gain, mask):
    text, text_names = make_features(rows, reference)
    matrices = {'visual': visual[0], 'visual_text': text}
    names = {'visual': list(visual[1]), 'visual_text': list(text_names)}
    models = {arm: fit_model(features, gain, mask) for arm, features in matrices.items()}
    return models, names, matrices


def fit_and_crossfit(rows):
    """Each outer test fold is excluded from both teacher calibration and gain fitting."""
    x, y, gain, folds, usable = _fit_inputs(rows)
    visual = make_features(rows)
    oof = {arm: np.empty((len(x), 2), dtype=np.float64) for arm in ARMS}
    out_of_fold_teacher = np.empty_like(x)
    counts = []
    # Inner fold pairs are symmetric; reuse their fitted sigmoid parameters.
    pair_calibrations = {}
    for outer in range(FOLDS):
        test = folds == outer
        train = ~test
        teacher = np.empty_like(x)
        for inner in range(FOLDS):
            if inner == outer:
                continue
            hold = folds == inner
            pair = tuple(sorted((outer, inner)))
            if pair not in pair_calibrations:
                keep = train & ~hold
                pair_calibrations[pair] = fit_calibration(x[keep], y[keep])
            teacher[hold] = apply_calibration(pair_calibrations[pair], x[hold])
        outer_calibration = fit_calibration(x[train], y[train])
        teacher[test] = apply_calibration(outer_calibration, x[test])
        out_of_fold_teacher[test] = teacher[test]
        models, _, matrices = _fit_models(visual, rows, teacher, gain, train & usable)
        for arm in ARMS:
            oof[arm][test] = predict(models[arm], matrices[arm][test])
        counts.append(dict(outer=outer, calibration_originals=int(train.sum()),
                           gain_training_originals=int((train & usable).sum()),
                           held_originals=int(test.sum()), held_actionable=int((test & usable).sum())))
    models, names, _ = _fit_models(visual, rows, out_of_fold_teacher, gain, usable)
    state = dict(models=models, feature_names=names, labels=list(LABELS),
                 calibration=fit_calibration(x, y).tolist())
    diagnostics = dict(originals=len(x), gain_training_originals=int(usable.sum()), outer_folds=counts)
    if 'calibrated_teacher' in rows:
        archived = np.asarray(rows['calibrated_teacher'])
        np.testing.assert_allclose(out_of_fold_teacher, archived, rtol=0, atol=1e-10)
        diagnostics['previous_oof_teacher_max_abs'] = float(np.abs(out_of_fold_teacher - archived).max())
    return state, oof, diagnostics


def infer(rows, state):
    """Use only new-image inputs, the full TRAIN calibrator, and the two sealed gain models."""
    if state['labels'] != list(LABELS):
        raise ValueError('Gain model label order differs from Task 0')
    reference = apply_calibration(np.asarray(state['calibration']), np.asarray(rows['text_cosine']))
    predictions = {}
    for arm in ARMS:
        features, names = make_features(rows, reference if arm == 'visual_text' else None)
        if list(names) != state['feature_names'][arm]:
            raise ValueError(f'Unexpected feature order for {arm}')
        predictions[arm] = predict(state['models'][arm], features)
    return predictions
