"""Score all incremental prefixes after aligning eight prediction heads by person ID."""
import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_oracle_metrics import image_means


METHODS = ('off', 'own', 'shuffled', 'weighted')
PAIRS = (('own', 'off'), ('own', 'shuffled'), ('weighted', 'own'),
         ('weighted', 'off'), ('shuffled', 'off'))
BOOTSTRAP_SEED = 1


def _align(heads, fields=(*METHODS, 'teacher_prob')):
    if not 1 <= len(heads) <= len(TASK_SIZES):
        raise ValueError('Expected one prediction head per incremental task')
    ref = heads[0]
    ids = np.asarray(ref['roster_ids'])
    n = len(ids)
    if ids.shape != (n,) or not n or len(set(ids.tolist())) != n:
        raise ValueError('Expected unique visible target person IDs')
    images, row_ids, targets = (np.asarray(ref[k]) for k in ('image_ids', 'row_ids', 'targets26'))
    if (images.shape != (n,) or row_ids.shape != (n,) or row_ids.dtype.kind not in 'iu'
            or (row_ids < -1).any() or targets.shape != (n, len(CLASS_ORDER))):
        raise ValueError('Invalid original-image IDs, annotation indices or label matrix')
    valid = row_ids >= 0
    if len(set(row_ids[valid].tolist())) != valid.sum() or not np.isin(targets[valid], [0, 1]).all():
        raise ValueError('Official annotation indices must be unique with 26 binary targets')
    scores = {k: [] for k in fields}
    for task, head in enumerate(heads):
        source_ids = np.asarray(head['roster_ids'])
        if source_ids.shape != ids.shape:
            raise ValueError(f'Mismatched complete person roster at Task {task}')
        offset = {person: i for i, person in enumerate(source_ids)}
        if set(offset) != set(ids.tolist()):
            raise ValueError(f'Mismatched person IDs at Task {task}')
        ix = np.asarray([offset[person] for person in ids])
        for key, values in (('image_ids', images), ('row_ids', row_ids), ('targets26', targets)):
            np.testing.assert_array_equal(np.asarray(head[key])[ix], values,
                                          err_msg=f'Mismatched {key} at Task {task}')
        for key in scores:
            v = np.asarray(head[key])
            if v.shape != (n, TASK_SIZES[task]) or not np.isfinite(v).all():
                raise ValueError(f'Invalid {key} for head {task}')
            if key == 'teacher_prob' and ((v < 0) | (v > 1)).any():
                raise ValueError(f'Teacher probabilities must be in [0, 1] at Task {task}')
            scores[key].append(v[ix])
    # The project evaluator uses array order to break tied probabilities.
    rows = np.flatnonzero(valid)
    rows = rows[np.argsort(row_ids[rows], kind='stable')]
    scores = {k: np.concatenate(v, axis=1)[rows] for k, v in scores.items()}
    return images[rows], targets[rows], scores


def _teacher_counts(q, y):
    positive = q.astype(np.float32) > np.float32(.3)
    result = {}
    for name, marked, annotated in zip(CLASS_ORDER, positive.T, y.T):
        count = len(marked)
        actual = int(annotated.sum())
        predicted = int(marked.sum())
        hit = int(np.count_nonzero(marked & (annotated == 1)))
        result[name] = dict(people=count, teacher_positive=predicted, actual_positive=actual,
                            true_positive=hit, false_positive=predicted-hit, false_negative=actual-hit,
                            positive_rate=predicted/count, prevalence=actual/count,
                            precision=hit/predicted if predicted else None,
                            recall=hit/actual if actual else None)
    return result


def _paired_bootstrap(z, y, owners, counts, loss, metrics, draws, methods, contrasts):
    # Sample the same set of original images for every method, with all scored people
    # from each draw. Image-weighted BCE gives equal mass to each sampled original.
    groups = np.split(np.argsort(owners, kind='stable'), np.cumsum(counts)[:-1])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.empty((draws, len(methods), 2))
    for draw in range(draws):
        chosen = rng.integers(len(counts), size=len(counts))
        people = np.concatenate([groups[i] for i in chosen])
        boot[draw, :, 0] = batch_map(z[:, people], y[people])
        boot[draw, :, 1] = loss[:, chosen].mean(axis=1)
    result = {}
    for name, coefficients in contrasts.items():
        diffs = sum(weight * boot[:, methods.index(key)] for key, weight in coefficients.items())
        bounds = np.quantile(diffs, [.025, .975], axis=0)
        result[name] = {
            metric: dict(delta=sum(w * metrics[key][metric] for key, w in coefficients.items()),
                         ci95=bounds[:, i].tolist())
            for i, metric in enumerate(('mAP', 'image_bce'))}
    return result


def summarize(heads, draws=400, *, methods=METHODS, contrasts=None, with_teacher=True):
    """Each head provides predictions for the entire visible roster of the same split."""
    if draws < 1:
        raise ValueError('At least one paired bootstrap draw is required')
    if contrasts is None:
        contrasts = {new + '_minus_' + old: {new: 1., old: -1.} for new, old in PAIRS}
    fields = (*methods, 'teacher_prob') if with_teacher else methods
    images, targets, scores = _align(heads, fields)
    stacked = np.stack([scores[key] for key in methods]).astype(np.float64)
    stages = []
    for task in range(len(heads)):
        width = sum(TASK_SIZES[:task+1])
        ix = np.flatnonzero(targets[:, :width].any(axis=1))
        if not len(ix):
            raise ValueError(f'No annotated people with a seen label at prefix {task}')
        z, y = stacked[:, ix, :width], targets[ix, :width]
        originals, owners, counts = np.unique(images[ix], return_inverse=True, return_counts=True)
        bce = np.logaddexp(0., np.where(y[None], -z, z)).mean(axis=2)
        loss = np.stack([image_means(v, owners, counts) for v in bce])
        probs = torch.from_numpy(z).float().sigmoid().numpy()
        maps = batch_map(z, y)
        metrics = {}
        for i, key in enumerate(methods):
            ap = {name: 100.*float(average_precision(values, labels))
                  for name, values, labels in zip(CLASS_ORDER, probs[i].T, y.T)}
            np.testing.assert_allclose(maps[i], np.mean(list(ap.values())), rtol=0, atol=1e-8)
            metrics[key] = dict(mAP=float(maps[i]), image_bce=float(loss[i].mean()), class_AP=ap)
        stage = dict(task=task, width=width, images=len(originals), people=len(ix), metrics=metrics)
        if with_teacher:
            stage['teacher'] = _teacher_counts(scores['teacher_prob'][ix, :width], y)
        stages.append(stage)
    comparisons = _paired_bootstrap(z, y, owners, counts, loss, metrics, draws, methods, contrasts)
    aggregate = {
        name: dict(final_mAP=metrics[name]['mAP'], final_image_bce=metrics[name]['image_bce'],
                   mean_stage_mAP=float(np.mean([s['metrics'][name]['mAP'] for s in stages])))
        for name in methods}
    return dict(stages=stages, aggregate=aggregate, final_comparisons=comparisons,
                methods=list(methods), bootstrap_draws=draws, bootstrap_seed=BOOTSTRAP_SEED)
