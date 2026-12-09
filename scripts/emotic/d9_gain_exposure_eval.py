"""Evaluate two matched TRAIN-exposure selectors on the same Task 0 originals."""
import numpy as np

from scripts.emotic.d9_action_gain_data import losses_by_image
from scripts.emotic.d9_action_gain_eval import diagnostics, donor_indices as make_donors, select
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_oracle_metrics import metric_row


ROLES = ('seen', 'unseen')
ERROR_KEYS = ('mae', 'mse', 'available_mae', 'available_mse')
# Columns: fixed, seen, unseen, seen-swap mean, unseen-swap mean.
CONTRASTS = {
    'seen_minus_fixed': (-1, 1, 0, 0, 0),
    'unseen_minus_fixed': (-1, 0, 1, 0, 0),
    'unseen_minus_seen': (0, -1, 1, 0, 0),
    'seen_minus_swap': (0, 1, 0, -1, 0),
    'unseen_minus_swap': (0, 0, 1, 0, -1),
    'personalization_difference': (0, -1, 1, 1, -1)
}


def order_rows(source_ids, wanted):
    """Realign by original-image ID; never silently rely on the two input row orders."""
    source_ids = np.asarray(source_ids)
    wanted = np.asarray(wanted)
    rows = {name: i for i, name in enumerate(source_ids)}
    if len(rows) != len(source_ids) or len(set(wanted)) != len(wanted) or set(rows) != set(wanted):
        raise ValueError('Scores must have a one-to-one match with all original-image IDs')
    return np.array([rows[name] for name in wanted])


def per_image_errors(scores, gains, available):
    """Raw predictions for all 16 adjustments; secondary averages use feasible adjustments only."""
    err = scores[:, 1:] - gains[:, 1:]
    keep = available[:, 1:]
    count = keep.sum(1)
    return dict(mae=np.abs(err).mean(1), mse=np.square(err).mean(1),
                available_mae=(np.abs(err) * keep).sum(1) / count,
                available_mse=(np.square(err) * keep).sum(1) / count)


def estimate_ci(estimate, draws):
    return dict(estimate=float(estimate), ci95=np.quantile(draws, [.025, .975]).tolist())


def paired_intervals(own_logits, swap_logits, own_bce, swap_bce, errors, owners, labels, draws):
    """Resample whole originals jointly. Preserve each trained model and its archived donor draws."""
    methods = ('fixed', 'seen', 'unseen')
    combined_logits = np.concatenate((
        np.stack([own_logits[k] for k in methods]), swap_logits['seen'], swap_logits['unseen']))
    combined_bce = np.stack([own_bce[k] for k in methods] +
                            [swap_bce[k].mean(0) for k in ROLES])
    delta_error = np.stack([errors['unseen'][k] - errors['seen'][k] for k in ERROR_KEYS])
    contrast = np.array(list(CONTRASTS.values()), dtype=np.float64)
    groups = np.split(np.argsort(owners, kind='stable'), np.cumsum(np.bincount(owners))[:-1])
    rng = np.random.default_rng(1)
    summaries, error_draws = [], []
    n_swap = len(swap_logits['seen'])
    # First iteration = exact original estimate; its mAP uses the official untouched person order.
    for i in range(draws + 1):
        images = rng.integers(len(groups), size=len(groups)) if i else np.arange(len(groups))
        people = np.concatenate([groups[k] for k in images]) if i else np.arange(len(labels))
        maps = batch_map(combined_logits[:, people], labels[people])
        values = np.r_[maps[:3], maps[3:3 + n_swap].mean(), maps[3 + n_swap:].mean()]
        summaries.append(np.column_stack((contrast @ values, contrast @ combined_bce[:, images].mean(1))))
        error_draws.append(delta_error[:, images].mean(1))
    summaries = np.asarray(summaries)
    error_draws = np.asarray(error_draws)
    intervals = {k: {metric: estimate_ci(summaries[0, j, t], summaries[1:, j, t])
                     for t, metric in enumerate(('mAP', 'image_bce'))} for j, k in enumerate(CONTRASTS)}
    error_intervals = {k: estimate_ci(error_draws[0, j], error_draws[1:, j])
                       for j, k in enumerate(ERROR_KEYS)}
    return intervals, error_intervals


def evaluate(archive, policy_image_ids, predictions, global_actions, *, draws=400, donor_indices=None):
    """Each role supplies locked scores in the order of policy_image_ids and a TRAIN-only global action."""
    if set(predictions) != set(ROLES) or set(global_actions) != set(ROLES) or draws < 1:
        raise ValueError('Expected both exposure arms, their global actions and positive bootstrap draws')
    image_ids = np.asarray(archive['image_ids'])
    scored = np.asarray(archive['scored_n'])
    names = np.asarray(archive['action_names'])
    labels, owners, logits = (np.asarray(archive[k]) for k in ('labels', 'inverse', 'logits'))
    n, people = len(image_ids), np.arange(len(labels))
    rows = np.arange(n)
    if (names.shape != (17,) or len(set(names)) != 17 or names[0] != 'fixed'
            or logits.shape != (len(labels), 17, 5) or labels.shape != (len(people), 5)
            or owners.shape != (len(people),) or not np.isfinite(logits).all()
            or not np.isin(labels, [0, 1]).all() or any(not 0 <= a < 17 for a in global_actions.values())):
        raise ValueError('Invalid frozen Task 0 menu, predictions, or labels')
    np.testing.assert_array_equal(np.bincount(owners, minlength=n), scored)
    counts = np.asarray(archive['roster_n'])
    flags = np.asarray(archive['roster_reliable'])
    if (counts.shape != (n,) or np.any(counts < scored) or (scored <= 0).any()
            or flags.shape != (counts.sum(),) or flags.dtype != np.bool_):
        raise ValueError('Incomplete original-image roster')
    patterns = [tuple(p) for p in np.split(flags, counts.cumsum()[:-1])]
    donors = make_donors(patterns)
    if donor_indices is not None:
        np.testing.assert_array_equal(donors, donor_indices)
    have_face = np.array([any(p) for p in patterns])
    face_actions = np.char.startswith(names, 'face_')
    if face_actions.sum() != 8:
        raise ValueError('Expected exactly eight Face adjustments')
    available = have_face[:, None] | ~face_actions[None, :]
    idx = order_rows(policy_image_ids, image_ids)
    pred = {k: np.asarray(predictions[k])[idx] for k in ROLES}
    choices = {k: select(pred[k], have_face, face_actions) for k in ROLES}
    loss = losses_by_image(logits, labels, owners, scored)
    if 'image_loss' in archive:
        np.testing.assert_allclose(loss, archive['image_loss'], rtol=0, atol=1e-12)
    gains = loss[:, :1] - loss
    choices['fixed'] = np.zeros(n, dtype=int)
    choices['image_oracle'] = loss.argmin(1)
    for k in ROLES:
        choices[k + '_global'] = np.full(n, int(global_actions[k]))
    own_logits = {k: logits[people, a[owners]] for k, a in choices.items()}
    own_bce = {k: loss[rows, a] for k, a in choices.items()}
    methods = {k: metric_row(own_logits[k], labels, v.mean()) for k, v in own_bce.items()}

    swap_logits, swap_bce, swaps = {}, {}, {}
    for k in (*ROLES, 'image_oracle'):
        borrowed = choices[k][donors]
        swap_logits[k] = logits[people[None, :], borrowed[:, owners]]
        swap_bce[k] = loss[rows[None, :], borrowed]
        maps = batch_map(swap_logits[k], labels)
        swaps[k] = dict(mAP_mean=float(maps.mean()), image_bce_mean=float(swap_bce[k].mean()),
                        mAP_each=maps.tolist(), image_bce_each=swap_bce[k].mean(1).tolist())

    diagnostic = {}
    errors = {k: per_image_errors(pred[k], gains, available) for k in ROLES}
    prediction_error = {k: {metric: float(value.mean()) for metric, value in per.items()}
                        for k, per in errors.items()}
    prediction_error['always_zero'] = {
        k: float(v.mean()) for k, v in per_image_errors(np.zeros_like(gains), gains, available).items()}
    for k in ROLES:
        action = choices[k]
        selected_expected = pred[k][rows, action]
        selected_gain = gains[rows, action]
        diagnostic[k] = diagnostics(gains, pred[k], action, True, scored)
        diagnostic[k].update(mean_predicted_gain=float(selected_expected.mean()),
                             inactive=int((action == 0).sum()),
                             mean_overprediction=float((selected_expected - selected_gain).mean()),
                             mean_selected_regret=float((gains.max(1) - selected_gain).mean()))
    contrasts, error_ci = paired_intervals(own_logits, swap_logits, own_bce, swap_bce, errors,
                                           owners, labels, draws)
    prediction_error['unseen_minus_seen'] = error_ci
    summary = dict(images=n, people=len(people), methods=methods, swap=swaps, contrasts=contrasts,
                   diagnostics=diagnostic, prediction_error=prediction_error, draws=draws,
                   global_actions={k: int(global_actions[k]) for k in ROLES}, action_names=names.tolist(),
                   swap_movable=int(np.count_nonzero(donors[0] != rows)))
    result = {k: np.asarray(archive[k]) for k in ('image_ids', 'sample_ids', 'labels', 'inverse', 'scored_n',
                                                  'roster_n', 'roster_reliable', 'action_names', 'logits')}
    result.update(donor_indices=donors, image_loss=loss, gains=gains)
    for k, a in choices.items():
        result[k + '_action'] = a
        result[k + '_logits'] = own_logits[k]
        result[k + '_image_bce'] = own_bce[k]
    for k in ROLES:
        result[k + '_scores'] = pred[k]
        for metric, value in errors[k].items():
            result[k + '_' + metric] = value
    return summary, result
