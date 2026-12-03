"""Evaluate predicted gains and costs of increasing Face weight by original image."""
import numpy as np
from scipy.stats import spearmanr

from scripts.emotic.d9_direction_permutation import batch_map


MODELS = ('visual', 'visual_text')
PAIRED = (('visual', 'fixed'), ('visual_text', 'fixed'), ('visual_text', 'visual'),
          ('visual', 'old_rule'), ('visual_text', 'old_rule'))
SEED = 1


def _mean_or_none(values):
    return float(values.mean()) if values.size else None


def _forecast(pred, gains, mask):
    positive, cost = pred[mask].T
    net = positive - cost
    truth = gains[mask]
    corr = None
    if truth.size > 1 and truth.max() > truth.min() and net.max() > net.min():
        corr = float(spearmanr(net, truth)[0])
    return dict(images=len(truth), spearman_net=corr,
                mae_gain=_mean_or_none(np.abs(positive - np.maximum(truth, 0))),
                mae_cost=_mean_or_none(np.abs(cost - np.maximum(-truth, 0))),
                mae_net=_mean_or_none(np.abs(net - truth)),
                zero_forecast_mae_net=_mean_or_none(np.abs(truth)),
                mean_predicted_net=_mean_or_none(net), mean_actual_net=_mean_or_none(truth))


def _paired_intervals(logits, targets, inverse, bces, names, full_maps, draws):
    indices = [names.index(name) for name in ('fixed', 'old_rule', *MODELS)]
    methods = tuple(names[index] for index in indices)
    values = logits[indices]
    losses = bces[indices]
    individuals = [np.flatnonzero(inverse == i) for i in range(bces.shape[1])]
    rng = np.random.default_rng(SEED)
    ap_draws, bce_draws = (np.empty((draws, len(indices))) for _ in range(2))
    for draw in range(draws):
        owners = rng.integers(len(individuals), size=len(individuals))
        rows = np.concatenate([individuals[i] for i in owners])
        ap_draws[draw] = batch_map(values[:, rows], targets[rows])
        bce_draws[draw] = losses[:, owners].mean(axis=1)

    contrasts = {}
    for lhs, rhs in PAIRED:
        i, j = methods.index(lhs), methods.index(rhs)
        contrasts[f'{lhs}_minus_{rhs}'] = dict(
            mAP=float(full_maps[indices[i]] - full_maps[indices[j]]),
            mAP_ci95=np.quantile(ap_draws[:, i] - ap_draws[:, j], [.025, .975]).tolist(),
            image_bce=float((losses[i] - losses[j]).mean()),
            image_bce_ci95=np.quantile(bce_draws[:, i] - bce_draws[:, j], [.025, .975]).tolist())
    return contrasts


def evaluate(rows, predictions, smoke=False):
    """Score complete splits. Thresholded actions are chosen using predictions alone."""
    ids, people, inverse = (np.asarray(rows[key]) for key in ('image_ids', 'sample_ids', 'inverse'))
    targets, reliable = (np.asarray(rows[key]) for key in ('targets', 'reliable'))
    fixed, face = (np.asarray(rows[key], dtype=np.float64) for key in ('fixed_logits', 'face_logits'))
    n = len(ids)
    if (ids.ndim != 1 or not n or len(np.unique(ids)) != n
            or people.ndim != 1 or not len(people) or len(np.unique(people)) != len(people)
            or inverse.shape != people.shape or inverse.dtype.kind not in 'iu'
            or inverse.min() < 0 or inverse.max() >= n or np.unique(inverse).size != n
            or targets.shape != (len(people), 5) or not np.isin(targets, (0, 1)).all()
            or reliable.shape != people.shape or reliable.dtype != np.bool_
            or fixed.shape != targets.shape or face.shape != targets.shape
            or not np.isfinite(fixed).all() or not np.isfinite(face).all()):
        raise ValueError('Expected unique original and person IDs with aligned features and labels')
    counts = np.bincount(inverse, minlength=n)
    available = np.bincount(inverse[reliable], minlength=n) > 0
    eligible, previous = (np.asarray(rows[key]) for key in ('eligible', 'choose_face'))
    if (eligible.shape != (n,) or eligible.dtype != np.bool_ or np.any(eligible & ~available)
            or previous.shape != (n,) or previous.dtype != np.bool_ or np.any(previous & ~eligible)
            or not np.array_equal(fixed[~reliable], face[~reliable])):
        raise ValueError('Inconsistent Face availability or previous disagreement policy')

    def image_loss(logits):
        terms = np.logaddexp(0., np.where(targets == 1, -logits, logits))
        return np.bincount(inverse, weights=terms.mean(axis=1), minlength=n) / counts

    fixed_loss, face_loss = image_loss(fixed), image_loss(face)
    gain = fixed_loss - face_loss
    for key, expected in [('bce_gain', gain), ('fixed_image_bce', fixed_loss), ('face_image_bce', face_loss)]:
        if key in rows:
            np.testing.assert_allclose(rows[key], expected, atol=1e-12, rtol=0)

    masks = dict(fixed=np.zeros(n, dtype=bool), old_rule=previous, always_face=available)
    arrays = dict(image_ids=ids, sample_ids=people, targets=targets, inverse=inverse, reliable=reliable,
                  eligible=eligible, available=available, bce_gain=gain, positive_gain=np.maximum(gain, 0.),
                  cost=np.maximum(-gain, 0.), fixed_image_bce=fixed_loss, face_image_bce=face_loss)
    forecast = {}
    if set(predictions) != set(MODELS):
        raise ValueError('Expected paired visual and visual_text forecasts')
    for model in MODELS:
        pred = np.asarray(predictions[model], dtype=np.float64)
        if pred.shape != (n, 2) or not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError('Expected nonnegative finite gain and cost per original')
        net = pred[:, 0] - pred[:, 1]
        masks[model] = eligible & (net > 0)
        masks[model + '_all_reliable'] = available & (net > 0)
        arrays[model + '_predicted_gain'] = pred[:, 0]
        arrays[model + '_predicted_cost'] = pred[:, 1]
        arrays[model + '_predicted_net'] = net
        forecast[model] = dict(eligible=_forecast(pred, gain, eligible),
                               reliable=_forecast(pred, gain, available))

    names = list(masks)
    scores = np.stack([np.where(mask[inverse, None], face, fixed) for mask in masks.values()])
    losses = np.stack([np.where(mask, face_loss, fixed_loss) for mask in masks.values()])
    maps = batch_map(scores, targets)
    policies = {}
    for i, (name, mask) in enumerate(masks.items()):
        chosen = gain[mask]
        wins = chosen[chosen > 0]
        costs = -chosen[chosen < 0]
        policies[name] = dict(mAP=float(maps[i]), image_bce=float(losses[i].mean()),
                              delta_mAP_vs_fixed=float(maps[i] - maps[0]),
                              delta_bce_vs_fixed=float((losses[i] - fixed_loss).mean()),
                              n_selected=len(chosen), wins=len(wins), losses=len(costs),
                              ties=int(np.sum(chosen == 0)), win_rate=float(len(wins) / len(chosen)) if len(chosen) else None,
                              selected_mean_gain=_mean_or_none(chosen), mean_gain_when_win=_mean_or_none(wins),
                              mean_cost_when_loss=_mean_or_none(costs), sum_gain=float(wins.sum()),
                              sum_cost=float(costs.sum()))
        arrays[name + '_choose_face'] = mask
        arrays[name + '_logits'] = scores[i]
        arrays[name + '_image_bce'] = losses[i]

    draws = 50 if smoke else 400
    contrasts = _paired_intervals(scores, targets, inverse, losses, names, maps, draws)
    return dict(images=n, scored_people=len(people), reliable_images=int(available.sum()),
                eligible_images=int(eligible.sum()), forecast=forecast, policies=policies,
                bootstrap_draws=draws, bootstrap_seed=SEED, bootstrap_unit='original image', contrasts=contrasts), arrays
