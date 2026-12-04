"""Estimate per-person emotion probabilities and select one channel action per original."""
import numpy as np
from scipy.special import expit

from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_oracle_metrics import image_means
from scripts.emotic.d9_signed_flip_fit import calibrate, candidate_logits


TOL = 1e-12
RULES = ('keep_common', 'upper_quartile', 'upper_half', 'positive')


def probability_features(native_logits, reliable):
    native = np.asarray(native_logits, dtype=np.float64)
    reliable = np.asarray(reliable, dtype=bool)
    if native.ndim != 3 or native.shape[0] != len(reliable) or native.shape[1] < 1 or native.shape[2] != 3 or not np.isfinite(native).all():
        raise ValueError('Expected finite task-specific branch scores per view on the complete roster')
    fixed, person, face = candidate_logits(native, reliable).transpose(1, 0, 2)
    return np.stack((fixed, person - fixed, face - fixed, np.broadcast_to(reliable[:, None], fixed.shape)), -1)


def _label_logits(models, features):
    columns = []
    for i, model in enumerate(models):
        standardized = (features[:, i] - model['center']) / model['scale']
        columns.append(model['bias'] + standardized @ np.asarray(model['weight']))
    logits = np.column_stack(columns)
    if logits.shape != features.shape[:2] or not np.isfinite(logits).all():
        raise ValueError('Invalid per-person label model')
    return logits


def expected_risk(logits, probabilities, owners, originals):
    z = np.asarray(logits, dtype=np.float64)
    q = np.asarray(probabilities, dtype=np.float64)
    owners = np.asarray(owners)
    if (z.ndim != 3 or z.shape[1] != 17 or z.shape[2] < 1 or q.shape != (len(z), z.shape[2])
            or not np.isfinite(z).all() or not np.isfinite(q).all()
            or (q < 0).any() or (q > 1).any() or owners.shape != (len(z),)
            or not np.array_equal(np.unique(owners), np.arange(originals))):
        raise ValueError('Incomplete person roster, invalid probabilities or channel logits')
    positive = np.logaddexp(0., -z)
    negative = np.logaddexp(0., z)
    per_person = (q[:, None] * positive + (1. - q[:, None]) * negative).mean(2)
    return image_means(per_person, owners, np.bincount(owners, minlength=originals))


def _best(risk):
    # Prefer the earlier action in a numerical tie, with the fixed policy at index zero.
    return (risk <= risk.min(axis=1, keepdims=True) + TOL).argmax(axis=1)


def _switch(risk, common, threshold):
    rows = np.arange(len(risk))
    greedy = _best(risk)
    common = np.broadcast_to(common, greedy.shape)
    advantage = risk[rows, common] - risk[rows, greedy]
    switch = np.zeros(len(rows), bool) if threshold is None else advantage > threshold + TOL
    return greedy, np.where(switch, greedy, common), advantage


def apply_policy(fit, block):
    """All choices use complete observed roster features without scored-person identities or labels."""
    features = probability_features(block['roster_native_logits'], block['roster_reliable'])
    q_logits = _label_logits(fit['models'], features)
    q = expit(q_logits)
    risk = expected_risk(block['roster_logits'], q, block['roster_inverse'], len(block['image_ids']))
    greedy, switched, advantage = _switch(risk, fit['default_action'], fit['threshold'])
    return dict(q=q, q_logits=q_logits, risk=risk, greedy=greedy, switched=switched, estimated_gain=advantage)


def _scored(block):
    rows = np.asarray(block['score_rows'])
    owners = np.asarray(block['roster_inverse'])[rows]
    labels = np.asarray(block['labels'])
    z = np.asarray(block['roster_logits'])[rows]
    size = len(block['image_ids'])
    if not np.isin(labels, (0, 1)).all():
        raise ValueError('Expected binary labels on scored persons')
    return rows, owners, labels, z, expected_risk(z, labels, owners, size)


def checks(block):
    size = len(block['image_ids'])
    z = block['roster_logits']
    risk = expected_risk(z, expit(z[:, 0]), block['roster_inverse'], size)
    chosen = _best(risk)
    if np.any(chosen != 0):
        raise ValueError('Scoring against the fixed probabilities must select fixed')
    _, owners, y, z, truth_risk = _scored(block)
    z = np.asarray(z, dtype=np.float64)
    bce = np.logaddexp(0., np.where(y[:, None] == 1, -z, z)).mean(2)
    actual = image_means(bce, owners, np.bincount(owners, minlength=size))
    np.testing.assert_allclose(truth_risk, actual, atol=1e-12, rtol=0)
    oracle = _best(truth_risk)
    np.testing.assert_allclose(actual[np.arange(size), oracle], actual.min(1), rtol=0, atol=2*TOL)
    return dict(self_fixed_images=int((chosen == 0).sum()), oracle_bce=float(actual.min(1).mean()),
                scored_truth_risk_max_abs=float(np.abs(truth_risk - actual).max()))


def _threshold(rule, advantage):
    if rule == 'keep_common':
        return None
    if rule == 'positive':
        return 0.
    positive = advantage[advantage > TOL]
    if not len(positive):
        return None
    quantile = {'upper_quartile': .75, 'upper_half': .50}[rule]
    return float(np.quantile(positive, quantile))


def _calibrate(features, labels):
    return [calibrate(features[:, i], labels[:, i].astype(np.float64)) for i in range(labels.shape[1])]


def fit_policy(block):
    size = len(block['image_ids'])
    if size < 3:
        raise ValueError('Three original-image folds require at least three images')
    rows, scored_owner, y, scored_logits, true_risk = _scored(block)
    owner = block['roster_inverse']
    features = probability_features(block['roster_native_logits'], block['roster_reliable'])
    folds = np.empty(size, int)
    folds[np.random.default_rng(1).permutation(size)] = np.arange(size) % 3
    oof_logits = np.empty(features.shape[:2], np.float64)
    common = np.zeros(size, int)
    fold_sizes = []
    for k in range(3):
        held = folds == k
        train_rows = ~held[scored_owner]
        calibrators = _calibrate(features[rows[train_rows]], y[train_rows])
        oof_logits[held[owner]] = _label_logits(calibrators, features[held[owner]])
        common[held] = _best(true_risk[~held].mean(0, keepdims=True))[0]
        fold_sizes.append(dict(train=int((~held).sum()), held=int(held.sum()),
                               train_positive=y[train_rows].sum(0).astype(int).tolist()))
    risk = expected_risk(block['roster_logits'], expit(oof_logits), owner, size)
    image = np.arange(size)
    greedy, _, advantage = _switch(risk, common, 0.)
    metrics, actions = {}, {}
    for rule in RULES:
        cutoff = _threshold(rule, advantage)
        _, a, _ = _switch(risk, common, cutoff)
        actions[rule] = a
        metrics[rule] = dict(threshold=cutoff, switched=int((a != common).sum()),
                             image_bce=float(true_risk[image, a].mean()),
                             predicted_gain_over_common=float((risk[image, common] - risk[image, a]).mean()),
                             actual_gain_over_common=float((true_risk[image, common] - true_risk[image, a]).mean()))
    best_bce = min(m['image_bce'] for m in metrics.values())
    selected = next(rule for rule in RULES if metrics[rule]['image_bce'] <= best_bce + TOL)
    default_action = int(_best(true_risk.mean(0, keepdims=True))[0])
    all_advantage = risk[:, default_action] - risk[image, greedy]
    fit = dict(models=_calibrate(features[rows], y), default_action=default_action,
               threshold=_threshold(selected, all_advantage), rule=selected, threshold_grid=list(RULES))
    choices = dict(fixed=np.zeros(size, int), common=common, greedy=greedy, switched=actions[selected])
    person = np.arange(len(rows))
    evaluated = {}
    for name, a in choices.items():
        z = scored_logits[person, a[scored_owner]]
        evaluated[name] = dict(image_bce=float(true_risk[image, a].mean()), mAP=float(batch_map(z[None], y)[0]),
                               differed_from_common=int((a != common).sum()),
                               actual_gain_over_common=float((true_risk[image, common] - true_risk[image, a]).mean()),
                               estimated_gain_over_common=float((risk[image, common] - risk[image, a]).mean()))
    q_bce = np.logaddexp(0., np.where(y == 1, -oof_logits[rows], oof_logits[rows])).mean(1)
    q_mean = np.bincount(scored_owner, weights=q_bce, minlength=size) / np.bincount(scored_owner, minlength=size)
    evaluated['q'] = dict(mAP=float(batch_map(oof_logits[rows][None], y)[0]), image_bce=float(q_mean.mean()))
    report = dict(images=size, people=len(rows), roster_people=len(owner), seed=1,
                  fold_sizes=fold_sizes, q_regularization=.05/4, selected_rule=selected, rules=metrics,
                  oof=evaluated)
    arrays = dict(fold=folds, q_logits=oof_logits, risk=risk, common=common, greedy=greedy,
                  switched=actions[selected], true_risk=true_risk, image_ids=block['image_ids'])
    return fit, report, arrays
