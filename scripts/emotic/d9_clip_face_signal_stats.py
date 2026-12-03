"""Does agreement with an independent text-image score predict the gain of adding Face?"""
import numpy as np
from scipy.special import expit, logit

from scripts.emotic.d9_direction_permutation import batch_map


DISAGREEMENT = .20
BOOTSTRAPS = 1000
PERMUTATIONS = 200


def _benefit_group(selection, gains):
    selected = gains[selection]
    n = len(selected)
    wins = int(np.count_nonzero(selected > 0))
    return dict(n=n, wins=wins, benefit_rate=wins / n if n else None,
                mean_bce_gain=float(selected.mean()) if n else None)


def _rate_contrast(closer, benefit):
    count = closer.sum()
    if not 0 < count < len(benefit):
        return None
    return float(benefit[closer].mean() - benefit[~closer].mean())


def _permutation_groups(people, reliable, folds):
    groups = {}
    for index, key in enumerate(zip(people, reliable, folds)):
        groups.setdefault(key, []).append(index)
    return [np.asarray(indices) for indices in groups.values() if len(indices) > 1]


def _inputs(rows, teacher):
    ids = np.asarray(rows['image_ids'])
    inverse = np.asarray(rows['inverse'])
    reliable = np.asarray(rows['reliable'])
    y = np.asarray(rows['targets'])
    probs = np.asarray(rows['probs'], dtype=np.float64)
    fixed, face = (np.asarray(rows[key], dtype=np.float64) for key in ('fixed_logits', 'face_logits'))
    if (ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids)
            or inverse.ndim != 1 or inverse.dtype.kind not in 'iu' or len(inverse) == 0
            or inverse.min() < 0 or inverse.max() >= len(ids) or len(np.unique(inverse)) != len(ids)
            or reliable.dtype != np.bool_ or reliable.shape != inverse.shape
            or y.shape != (len(inverse), 5) or not np.isin(y, (0, 1)).all()
            or probs.shape != (*y.shape, 3) or teacher.shape != (len(ids), 5)
            or any(not np.isfinite(x).all() or x.min() < 0 or x.max() > 1 for x in (probs, teacher))
            or any(x.shape != y.shape or not np.isfinite(x).all() for x in (fixed, face))):
        raise ValueError('Expected finite aligned Task 0 scores, labels, image IDs and Face flags')
    if 'branch_logits' in rows:
        views = np.asarray(rows['branch_logits'], dtype=np.float64)
        if views.shape != probs.shape or not np.isfinite(views).all():
            raise ValueError('Expected three aligned view logits')
    else:
        views = logit(probs.clip(1e-15, 1 - 1e-15))
    nonface = expit(.8 * views[..., 0] + .2 * views[..., 1])
    return ids, inverse, reliable, y, probs[..., 2], nonface, fixed, face


def analyze(rows, teacher_probs, seed=1, smoke=False):
    """Score a locked rule. The sign used by the policy depends only on predictions."""
    teacher = np.asarray(teacher_probs, dtype=np.float64)
    ids, inverse, reliable, y, face_prob, nonface_prob, fixed, face = _inputs(rows, teacher)
    n = len(ids)
    people = np.bincount(inverse, minlength=n)
    reliable_count = np.bincount(inverse[reliable], minlength=n)
    mask = reliable[:, None] & (np.abs(face_prob - nonface_prob) >= DISAGREEMENT)
    person, label = np.nonzero(mask)
    image = inverse[person]
    informative = np.bincount(image, minlength=n)
    eligible = informative > 0
    face_values, nonface_values = face_prob[person, label], nonface_prob[person, label]

    def score_alignment(teacher_scores):
        reference = teacher_scores[image, label]
        margin = np.abs(reference - nonface_values) - np.abs(reference - face_values)
        total = np.bincount(image, weights=margin, minlength=n)
        return np.divide(total, informative, out=np.zeros(n), where=eligible)

    def image_loss(logits):
        losses = np.logaddexp(0., np.where(y == 1, -logits, logits)).mean(axis=1)
        return np.bincount(inverse, weights=losses, minlength=n) / people

    closeness = score_alignment(teacher)
    choose = eligible & (closeness > 0)
    fixed_loss, face_loss = image_loss(fixed), image_loss(face)
    gain = fixed_loss - face_loss
    benefit = gain[eligible] > 0
    eligible_choice = choose[eligible]
    difference = _rate_contrast(eligible_choice, benefit)
    n_bootstrap, n_permutations = (50, 20) if smoke else (BOOTSTRAPS, PERMUTATIONS)
    bootstrap_rng, perm_rng = [np.random.default_rng(value) for value in np.random.SeedSequence(seed).spawn(2)]
    boot = []
    if difference is not None:
        for _ in range(n_bootstrap):
            indices = bootstrap_rng.integers(len(benefit), size=len(benefit))
            delta = _rate_contrast(eligible_choice[indices], benefit[indices])
            if delta is not None:
                boot.append(delta)
    folds = np.asarray(rows.get('fold_ids', np.zeros(n, dtype=int)))
    if folds.shape != (n,):
        raise ValueError('Expected one calibration fold per original image')
    groups = _permutation_groups(people, reliable_count, folds)
    movable = np.zeros(n, dtype=bool)
    for g in groups:
        movable[g] = True
    permuted, permuted_policy_gains = [], []
    original_order = np.arange(n)
    for _ in range(n_permutations):
        # Uniform within-stratum permutations allow a fixed point; singletons always stay put.
        donors = original_order.copy()
        for g in groups:
            donors[g] = perm_rng.permutation(g)
        shuffled_choice = eligible & (score_alignment(teacher[donors]) > 0)
        permuted_policy_gains.append(np.mean(np.where(shuffled_choice, gain, 0.)))
        value = _rate_contrast(shuffled_choice[eligible], benefit)
        if value is not None:
            permuted.append(value)
    null = np.asarray(permuted)
    actual_policy_gain = float(np.mean(np.where(choose, gain, 0.)))
    mean_shuffled_gain = float(np.mean(permuted_policy_gains))
    has_null = difference is not None and len(null) > 0
    policy = np.where(choose[inverse, None], face, fixed)
    logits = np.stack((fixed, face, policy))
    mAP = batch_map(logits, y)
    bces = fixed_loss.mean(), face_loss.mean(), np.where(choose, face_loss, fixed_loss).mean()
    policies = {name: dict(mAP=float(ap), image_bce=float(bce))
                for name, ap, bce in zip(('fixed', 'always_face', 'teacher_rule'), mAP, bces)}
    metrics = dict(images=n, scored_people=len(y), reliable_people=int(reliable.sum()),
                   eligible_images=int(eligible.sum()), disagreement_person_labels=int(mask.sum()),
                   threshold=DISAGREEMENT, exact_ties=int(np.sum(eligible & (closeness == 0))),
                   closer=_benefit_group(choose, gain), other=_benefit_group(eligible & ~choose, gain),
                   benefit_rate_difference=difference, benefit_rate_difference_ci95=(
                       np.quantile(boot, [.025, .975]).tolist() if boot else None),
                   bootstrap_draws=n_bootstrap, valid_bootstrap_draws=len(boot), policies=policies,
                   permutation=dict(draws=n_permutations, valid_draws=len(permuted),
                                    movable_images=int(movable.sum()), movable_eligible_images=int((movable & eligible).sum()),
                                    movable_eligible_fraction=float(movable[eligible].mean()) if eligible.any() else None,
                                    policy_gain_vs_fixed=actual_policy_gain,
                                    shuffled_policy_gain_vs_fixed=mean_shuffled_gain,
                                    policy_gain_minus_shuffled=actual_policy_gain - mean_shuffled_gain,
                                    policy_bce_minus_shuffled=mean_shuffled_gain - actual_policy_gain,
                                    strata='scored_person_count/reliable_scored_person_count/calibration_fold',
                                    null_mean=float(null.mean()) if len(null) else None,
                                    observed_minus_null=float(difference - null.mean()) if has_null else None,
                                    one_sided_p=float((1 + np.sum(null >= difference)) / (1 + len(null))) if has_null else None))
    arrays = dict(image_ids=ids, sample_ids=rows['sample_ids'], inverse=inverse, targets=y, reliable=reliable,
                  teacher_probs=teacher, nonface_prob=nonface_prob, face_prob=face_prob,
                  disagreement_mask=mask, informative_count=informative, eligible=eligible,
                  closeness=closeness, bce_gain=gain, fixed_image_bce=fixed_loss, face_image_bce=face_loss,
                  choose_face=choose, policy_logits=policy, fixed_logits=fixed, face_logits=face,
                  fold_ids=folds, permutation_policy_gains=np.asarray(permuted_policy_gains), permutation_contrasts=null, bootstrap_contrasts=np.asarray(boot))
    return metrics, arrays
