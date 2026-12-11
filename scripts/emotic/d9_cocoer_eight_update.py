"""CocoER's single-person affine feature step before a frozen CLS fusion head."""
import numpy as np


def hard_prompt(probabilities):
    """Use CocoER's strict float32 threshold independently on each sigmoid score."""
    return np.asarray(probabilities, dtype=np.float32) > np.float32(.3)


def teacher_class_gain(train_oof_prob, train_labels):
    """Estimate each hard prompt's TPR minus FPR on out-of-fold TRAIN people."""
    prob = np.asarray(train_oof_prob)
    labels = np.asarray(train_labels)
    if (prob.ndim != 2 or prob.shape != labels.shape or not len(prob)
            or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1))
            or not np.isin(labels, [0, 1]).all()):
        raise ValueError('Expected finite out-of-fold probabilities and matching binary labels')
    prompt = hard_prompt(prob)
    positive = labels.astype(bool)
    pos_count = positive.sum(axis=0)
    neg_count = len(labels) - pos_count
    tpr = (prompt & positive).sum(axis=0) / np.maximum(pos_count, 1)
    fpr = (prompt & ~positive).sum(axis=0) / np.maximum(neg_count, 1)
    return np.where((pos_count > 0) & (neg_count > 0), np.clip(tpr - fpr, 0., 1.), 0.)


def shuffled_teacher_indices(image_ids, face_reliable, seed=1):
    """Permute whole people's prompt vectors within face status, across originals."""
    ids = np.asarray(image_ids)
    face = np.asarray(face_reliable)
    if ids.ndim != 1 or not len(ids) or face.shape != ids.shape or face.dtype != np.bool_:
        raise ValueError('Expected one original ID and boolean face flag per person')
    rng = np.random.default_rng(seed)
    donors = np.empty(len(ids), dtype=np.int64)
    for flag in np.unique(face):
        rows = np.flatnonzero(face == flag)
        originals, group, counts = np.unique(ids[rows], return_inverse=True, return_counts=True)
        largest = int(counts.max())
        if 2 * largest > len(rows):
            raise ValueError(f'No cross-original permutation exists in face stratum {flag}')
        # Keep each original in a contiguous block of random order. Rotating by
        # at least the largest block in either direction avoids all source images.
        rank = rng.permutation(len(originals))
        order = rows[np.lexsort((rng.random(len(rows)), rank[group]))]
        offset = rng.integers(largest, len(rows) - largest + 1)
        donors[order] = np.roll(order, offset)
    return donors


def _feature_batch(h, w, b, q, face, inside_lr, gain, *, direct=False):
    # Match the float32 dynamic weights of CocoER DiscreteLoss before promotion.
    pos_weight = np.float32(1.) / np.log(np.float32(2.2))
    neg_weight = np.float32(0.0001)
    target = hard_prompt(q)[:, None, :]
    logits = h @ w.T + b
    probability = np.exp(-np.logaddexp(0., -logits))
    error = (probability - target) * np.where(target, pos_weight, neg_weight) * gain
    # One gradient step on an initially identity linear layer, including bias,
    # changes its output on this person by -lr (||h||² + 1) times dL/dh.
    step = inside_lr
    if not direct:
        norm_sq = np.einsum('nvd,nvd->nv', h, h)
        step = (inside_lr * (norm_sq + 1.))[:, :, None]
    correction = step * (error @ w)
    correction[~face, 2] = 0.
    return h - correction


def _feature_inputs(aligned, head_weight, head_bias, teacher_prob, face_reliable, inside_lr, class_gain):
    x = np.asarray(aligned)
    w = np.asarray(head_weight, dtype=np.float64)
    b = np.asarray(head_bias, dtype=np.float64)
    q = np.asarray(teacher_prob)
    face = np.asarray(face_reliable)
    if (x.ndim != 3 or x.shape[1] != 3 or not len(x)
            or w.ndim != 2 or not len(w) or w.shape[1] != x.shape[-1] or b.shape != (len(w),)
            or q.shape != (len(x), len(w)) or face.shape != (len(x),) or face.dtype != np.bool_
            or not np.isfinite(inside_lr) or inside_lr < 0):
        raise ValueError('Incompatible CLS, task head, teacher, face flag or step size')
    if (not np.isfinite(q).all() or np.any((q < 0) | (q > 1))
            or not np.isfinite(w).all() or not np.isfinite(b).all()):
        raise ValueError('Expected finite task head and teacher probabilities in [0,1]')
    gain = np.ones(len(w)) if class_gain is None else np.asarray(class_gain, dtype=np.float64)
    if gain.shape != b.shape or not np.isfinite(gain).all() or np.any((gain < 0) | (gain > 1)):
        raise ValueError('Expected one correction gain in [0,1] per task class')

    if not np.isfinite(x).all():
        raise ValueError('Expected finite aligned CLS')
    return x, w, b, q, face, gain


def corrected_features(aligned, head_weight, head_bias, teacher_prob, face_reliable,
                       inside_lr=.001, class_gain=None, *, direct=False):
    """Apply one per-person DiscreteLoss step to the feature or its affine layer."""
    x, w, b, q, face, gain = _feature_inputs(
        aligned, head_weight, head_bias, teacher_prob, face_reliable, inside_lr, class_gain)
    result = np.empty(x.shape, dtype=np.float64)
    for start in range(0, len(x), 256):
        rows = slice(start, start + 256)
        result[rows] = _feature_batch(np.asarray(x[rows], dtype=np.float64), w, b,
                                      q[rows], face[rows], inside_lr, gain, direct=direct)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite corrected features')
    return result


def affine_logits(aligned, weights, head_weight, head_bias, teacher_prob, face_reliable,
                  inside_lr=0.001, class_gain=None):
    """Return original and corrected [person, class] logits on the same frozen gates.

    aligned and weights are [person, Full/Person/Face, feature]. Weights must
    already include the per-person face mask and sum to one over views. This
    computes the published hidden output of the affine control; the temporary
    QP-updated branch logits are not inputs to the old Full fusion head.
    """
    x, w, b, q, face, gain = _feature_inputs(
        aligned, head_weight, head_bias, teacher_prob, face_reliable, inside_lr, class_gain)
    gates = np.asarray(weights)
    if gates.shape != x.shape:
        raise ValueError('Expected one weight per person, view and channel')
    off = np.empty(q.shape, dtype=np.float64)
    on = np.empty_like(off)
    for start in range(0, len(x), 256):
        rows = slice(start, start + 256)
        h = np.asarray(x[rows], dtype=np.float64)
        a = np.asarray(gates[rows], dtype=np.float64)
        if (not np.isfinite(a).all() or (a < 0).any()
                or not np.allclose(a.sum(axis=1), 1., atol=1e-6, rtol=0) or a[~face[rows], 2].any()):
            raise ValueError('Expected normalized, face-masked gates')
        off[rows] = (a * h).sum(axis=1) @ w.T + b
        corrected = _feature_batch(h, w, b, q[rows], face[rows], inside_lr, gain)
        on[rows] = (a * corrected).sum(axis=1) @ w.T + b
    if not np.isfinite(off).all() or not np.isfinite(on).all():
        raise ValueError('Nonfinite affine readout')
    return off, on
