"""Estimate positive and negative parts of the original-image Face increment gain."""
import numpy as np


LABELS = ('Affection', 'Anger', 'Annoyance', 'Anticipation', 'Aversion')
RIDGE = .25


def _image_mean(values, owners, counts):
    """For missing reliable rows return zero; the reliability feature identifies them."""
    total = np.zeros((len(counts), values.shape[1]), dtype=np.float64)
    np.add.at(total, owners, values)
    return total / np.maximum(counts, 1)[:, None]


def make_features(rows, teacher_probs=None):
    """Construct one inference-only row per original, in its stored image order."""
    ids = np.asarray(rows['image_ids'])
    owners = np.asarray(rows['inverse'])
    reliable = np.asarray(rows['reliable'])
    n = len(ids)
    if (ids.ndim != 1 or n == 0 or len(np.unique(ids)) != n
            or owners.ndim != 1 or owners.dtype.kind not in 'iu' or len(owners) == 0
            or np.any(owners < 0) or np.any(owners >= n)
            or reliable.shape != owners.shape or reliable.dtype != np.bool_):
        raise ValueError('Expected one ownership index and Face availability flag per scored person')
    people = np.bincount(owners, minlength=n)
    if np.any(people == 0):
        raise ValueError('Every included original must have at least one scored person')
    face_owners = owners[reliable]
    faces = np.bincount(face_owners, minlength=n)
    face, nonface, fixed, adjusted = (np.asarray(rows[k], dtype=np.float64) for k in
                                      ('face_prob', 'nonface_prob', 'fixed_logits', 'face_logits'))
    if any(v.shape != (len(owners), len(LABELS)) or not np.isfinite(v).all()
           for v in (face, nonface, fixed, adjusted)):
        raise ValueError('Expected finite scores per person and emotion')
    if any(np.any((p < 0) | (p > 1)) for p in (face, nonface)):
        raise ValueError('Face and non-Face probabilities must lie in [0, 1]')

    delta = adjusted - fixed
    names = ['log1p_scored_people', 'reliable_face_fraction']
    columns = [np.log1p(people)[:, None], (faces / people)[:, None]]
    blocks = [('mean_logit_change', _image_mean(delta, owners, people)),
              ('mean_abs_logit_change', _image_mean(np.abs(delta), owners, people)),
              ('mean_abs_reliable_probability_gap', _image_mean(np.abs(face[reliable] - nonface[reliable]),
                                                                face_owners, faces))]
    if teacher_probs is not None:
        teacher = np.asarray(teacher_probs, dtype=np.float64)
        if teacher.shape != (n, len(LABELS)) or not np.isfinite(teacher).all() or np.any((teacher < 0) | (teacher > 1)):
            raise ValueError('Expected five calibrated text probabilities per original')
        text = teacher[owners]
        alignment = np.abs(text[reliable] - nonface[reliable]) - np.abs(text[reliable] - face[reliable])
        # BCE is affine in its target. Interpolating the two hard-label
        # improvements gives the improvement under this soft text target.
        gain_if_positive = np.logaddexp(0., -fixed) - np.logaddexp(0., -adjusted)
        gain_if_negative = np.logaddexp(0., fixed) - np.logaddexp(0., adjusted)
        estimated_gain = text * gain_if_positive + (1. - text) * gain_if_negative
        blocks.extend([('mean_reliable_teacher_alignment', _image_mean(alignment, face_owners, faces)),
                       ('mean_teacher_bce_gain', _image_mean(estimated_gain, owners, people))])
    for label, block in blocks:
        columns.append(block)
        names.extend(f'{label}_{emotion}' for emotion in LABELS)
    return np.concatenate(columns, axis=1), names


def fit_model(X, gains, train_mask):
    """Fit standardized ridge to gain>0 and loss>0 magnitudes, zeros included."""
    x = np.asarray(X, dtype=np.float64)
    gains = np.asarray(gains, dtype=np.float64)
    mask = np.asarray(train_mask)
    if (x.ndim != 2 or x.shape[1] < 1 or gains.shape != (len(x),) or mask.shape != gains.shape
            or mask.dtype != np.bool_ or not mask.any()):
        raise ValueError('Expected aligned image features, gains and a nonempty boolean training mask')
    train, g = x[mask], gains[mask]
    if not np.isfinite(train).all() or not np.isfinite(g).all():
        raise ValueError('Training requires finite features and gains')
    center = train.mean(axis=0)
    std = train.std(axis=0)
    scale = np.where(std > 1.e-8, std, 1.)
    z = (train - center) / scale
    y = np.column_stack((np.maximum(g, 0.), np.maximum(-g, 0.)))
    intercept = y.mean(axis=0)
    gram = z.T @ z + (len(train) * RIDGE) * np.eye(z.shape[1])
    coefficients = np.linalg.solve(gram, z.T @ (y - intercept))
    return dict(center=center.tolist(), scale=scale.tolist(), intercept=intercept.tolist(),
                coefficients=coefficients.tolist(), ridge=RIDGE, fitted_images=len(train))


def predict(model, X):
    """Return [expected improvement, expected loss] as nonnegative magnitudes."""
    x = np.asarray(X, dtype=np.float64)
    center, scale, intercept, coefficients = (np.asarray(model[name], dtype=np.float64)
                                               for name in ('center', 'scale', 'intercept', 'coefficients'))
    if (x.ndim != 2 or x.shape[1:] != center.shape or scale.shape != center.shape or np.any(scale <= 0)
            or intercept.shape != (2,) or coefficients.shape != (len(center), 2)
            or any(not np.isfinite(v).all() for v in (x, center, scale, coefficients, intercept))):
        raise ValueError('Invalid fitted magnitudes or prediction features')
    return np.maximum(((x - center) / scale) @ coefficients + intercept, 0.)
