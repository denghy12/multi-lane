"""Cross-fitted soft emotion targets from frozen CLIP views of each TRAIN person."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic.d9_a_eight_eval import read
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_oracle_metrics import metric_row
from scripts.emotic.d9_prob_channel_policy import _calibrate, _label_logits
from scripts.emotic.d9_viewclip_capture import PROMPTS
from scripts.emotic.d9_viewclip_eight_run import clip_table


def _metrics(logits, labels, inverse):
    person_bce = np.logaddexp(0., np.where(labels == 1, -logits, logits)).mean(axis=1)
    by_original = np.bincount(inverse, weights=person_bce) / np.bincount(inverse)
    return metric_row(logits, labels, by_original.mean())


def make_teacher(block, clip_root):
    """Return one out-of-fold probability per scored TRAIN person and Task 0 class."""
    clip_root = Path(clip_root)
    meta_path = clip_root / 'train_clip.json'
    metadata = read(meta_path)
    source = metadata['identity']
    expected = dict(split='train', mode='formal', checkpoint_sha256=OPENAI_VIT_B16_SHA256,
                    prompts=list(PROMPTS), validation_seal_sha256=None)
    seal = read(clip_root / 'validation_seal.json')
    if (seal['train_clip_sha256'] != metadata['sha256']
            or any(source[k] != v for k, v in expected.items())):
        raise ValueError('Expected immutable original CLIP TRAIN cosine scores')

    offsets, reliable, scores = clip_table(SimpleNamespace(clip_dir=clip_root), 'train')
    image_ids = np.asarray(block['image_ids'])
    ids, owners = np.asarray(block['sample_ids']), np.asarray(block['inverse'])
    labels = np.asarray(block['labels'], dtype=np.float64)
    n_images = len(image_ids)
    if (n_images < 3 or len(np.unique(image_ids)) != n_images or len(np.unique(ids)) != len(ids)
            or labels.shape != (len(ids), 5) or not np.isin(labels, [0, 1]).all()
            or not np.array_equal(np.unique(owners), np.arange(n_images))):
        raise ValueError('Invalid Task 0 TRAIN labels or original-image groups')
    np.testing.assert_array_equal([group_key(p, 'train') for p in ids], image_ids[owners])
    positions = np.asarray([offsets[k] for k in ids], dtype=np.int64)
    np.testing.assert_array_equal(reliable[positions], block['reliable'])
    face = reliable[positions]
    cosines = scores[positions][:, :, list(task_indices(0))].transpose(0, 2, 1).astype(np.float64)
    if np.any(np.abs(cosines) > 1.00001):
        raise ValueError('Invalid cosine similarity')
    flags = np.broadcast_to(face[:, None, None], (len(ids), 5, 1))
    features = np.concatenate([cosines, flags], axis=-1)

    folds = np.empty(n_images, dtype=np.int64)
    folds[np.random.default_rng(1).permutation(n_images)] = np.arange(n_images) % 3
    folds_people = folds[owners]
    logits = np.empty_like(labels)
    prior_logits = np.empty_like(labels)
    fold_summary = []
    for fold in range(3):
        held = folds_people == fold
        training = ~held
        observed_faces = training & face
        # Use a TRAIN-fold mean when the Face score is unavailable. The
        # separate availability indicator lets the calibrator use missingness.
        complete = features.copy()
        face_fill = cosines[observed_faces, :, 2].mean(axis=0) if observed_faces.any() else np.zeros(5)
        complete[~face, :, 2] = face_fill
        models = _calibrate(complete[training], labels[training])
        logits[held] = _label_logits(models, complete[held])
        positives = labels[training].sum(axis=0)
        prior_logits[held] = np.log((positives + .5) / (training.sum() - positives + .5))
        fold_summary.append(dict(fold=fold, fit_images=int((folds != fold).sum()),
                                 held_images=int((folds == fold).sum()), fit_people=int(training.sum()),
                                 held_people=int(held.sum()), fit_positives=positives.astype(int).tolist()))
    q = expit(logits)
    if not np.isfinite(q).all() or not np.isfinite(prior_logits).all():
        raise ValueError('Invalid held-original teacher probabilities')
    report = dict(task=0, images=n_images, scored_people=len(ids), available_faces=int(face.sum()), seed=1,
                  features=['full_cosine', 'person_cosine', 'face_cosine', 'reliable_face'],
                  folds=fold_summary, ridge_per_slope=.05/4, unavailable_face='fit-fold reliable-face mean',
                  source_file='train_clip.npz', source_sha256=metadata['sha256'],
                  source_metadata_sha256=sha256_file(meta_path), pretrained_sha256=source['checkpoint_sha256'],
                  template=source['prompts'][:5], actual_prevalence=labels.mean(axis=0).tolist(),
                  mean_predicted=q.mean(axis=0).tolist(), oof=_metrics(logits, labels, owners),
                  oof_prevalence=_metrics(prior_logits, labels, owners))
    return q, report
