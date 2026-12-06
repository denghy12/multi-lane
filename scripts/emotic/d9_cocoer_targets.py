"""Use the previous Task 0 CLIP teacher for label-free per-person workspace guidance."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic.d9_a_eight_eval import read
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_prob_channel_policy import _calibrate, _label_logits
from scripts.emotic.d9_residual_teacher import make_teacher
from scripts.emotic.d9_viewclip_capture import PROMPTS
from scripts.emotic.d9_viewclip_eight_run import clip_table


def _cosines(clip_root, split, sample_ids, reliable, task=0):
    directory = Path(clip_root)
    table_info = read(directory / f'{split}_clip.json')
    seal_path = directory / 'validation_seal.json'
    seal = read(seal_path)
    expected_parent = sha256_file(seal_path) if split == 'test' else None
    identity = table_info['identity']
    if (identity['split'] != split or identity['mode'] != 'formal'
            or identity['checkpoint_sha256'] != OPENAI_VIT_B16_SHA256
            or identity['prompts'] != list(PROMPTS)
            or identity['validation_seal_sha256'] != expected_parent
            or (split in ('train', 'val') and table_info['sha256'] != seal[split + '_clip_sha256'])):
        raise ValueError(f'Incompatible frozen CLIP {split} score table')
    offsets, table_face, table_cos = clip_table(SimpleNamespace(clip_dir=directory), split)
    if len(set(sample_ids)) != len(sample_ids) or len(reliable) != len(sample_ids):
        raise ValueError('Duplicate or misaligned person IDs for the CLIP teacher')
    positions = []
    for person in sample_ids:
        group_key(person, split)
        positions.append(offsets[person])
    faces = table_face[positions]
    np.testing.assert_array_equal(faces, reliable)
    cos = table_cos[positions][:, :, list(task_indices(task))].transpose(0, 2, 1).astype(np.float64)
    return cos, faces


def _features(cosines, faces, fill):
    features = np.concatenate((cosines, np.broadcast_to(faces[:, None, None], (*cosines.shape[:2], 1))), -1)
    features[~faces, :, 2] = fill
    return features


def fit_teacher(train_block, clip_root):
    """Use the previous original-wise OOF probabilities for TRAIN and refit once for future images."""
    oof, meta = make_teacher(train_block, clip_root)
    cos, faces = _cosines(clip_root, 'train', train_block['sample_ids'], train_block['reliable'])
    fill = cos[faces, :, 2].mean(0) if faces.any() else np.zeros(5)
    models = _calibrate(_features(cos, faces, fill), train_block['labels'])
    metadata = dict(meta, pseudo_threshold=0.3, positive_if='float32 probability strictly above threshold',
                    oof_positive_counts=pseudo_labels(oof).sum(0).astype(int).tolist())
    return dict(models=models, face_fill=fill.tolist()), oof, metadata


def apply_teacher(fitted, clip_root, split, sample_ids, reliable):
    """Predict from original-image/crop CLIP cosines, with no annotation arguments."""
    if split not in ('val', 'test'):
        raise ValueError('Use original-wise out-of-fold soft targets on TRAIN')
    cos, face = _cosines(clip_root, split, sample_ids, reliable)
    return expit(_label_logits(fitted['models'], _features(cos, face, fitted['face_fill'])))


def pseudo_labels(probabilities):
    """CocoER models_sw.py uses a strict >0.3 test independently for every sigmoid output."""
    p = np.asarray(probabilities, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 5 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Expected finite per-person Task 0 probabilities')
    return (p > np.float32(.3)).astype(np.float32)
