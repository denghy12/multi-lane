"""Fit each task's 17 feature directions, image-level policy and CLIP teacher using TRAIN only."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import expit

from multi_lane.track_a.runner import CLASS_ORDER, task_indices
from scripts.emotic import d9_cls_exposure_match as matching
from scripts.emotic import d9_pca_width_fit as width
from scripts.emotic.d9_cls_anchored_gate_eval import Stage
from scripts.emotic.d9_cocoer_targets import _cosines, _features
from scripts.emotic.d9_prob_channel_policy import _calibrate, _label_logits, fit_policy
from scripts.emotic.d9_prob_channel_source import _candidates, _native
from scripts.emotic.d9_cocoer_eight_update import teacher_class_gain


def as_stage(arrays, identity):
    raw, face, keys = arrays['cls'], arrays['reliability'], arrays['image_ids']
    images, owner, counts = np.unique(keys, return_inverse=True, return_counts=True)
    rows = np.flatnonzero(arrays['score_mask'])
    if not np.array_equal(np.unique(owner[rows]), np.arange(len(images))):
        raise ValueError('Scoring roster must cover every original')
    weights, biases = (torch.from_numpy(arrays[k]) for k in ('head_weight', 'head_bias'))
    raw, face = torch.from_numpy(raw), torch.from_numpy(face)
    ids = arrays['sample_ids']
    native = _native(raw, face, weights, biases)
    captured = np.asarray(arrays['raw_logits']).copy()
    captured[~face.numpy(), :, 2] = 0
    np.testing.assert_allclose(native.numpy(), captured, atol=1e-5, rtol=1e-5)
    stage = Stage(raw, face, torch.from_numpy(owner), torch.from_numpy(rows),
                  torch.from_numpy(arrays['targets'][rows]), face[rows], torch.from_numpy(owner[rows]),
                  native[rows], images, ids[rows], ids, counts, identity)
    return stage, (weights, biases)


def policy_block(model, stage, *, supervised):
    owner = stage.roster_inverse.numpy()
    names, z, native = _candidates(model, stage.cls, stage.roster_reliable, owner, stage.image_ids)
    data = dict(image_ids=stage.image_ids, roster_cls=stage.cls.numpy(), roster_ids=stage.roster_ids,
                roster_reliable=stage.roster_reliable.numpy(), roster_inverse=owner,
                roster_logits=z, roster_native_logits=native, action_names=names)
    if supervised:
        data.update(score_rows=stage.score_rows.numpy(), inverse=stage.inverse.numpy(), labels=stage.targets.numpy())
    else:
        data.update(score_rows=np.arange(len(owner)), inverse=owner)
    return data


def train_teacher(clip_root, task, stage):
    labels = stage.targets.numpy()
    face = stage.reliable.numpy()
    cosines, _ = _cosines(clip_root, 'train', stage.sample_ids, face, task)
    def fit(rows):
        seen_faces = rows & face
        fill = cosines[seen_faces, :, 2].mean(0) if seen_faces.any() else np.zeros(labels.shape[1])
        inputs = _features(cosines, face, fill)
        models = _calibrate(inputs[rows], labels[rows])
        return models, fill, inputs

    size = len(stage.image_ids)
    folds = np.empty(size, dtype=int)
    folds[np.random.default_rng(1).permutation(size)] = np.arange(size) % 3
    held_folds = folds[stage.inverse.numpy()]
    oof = np.empty_like(labels, dtype=np.float64)
    for fold in range(3):
        held = held_folds == fold
        models, _, inputs = fit(~held)
        oof[held] = expit(_label_logits(models, inputs[held]))
    models, fill, _ = fit(np.ones(len(labels), dtype=bool))
    return dict(models=models, face_fill=fill.tolist(), class_gain=teacher_class_gain(oof, labels).tolist(),
                oof_pseudo_positive=(oof.astype(np.float32) > np.float32(.3)).sum(0).tolist(),
                actual_positive=labels.sum(0).astype(int).tolist(),
                oof_fold_images=np.bincount(folds).tolist(), people=len(labels))


def train_task(task, arrays, identity, clip_root, smoke):
    stage, heads = as_stage(arrays, identity)
    label_names = tuple(CLASS_ORDER[c] for c in task_indices(task))
    seen = arrays['branch_seen'][stage.score_rows.numpy()]
    matched, _ = matching.match_roles(stage, seen, label_names)
    held = matched['unseen']
    support = ~np.isin(stage.image_ids, np.r_[held.image_ids, matched['seen'].image_ids])
    if not seen[support[stage.inverse.numpy()]].all() or seen[np.isin(stage.sample_ids, held.sample_ids)].any():
        raise ValueError('Invalid separation between direction and selector training images')
    prep, rows = width.old.AnchorGate('fixed', *heads).prepare(stage).subset(torch.from_numpy(support))
    fit_stage = SimpleNamespace(image_ids=stage.image_ids[support], inverse=prep.score_inverse,
                                targets=stage.targets[rows])
    center, basis, _ = width.shared_pca(prep)
    gate = width.initialize(128, *heads, center, basis)
    steps = 5 if smoke else 100
    width.train_gate(gate, prep, fit_stage, task, steps)
    gate.requires_grad_(False).eval()
    policy, report, _ = fit_policy(policy_block(gate, held, supervised=True))
    teacher = train_teacher(clip_root, task, held)
    return gate, dict(task=task, label_names=label_names, seed=1, steps=steps, support_images=int(support.sum()),
                      selector_images=len(held.image_ids), identity=identity, policy=policy,
                      policy_oof=report, teacher=teacher, inside_lr=.001, pseudo_threshold=.3)
