"""Replay the mentor's B gate before or after the same person-specific feature step."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_cls_gate_eight_eval as legacy
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import face_patterns, pooled_train_gates
from scripts.emotic.d9_cocoer_eight_update import affine_logits, corrected_features
from scripts.emotic.d9_oof_cocoer_predict import LEGACY, reference_predictions
from scripts.emotic.d9_oof_shrink_model import build

B_ROOT = Path('../multi-lane-main-d9-oof-shrink-gate/output/d9_oof_shrink/seed1/formal')


def native_displacement(delta, weights, full_pseudoinverse):
    """Solve A_v dx=dz with A_v=I+P(W_v-W_full), independently for each view."""
    result = delta.copy()
    conditions = [1.]
    for view in (1, 2):
        diff = weights[view] - weights[0]
        core = np.eye(len(diff)) + diff @ full_pseudoinverse
        conditions.append(float(np.linalg.cond(core)))
        response = np.linalg.solve(core, diff @ delta[:, view].T)
        result[:, view] -= (full_pseudoinverse @ response).T
    if not np.isfinite(result).all() or not np.isfinite(conditions).all():
        raise ValueError('Could not express the aligned feature update in native CLS coordinates')
    return result, conditions


def load_gate(task, heads, signed):
    root = B_ROOT/'fit'
    path = root/f'task{task}.pt'
    meta = path.with_suffix('.json')
    for item in (path, meta):
        require_digest(item, signed[str(item.relative_to(B_ROOT))])
    record = read(meta)
    if record['task'] != task or record['phase'] != 'formal' or record['identity']['arms']['B'] != ['oof', 1.]:
        raise ValueError(f'Incompatible B gate at task {task}')
    require_digest(path, record['weights_sha256'])
    fit = torch.load(path, map_location='cpu', weights_only=True)
    gate = build(*heads, alpha=1.).eval()
    gate.load_state_dict(fit['models']['B'])
    for native, frozen in zip(heads, (gate.head_weights, gate.head_biases)):
        torch.testing.assert_close(native.double(), frozen, rtol=0, atol=0)
    return gate, fit['means']['B'], record['weights_sha256']


def predict_task(stage, gate, mean, q):
    before = gate.prepare(stage)
    original_b, raw_weights = gate.forward_prepared(before)
    image_mean, usage = pooled_train_gates(face_patterns(stage), mean)
    w, b = gate.head_weights[0].numpy(), gate.head_biases[0].numpy()
    face = np.asarray(before.score_reliable)
    corrected = corrected_features(before.aligned, w, b, q, face)
    dz = corrected - before.aligned.numpy()
    dx, conditions = native_displacement(dz, gate.head_weights.numpy(), gate.full_pseudoinverse.numpy())
    # prepare() pools every observed person and only valid faces, exactly as at training.
    native = torch.as_tensor(stage.cls, dtype=torch.float64) + torch.from_numpy(dx)
    updated = gate.prepare(SimpleNamespace(**{**vars(stage), 'cls': native}))
    error = float(np.max(np.abs(updated.aligned.numpy() - corrected)))
    if error > 1e-9:
        raise ValueError(f'Native CLS failed to reproduce the corrected aligned features: {error}')
    np.testing.assert_array_equal(dx[~face, 2], 0.)
    # Use a single tensor for both corrected classification paths: only routing can differ.
    after = replace(updated, aligned=torch.from_numpy(corrected))
    corrected_weights = gate.forward_prepared(after)[1]
    raw_on = gate._readout(after, raw_weights)
    first_on = gate._readout(after, corrected_weights)
    mean_on = gate._readout(after, image_mean)
    mean_off = gate._readout(before, image_mean)
    effective = gate.effective(raw_weights[before.score_inverse], before.score_reliable)
    old_off, old_on = affine_logits(before.aligned, effective, w, b, q, face)
    np.testing.assert_allclose(old_on, raw_on.numpy(), rtol=0, atol=1e-9)
    np.testing.assert_allclose(old_off, original_b.numpy(), rtol=0, atol=1e-9)
    change = (raw_weights - corrected_weights).abs()
    changed_by_image = change.mean(dim=(1, 2))
    result = dict(b_off=original_b.numpy(), raw_then_correct=raw_on.numpy(),
                  correct_then_route=first_on.numpy(), mean_off=mean_off.numpy(), mean_on=mean_on.numpy())
    checks = dict(solve_core_condition=conditions, roundtrip_max_abs=error, mean_usage=usage,
                  gate_mean_abs=float(change.mean()), gate_max_abs=float(change.max()),
                  gate_image_mean_abs_p90=float(torch.quantile(changed_by_image, .9)),
                  mean_readout_abs_difference=float((first_on-raw_on).abs().mean()),
                  aligned_shift_mean_l2=np.linalg.norm(dz, axis=-1).mean(0).tolist(),
                  native_shift_mean_l2=np.linalg.norm(dx, axis=-1).mean(0).tolist())
    return result, checks


@torch.inference_mode()
def predict_split(split, max_images=None):
    if split not in ('val', 'test') or (max_images is not None and max_images < 1):
        raise ValueError('Expected a Validation or Test split and an optional positive image limit')
    nested = B_ROOT/'eight'
    sealpath = nested/'validation_seal.json'
    seal = read(sealpath)
    signed = seal['inputs']
    source_seal = LEGACY/'validation_seal.json'
    require_digest(source_seal, seal['source_sha256'])
    if split == 'val':
        source_signed = read(source_seal)['files']
        for name in ('val.npz', 'val.json'):
            require_digest(LEGACY/name, source_signed[name])
        require_digest(nested/'val_metrics.json', signed['eight/val_metrics.json'])
    previous = read(nested/f'{split}_metrics.json')
    if split == 'test':
        require_digest(sealpath, previous['validation_seal_sha256'])
    last = legacy.capture.LAST_TASK
    block, scored = legacy.read_capture(LEGACY, split, last, False,
                                        seal['source_sha256'] if split == 'test' else None)
    cls_sha = read(LEGACY/f'{split}.json')['sha256']
    if previous['input_sha256'] != cls_sha:
        raise ValueError('CLS archive and original B evaluation differ')
    reference, teacher_sha = reference_predictions(split, cls_sha)
    np.testing.assert_array_equal(reference['roster_ids'], block.roster_ids)
    np.testing.assert_array_equal(reference['image_ids'], np.repeat(block.image_ids, block.counts))
    all_images = np.arange(len(block.image_ids))
    chosen = all_images if max_images is None else np.linspace(
        0, len(all_images)-1, min(max_images, len(all_images)), dtype=int)
    keep = np.repeat(np.isin(all_images, chosen), block.counts)
    counts = block.counts[chosen]
    owners = torch.from_numpy(np.repeat(np.arange(len(chosen)), counts))
    ids = block.roster_ids[keep]
    stage = SimpleNamespace(image_ids=block.image_ids[chosen], counts=counts, roster_inverse=owners,
                            inverse=owners, roster_reliable=block.roster_reliable[keep], score_rows=torch.arange(len(ids)))
    state = legacy.checkpoint_state(block.identity)
    heads, audit = [], []
    for task in range(last+1):
        gate, mean, fit_sha = load_gate(task, legacy.head_rows(state, task), signed)
        stage.cls = block.cls[keep, task]
        q = reference['teacher_prob'][keep][:, list(task_indices(task))]
        head, checks = predict_task(stage, gate, mean, q)
        head.update(roster_ids=ids, image_ids=stage.image_ids[owners.numpy()], teacher_prob=q)
        heads.append(head)
        checks.update(task=task, b_fit_sha256=fit_sha)
        audit.append(checks)

    # Only after every forward pass, attach outcome labels and replay archived baselines.
    positions = {p: i for i, p in enumerate(scored.sample_ids)}
    rows = np.array([positions.get(p, -1) for p in ids], dtype=int)
    use = rows >= 0
    labels = scored.targets.numpy()
    y = np.zeros((len(ids), labels.shape[1]), dtype=labels.dtype)
    y[use] = labels[rows[use]]
    np.testing.assert_array_equal(reference['row_ids'][keep], rows)
    np.testing.assert_array_equal(reference['targets26'][keep], y)
    old_path = nested/f'{split}_predictions'/f'task{last}.npz'
    require_digest(old_path, previous['stages'][last]['prediction_sha256'])
    with np.load(old_path, allow_pickle=False) as previous_scores:
        np.testing.assert_array_equal(previous_scores['sample_ids'], scored.sample_ids)
        np.testing.assert_array_equal(previous_scores['labels'], labels)
        for key, old_key in [('b_off', 'B'), ('mean_off', 'B_train_mean')]:
            all_scores = np.concatenate([h[key][use] for h in heads], axis=1)
            np.testing.assert_allclose(all_scores, previous_scores[old_key][rows[use]], rtol=0, atol=1e-9)
    for head in heads:
        head.update(row_ids=rows, targets26=y)
    return heads, dict(split=split, images=len(chosen), visible_people=len(ids), scored_people=int(use.sum()),
                       cls_sha256=cls_sha, b_seal_sha256=sha256_file(sealpath),
                       teacher_archive_predictions_sha256=teacher_sha, per_head=audit)
