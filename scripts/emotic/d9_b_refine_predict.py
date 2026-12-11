"""Refine aligned B features, then select view weights with the frozen original gate."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_cls_gate_eight_eval as legacy
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_b_order_predict import B_ROOT, LEGACY, load_gate, native_displacement
from scripts.emotic.d9_cls_anchored_gate_eval import face_patterns, pooled_train_gates
from scripts.emotic.d9_cocoer_eight_update import _feature_inputs, corrected_features, hard_prompt

ORDER_ROOT = Path('../multi-lane-main-d9-b-text-order/output/d9_b_text_order/seed1/formal')


def refine_features(aligned, head_weight, head_bias, teacher_prob, face_reliable, family, step, class_gain=None):
    """One person-specific affine BCE step. Unreliable faces receive zero displacement."""
    if family == 'hard':
        return corrected_features(aligned, head_weight, head_bias, teacher_prob, face_reliable,
                                  inside_lr=step, class_gain=class_gain)
    if family not in ('soft', 'hard_equal', 'positive_conf'):
        raise ValueError(f'Unsupported correction family {family}')
    x, w, b, q, face, gain = _feature_inputs(
        aligned, head_weight, head_bias, teacher_prob, face_reliable, step, class_gain)
    result = np.empty(x.shape, dtype=np.float64)
    for start in range(0, len(x), 256):
        rows = slice(start, start + 256)
        h = np.asarray(x[rows], dtype=np.float64)
        prob = np.exp(-np.logaddexp(0., -(h @ w.T + b)))
        teacher = np.asarray(q[rows], dtype=np.float64)[:, None, :]
        if family == 'soft':
            error = prob - teacher
        elif family == 'hard_equal':
            error = prob - hard_prompt(teacher)
        else:
            positive = hard_prompt(teacher)
            confidence = np.clip((teacher - .3) / .7, 0., 1.)
            pos_weight = np.float32(1.) / np.log(np.float32(2.2))
            error = (prob - positive) * np.where(positive, pos_weight * confidence, np.float32(.0001))
        if class_gain is not None:
            error *= gain
        norm_sq = np.einsum('nvd,nvd->nv', h, h)
        delta = (step * (norm_sq + 1.))[:, :, None] * (error @ w)
        delta[~face[rows], 2] = 0.
        result[rows] = h - delta
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite refined features')
    return result


def read_reference(split):
    sealpath = ORDER_ROOT/'validation_seal.json'
    seal = read(sealpath)
    path = ORDER_ROOT/f'{split}_predictions.npz'
    summary_path = ORDER_ROOT/f'{split}_summary.json'
    if split == 'val':
        for member in (summary_path, path):
            require_digest(member, seal['files'][member.name])
    summary = read(summary_path)
    if split == 'test':
        require_digest(sealpath, summary['validation_seal_sha256'])
    config = summary['config']
    if (config != seal['config'] or config['protocol'] != 'b5c3' or config['arm'] != 'B'
            or config['inside_lr'] != .001 or config['threshold'] != .3 or summary['smoke']
            or summary['split'] != split):
        raise ValueError('Expected the frozen eight-stage B teacher and native roster')
    require_digest(path, summary['prediction_sha256'])
    keys = ('roster_ids', 'image_ids', 'row_ids', 'targets26', 'teacher_prob',
            'correct_then_route', 'b_off', 'mean_off', 'mean_on')
    with np.load(path, allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in keys}
    return arrays, summary


def predict_task(stage, gate, means, q, grouped):
    base = gate.prepare(stage)
    face = np.asarray(base.score_reliable)
    w, b = gate.head_weights[0].numpy(), gate.head_biases[0].numpy()
    native = torch.as_tensor(stage.cls, dtype=torch.float64)
    pooled, usage = pooled_train_gates(face_patterns(stage), means)
    original_weights = gate.forward_prepared(base)[1]
    outputs, stats = {}, {}
    ref = base.aligned.numpy()
    for (family, step, gain), names in grouped.items():
        refined = refine_features(ref, w, b, q, face, family, step, gain)
        diff = refined - ref
        dx, _ = native_displacement(diff, gate.head_weights.numpy(), gate.full_pseudoinverse.numpy())
        np.testing.assert_array_equal(dx[~face, 2], 0.)
        updated = gate.prepare(SimpleNamespace(**{**vars(stage), 'cls': native + torch.from_numpy(dx)}))
        residual = float(np.max(np.abs(updated.aligned.numpy() - refined)))
        if residual > 1e-9:
            raise ValueError(f'Corrected features failed native roundtrip ({residual})')
        updated = replace(updated, aligned=torch.from_numpy(refined))
        for name in names:
            if name.endswith('_mean'):
                weights = pooled
                logits = gate._readout(updated, weights)
            else:
                logits, weights = gate.forward_prepared(updated)
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite corrected logits')
            outputs[name] = logits.numpy()
            stats[name] = dict(roundtrip_max_abs=residual, mean_abs_weight_shift=float(
                (weights - original_weights).abs().mean()))
        del updated, diff, dx, refined
    return outputs, dict(candidate_stats=stats, mean_usage=usage)


@torch.inference_mode()
def predict_split(split, candidates, max_images=None, *, task_gains=None, gate_source=B_ROOT, gate_reader=load_gate,
                  teacher_provider=None, with_view_prob=False, feature_teacher=None):
    """Predict all requested routes from one read of the frozen split's complete CLS roster."""
    if split not in ('val', 'test') or not candidates or (max_images is not None and max_images < 1):
        raise ValueError('Invalid split, empty candidate grid or invalid image limit')
    task_gains = {} if task_gains is None else task_gains
    if not set(task_gains).issubset(candidates):
        raise ValueError('Class gains require a corresponding evaluation method')
    for name, (family, step) in candidates.items():
        if not np.isfinite(step) or step < 0:
            raise ValueError(f'Unexpected correction strength for {name}')

    reference, summary = read_reference(split)
    seals = summary['config']['source_seals']
    b_seal = gate_source/'eight'/'validation_seal.json'
    if gate_source == B_ROOT:
        require_digest(b_seal, seals['b_gate'])
    gate_record = read(b_seal)
    if gate_record['source_sha256'] != seals['cls']:
        raise ValueError('Gate and teacher archives use different deployment features')
    cls_seal = LEGACY/'validation_seal.json'
    require_digest(cls_seal, seals['cls'])
    if split == 'val':
        signed = read(cls_seal)['files']
        for name in ('val.npz', 'val.json'):
            require_digest(LEGACY/name, signed[name])
    sig = gate_record['inputs']
    last = legacy.capture.LAST_TASK
    block, scored = legacy.read_capture(LEGACY, split, last, False,
                                        seals['cls'] if split == 'test' else None)
    cls_sha = read(LEGACY/f'{split}.json')['sha256']
    if cls_sha != summary['input_provenance']['cls_sha256']:
        raise ValueError('Archived CLS differ from the original B order experiment')
    np.testing.assert_array_equal(reference['roster_ids'], block.roster_ids)
    np.testing.assert_array_equal(reference['image_ids'], np.repeat(block.image_ids, block.counts))
    n = len(block.image_ids)
    chosen = np.arange(n) if max_images is None else np.linspace(0, n-1, min(n, max_images), dtype=int)
    keep = np.repeat(np.isin(np.arange(n), chosen), block.counts)
    counts = block.counts[chosen]
    owners = torch.from_numpy(np.repeat(np.arange(len(chosen)), counts))
    ids = block.roster_ids[keep]
    stage = SimpleNamespace(image_ids=block.image_ids[chosen], counts=counts, roster_inverse=owners,
                            inverse=owners, roster_reliable=block.roster_reliable[keep],
                            score_rows=torch.arange(len(ids)))
    state = legacy.checkpoint_state(block.identity)
    audit, heads = [], []
    for task in range(last + 1):
        cols = list(task_indices(task))
        gate, means, fit_sha = gate_reader(task, legacy.head_rows(state, task), sig)
        grouped = defaultdict(list)
        for name, (family, step) in candidates.items():
            gain = tuple(task_gains[name][task]) if name in task_gains else None
            grouped[family, float(step), gain].append(name)
        stage.cls = block.cls[keep, task]
        q = reference['teacher_prob'][keep][:, cols]
        if feature_teacher is not None:
            if teacher_provider is not None:
                raise ValueError('Expected a single teacher source')
            q = feature_teacher(task, stage.cls, stage.roster_reliable)
            if q.shape != (len(ids), len(cols)) or not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
                raise ValueError('Invalid task-feature teacher probabilities')
        if teacher_provider is None:
            head, checks = predict_task(stage, gate, means, q, grouped)
        else:
            head, checks = {}, {'candidate_stats': {}}
            for spec, names in grouped.items():
                for name in names:
                    teacher = teacher_provider(name, task, ids, stage.roster_reliable)
                    if teacher.shape != q.shape or not np.isfinite(teacher).all() or ((teacher < 0) | (teacher > 1)).any():
                        raise ValueError(f'Invalid {name} teacher probabilities for task {task}')
                    output, detail = predict_task(stage, gate, means, teacher, {spec: [name]})
                    head.update(output)
                    head['q_' + name] = teacher
                    checks['candidate_stats'].update(detail['candidate_stats'])
        for key, (family, step) in candidates.items():
            if teacher_provider is not None or gate_source != B_ROOT or key in task_gains or family != 'hard' or step not in (0., .001):
                continue
            archive_key = ('mean_on' if key.endswith('_mean') else 'correct_then_route') if step else (
                'mean_off' if key.endswith('_mean') else 'b_off')
            old = reference[archive_key][keep][:, cols]
            np.testing.assert_allclose(head[key], old, rtol=0, atol=1e-9)
            checks['candidate_stats'][key]['historic_logit_max_abs'] = float(np.max(np.abs(head[key]-old)))
        if with_view_prob:
            aligned = gate.prepare(stage).aligned
            head['view_prob'] = (aligned @ gate.head_weights[0].T + gate.head_biases[0]).sigmoid().numpy()
            head['face_ok'] = np.asarray(stage.roster_reliable)
        head.update(roster_ids=ids, image_ids=stage.image_ids[owners.numpy()], teacher_prob=q)
        heads.append(head)
        audit.append(dict(task=task, gate_sha256=fit_sha, **checks))

    # Attach annotations only after every forward pass; rosters above include non-scoring people.
    positions = {person: r for r, person in enumerate(scored.sample_ids)}
    rows = np.asarray([positions.get(person, -1) for person in ids], dtype=np.int64)
    use = rows >= 0
    labels = scored.targets.numpy()
    targets = np.zeros((len(ids), labels.shape[1]), dtype=labels.dtype)
    targets[use] = labels[rows[use]]
    np.testing.assert_array_equal(rows, reference['row_ids'][keep])
    np.testing.assert_array_equal(targets, reference['targets26'][keep])
    for head in heads:
        head.update(row_ids=rows, targets26=targets)
    return heads, dict(split=split, cls_sha256=cls_sha, order_predictions_sha256=summary['prediction_sha256'],
                       order_seal_sha256=sha256_file(ORDER_ROOT/'validation_seal.json'), images=len(chosen),
                       visible_people=len(ids), scored_people=int(use.sum()), per_head=audit)
