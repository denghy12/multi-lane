"""Apply one locked, person-specific CocoER feature step under frozen OOF gates."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_cls_gate_eight_eval as legacy
from scripts.emotic import d9_full_train_oof_eight_fit as oof_fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import face_patterns, pooled_train_gates
from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate
from scripts.emotic.d9_cocoer_eight_update import affine_logits
from scripts.emotic.d9_cocoer_full_gate_predict import LEGACY, TEACHER

OOF = Path('../multi-lane-main-d9-full-train-oof-eight/output/d9_full_train_oof_eight/seed1/formal')
FULL_GATE = Path('../multi-lane-main-d9-cocoer-full-gate/output/d9_cocoer_full_gate/seed1/formal')


def reference_predictions(split, cls_sha):
    """Load the exact per-person teacher used for the published fixed correction."""
    path = FULL_GATE / f'{split}_predictions.npz'
    seal_path = FULL_GATE / 'validation_seal.json'
    seal = read(seal_path)
    summary_path = FULL_GATE / f'{split}_summary.json'
    if split == 'val':
        for member in (summary_path, path):
            require_digest(member, seal['files'][member.name])
    previous = read(summary_path)
    if split == 'test':
        require_digest(seal_path, previous['val_seal_sha256'])
    config = previous['config']
    if (config != seal['config'] or previous['split'] != split or previous['smoke']
            or config['inside_lr'] != .001 or config['threshold'] != .3
            or previous['input_provenance']['cls_sha256'] != cls_sha):
        raise ValueError('Mismatched full-TRAIN CLS or archived prompt protocol')
    require_digest(TEACHER / 'validation_seal.json', config['teacher_archive_sha256'])
    require_digest(LEGACY / 'validation_seal.json', config['gate_archive_sha256'])
    require_digest(path, previous['prediction_sha256'])
    with np.load(path, allow_pickle=False) as data:
        keys = ('roster_ids', 'image_ids', 'row_ids', 'targets26', 'teacher_prob', 'fixed_off', 'fixed_on')
        return {key: data[key] for key in keys}, previous['prediction_sha256']


def score_method(head, name, model, prepared, pre_mask_weights, q, face):
    original, _ = model.forward_prepared(prepared, gate_override=pre_mask_weights)
    weights = pre_mask_weights[prepared.score_inverse].clone()
    weights[~prepared.score_reliable, 2] = 0.
    weights /= weights.sum(dim=1, keepdim=True)
    off, on = affine_logits(prepared.aligned, weights, model.head_weights[0], model.head_biases[0],
                            q, face, inside_lr=.001)
    np.testing.assert_allclose(off, original.numpy(), atol=1e-9, rtol=0)
    head[name + '_off'], head[name + '_on'] = off, on


@torch.inference_mode()
def predict_split(split, *, max_images=None):
    if split not in ('val', 'test') or (max_images is not None and max_images < 1):
        raise ValueError('Expected val or test, and a positive image limit')
    source_seal = LEGACY / 'validation_seal.json'
    oof_seal = OOF / 'validation_seal.json'
    sealed = read(oof_seal)
    signed = sealed['files']
    require_digest(source_seal, sealed['source_seal_sha256'])
    require_digest(OOF / 'folds.json', signed['folds.json'])
    if split == 'val':
        for name in ('val.npz', 'val.json'):
            require_digest(LEGACY / name, read(source_seal)['files'][name])
    last = legacy.capture.LAST_TASK
    block, scored = legacy.read_capture(LEGACY, split, last, False,
                                        sealed['source_seal_sha256'] if split == 'test' else None)
    cls_sha = read(LEGACY / f'{split}.json')['sha256']
    ref, ref_sha = reference_predictions(split, cls_sha)
    np.testing.assert_array_equal(ref['roster_ids'], block.roster_ids)
    np.testing.assert_array_equal(ref['image_ids'], np.repeat(block.image_ids, block.counts))

    all_images = np.arange(len(block.image_ids))
    selected = all_images
    if max_images is not None:
        selected = np.linspace(0, len(all_images)-1, min(max_images, len(all_images)), dtype=int)
    keep = np.repeat(np.isin(all_images, selected), block.counts)
    counts = block.counts[selected]
    owners = torch.from_numpy(np.repeat(np.arange(len(selected)), counts))
    ids, face = block.roster_ids[keep], block.roster_reliable[keep]
    stage = SimpleNamespace(image_ids=block.image_ids[selected], counts=counts, roster_inverse=owners,
                            inverse=owners, roster_reliable=face, score_rows=torch.arange(len(ids)))
    patterns = face_patterns(stage)
    checkpoint = legacy.checkpoint_state(block.identity)

    heads, checks = [], []
    for task in range(last + 1):
        for path in oof_fit.fit_paths(OOF, task):
            require_digest(path, signed[str(path.relative_to(OOF))])
        models, metadata = oof_fit.load_fit(OOF, task)
        gate = models['oof']
        native_weights, native_bias = legacy.head_rows(checkpoint, task)
        torch.testing.assert_close(gate.head_weights, native_weights.double(), rtol=0, atol=0)
        torch.testing.assert_close(gate.head_biases, native_bias.double(), rtol=0, atol=0)
        fixed = AnchorGate('fixed', native_weights, native_bias).eval()
        stage.cls = block.cls[keep, task]
        prepared = gate.prepare(stage)
        cols = list(task_indices(task))
        q = ref['teacher_prob'][keep][:, cols]
        head = dict(roster_ids=ids, image_ids=ref['image_ids'][keep], teacher_prob=q)
        own_weights = gate.forward_prepared(prepared)[1]
        fixed_weights = fixed.forward_prepared(prepared)[1]
        means, usage = pooled_train_gates(patterns, metadata['train_mean_gates']['oof'])
        for name, model, weight in [('fixed', fixed, fixed_weights), ('gate', gate, own_weights),
                                    ('mean', gate, means)]:
            score_method(head, name, model, prepared, weight, q, face)
        replay = {}
        for key in ('fixed_off', 'fixed_on'):
            expected = ref[key][keep][:, cols]
            np.testing.assert_allclose(head[key], expected, rtol=0, atol=1e-9)
            replay[key] = float(np.max(np.abs(head[key] - expected)))
        heads.append(head)
        checks.append(dict(task=task, gate_sha256=metadata['weights_sha256'], mean_usage=usage,
                           fixed_replay=replay))

    # Read cohort and ground truth only for the scoring join and historical replay.
    score_index = {person: i for i, person in enumerate(scored.sample_ids)}
    rows = np.array([score_index.get(person, -1) for person in ids], dtype=np.int64)
    valid = rows >= 0
    y = scored.targets.numpy()
    labels = np.zeros((len(ids), y.shape[1]), dtype=y.dtype)
    labels[valid] = y[rows[valid]]
    np.testing.assert_array_equal(ref['row_ids'][keep], rows)
    np.testing.assert_array_equal(ref['targets26'][keep], labels)
    old_name = f'{split}_predictions/task{last}.npz'
    if split == 'val':
        old_sha = signed[old_name]
    else:
        previous = read(OOF / 'test_metrics.json')
        require_digest(oof_seal, previous['validation_seal_sha256'])
        old_sha = previous['stages'][last]['prediction_sha256']
    require_digest(OOF / old_name, old_sha)
    with np.load(OOF / old_name, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['sample_ids'], scored.sample_ids)
        np.testing.assert_array_equal(saved['labels'], y)
        for name, previous_key in [('fixed_off', 'fixed_anchor'), ('gate_off', 'oof'),
                                   ('mean_off', 'oof_train_mean')]:
            expected = saved[previous_key][rows[valid]]
            for task, head in enumerate(heads):
                ref_logit = expected[:, list(task_indices(task))]
                actual = head[name][valid]
                np.testing.assert_allclose(actual, ref_logit, atol=1e-9, rtol=0)
                checks[task][name+'_max_abs'] = float(np.max(np.abs(actual - ref_logit)))
    for head in heads:
        head.update(row_ids=rows, targets26=labels)
    return heads, dict(split=split, images=len(selected), visible_people=len(ids),
                       scored_people=int(valid.sum()), cls_sha256=cls_sha, oof_seal_sha256=sha256_file(oof_seal),
                       old_seal_sha256=sealed['source_seal_sha256'], oof_predictions_sha256=old_sha,
                       teacher_seal_sha256=sha256_file(TEACHER / 'validation_seal.json'),
                       correction_reference_sha256=ref_sha, per_head=checks)
