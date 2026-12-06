"""Cross the frozen full-TRAIN CLS gate with the original eight-head CocoER update."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_cls_gate_eight_eval as legacy
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight import CLIP
from scripts.emotic.d9_cocoer_eight_update import affine_logits, hard_prompt
from scripts.emotic.d9_cocoer_targets import _cosines, _features
from scripts.emotic.d9_prob_channel_policy import _label_logits


LEGACY = Path('../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/formal')
TEACHER = Path('../multi-lane-main-d9-cocoer-eight/output/d9_cocoer_eight/seed1/formal')


def _teacher_probabilities(split, task, ids, face, fit, seal):
    """Reapply the frozen text calibrator by visible person ID; no labels enter its inputs."""
    cosines, _ = _cosines(CLIP, split, ids, face, task)
    teacher = fit['teacher']
    inputs = _features(cosines, face, np.asarray(teacher['face_fill']))
    probabilities = expit(_label_logits(teacher['models'], inputs))

    name = f'{split}/task{task}.npz'
    sidecar_name = f'{split}/task{task}.json'
    record = read(TEACHER / sidecar_name)
    fit_sha = seal[f'fit/task{task}.json']
    if record['fit_sha256'] != fit_sha or record['split'] != split or record['task'] != task:
        raise ValueError('Previous teacher predictions and frozen calibration provenance differ')
    if split == 'val':
        require_digest(TEACHER / sidecar_name, seal[sidecar_name])
        if record['sha256'] != seal[name]:
            raise ValueError('Previous Validation predictions differ from their seal')
    else:
        require_digest(TEACHER / 'validation_seal.json', record['seal_sha256'])
    require_digest(TEACHER / name, record['sha256'])
    with np.load(TEACHER / name, allow_pickle=False) as archived:
        donor_ids = archived['roster_ids']
        positions = {person: i for i, person in enumerate(donor_ids)}
        if len(positions) != len(donor_ids):
            raise ValueError('Duplicate person IDs in previous text teacher outputs')
        rows = [positions[person] for person in ids]
        previous = archived['teacher_prob'][rows]
    np.testing.assert_allclose(probabilities, previous, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(hard_prompt(probabilities), hard_prompt(previous))
    return probabilities, float(np.max(np.abs(probabilities - previous)))


@torch.inference_mode()
def predict_split(split, *, max_images=None):
    """Score complete rosters first and attach 26-class annotations in original order afterwards."""
    if split not in ('val', 'test') or (max_images is not None and max_images < 1):
        raise ValueError('Expected a Validation or Test split and a positive image limit')
    old_seal = LEGACY / 'validation_seal.json'
    legacy_sha = sha256_file(old_seal)
    seal = read(old_seal)['files']
    if split == 'val':
        require_digest(LEGACY / 'val.npz', seal['val.npz'])
    block, scored = legacy.read_capture(LEGACY, split, legacy.capture.LAST_TASK, False,
                                        legacy_sha if split == 'test' else None)
    models = legacy.evaluation_heads(LEGACY, block.identity, False)
    selected = np.arange(len(block.image_ids))
    if max_images is not None:
        selected = np.linspace(0, len(selected)-1, min(max_images, len(selected)), dtype=int)
    roster_rows = np.repeat(np.isin(np.arange(len(block.image_ids)), selected), block.counts)
    ids = block.roster_ids[roster_rows]
    face = block.roster_reliable[roster_rows]
    image_ids = block.image_ids[selected]
    owners = np.repeat(np.arange(len(selected)), block.counts[selected])
    all_rows = torch.arange(len(ids), dtype=torch.long)
    stage = SimpleNamespace(image_ids=image_ids, roster_inverse=owners, inverse=owners,
                            roster_reliable=face, score_rows=all_rows)

    archived_name = f'{split}_predictions/task{legacy.capture.LAST_TASK}.npz'
    if split == 'val':
        require_digest(LEGACY / archived_name, seal[archived_name])
    with np.load(LEGACY / archived_name, allow_pickle=False) as saved:
        np.testing.assert_array_equal(scored.sample_ids, saved['sample_ids'])
        np.testing.assert_array_equal(scored.targets.numpy(), saved['labels'])
        baseline = {m: saved[k] for m,k in [('fixed_off','fixed_anchor'),('gate_off','image_channel')]}

    teacher_seal = read(TEACHER / 'validation_seal.json')
    expected_clip = read(CLIP / 'train_clip.json')['sha256']
    heads, checks = [], []
    for task, (_, fixed, gate) in enumerate(models):
        fit_name = f'fit/task{task}.json'
        require_digest(TEACHER / fit_name, teacher_seal[fit_name])
        fit = read(TEACHER / fit_name)
        if (fit['task'] != task or fit['inside_lr'] != .001 or fit['pseudo_threshold'] != .3
                or fit['train_clip_sha256'] != expected_clip):
            raise ValueError(f'Unexpected frozen teacher configuration for task {task}')
        q, teacher_error = _teacher_probabilities(split, task, ids, face, fit, teacher_seal)
        stage.cls = block.cls[roster_rows, task]
        prepared = gate.prepare(stage)
        head = dict(roster_ids=ids, image_ids=image_ids[owners], teacher_prob=q)
        for method, model in [('fixed', fixed), ('gate', gate)]:
            # Pool original features for routing; never rerun the gate on modified CLS.
            original, gate_weights = model.forward_prepared(prepared)
            weights = gate_weights[prepared.score_inverse].clone()
            weights[~prepared.score_reliable, 2] = 0.
            weights /= weights.sum(dim=1, keepdim=True)
            off, on = affine_logits(prepared.aligned, weights, model.head_weights[0],
                                    model.head_biases[0], q, face, inside_lr=.001)
            np.testing.assert_allclose(off, original.numpy(), atol=1e-9, rtol=0)
            head[method+'_off'], head[method+'_on'] = off, on
        heads.append(head)
        checks.append(dict(task=task, teacher_max_abs=teacher_error, fit_sha256=teacher_seal[fit_name],
                           gate_sha256=seal[f'fit/task{task}.pt']))

    # The cohort and archived predictions enter only the verification/scoring join.
    by_id = {person: i for i, person in enumerate(scored.sample_ids)}
    rows = np.asarray([by_id.get(person, -1) for person in ids], dtype=np.int64)
    valid = rows >= 0
    labels = scored.targets.numpy()
    targets26 = np.zeros((len(ids), labels.shape[1]), dtype=labels.dtype)
    targets26[valid] = labels[rows[valid]]
    for task, head in enumerate(heads):
        head.update(row_ids=rows, targets26=targets26)
        for method in baseline:
            previous = baseline[method][rows[valid]][:, list(task_indices(task))]
            current = head[method][valid]
            np.testing.assert_allclose(current, previous, atol=1e-9, rtol=0)
            checks[task][method+'_max_abs'] = float(np.max(np.abs(current-previous)))
    provenance = dict(split=split, images=len(image_ids), visible_people=len(ids), scored_people=int(valid.sum()),
                      cls_sha256=read(LEGACY / f'{split}.json')['sha256'], old_seal_sha256=legacy_sha,
                      old_prediction_sha256=sha256_file(LEGACY / archived_name),
                      teacher_seal_sha256=sha256_file(TEACHER / 'validation_seal.json'),
                      clip_scores_sha256=read(CLIP / f'{split}_clip.json')['sha256'], per_head=checks)
    return heads, provenance
