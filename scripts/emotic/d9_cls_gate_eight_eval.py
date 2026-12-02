"""Fit each task's frozen CLS gate and evaluate cumulative scores after a shared Validation lock."""

import argparse
from dataclasses import dataclass, replace
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision, task_indices
from scripts.emotic import d9_cls_anchor_model as anchor_model
from scripts.emotic import d9_cls_anchored_gate_model as base_gate
from scripts.emotic import d9_cls_gate_eight_capture as capture
from scripts.emotic import d9_cls_gate_eight_model as model
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchor_eval import per_image_bce, score_native_cls
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_fill_image_source import assert_train_roles
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits
from scripts.emotic.run_d9_relation_training import read_state


TASKS = range(len(TASK_SIZES))
PARITY_ATOL = 1e-9
MAX_BRANCH_MEAN_ABS = 0.025
MAX_MAP_DRIFT = 0.10
PREVIOUS_ROOT = Path('../multi-lane-main-d9-cls-anchored-gate')
PREVIOUS_OUT = PREVIOUS_ROOT / 'output/d9_cls_anchored_gate/seed1'
SEALED_FILES = (
    'val.npz', 'val.json', 'val_metrics.json',
    *(f'val_predictions/task{task}.npz' for task in TASKS),
    *(f'train/task{task}.{suffix}' for task in TASKS if task for suffix in ('npz', 'json')),
    *(f'fit/task{task}.{suffix}' for task in TASKS for suffix in ('pt', 'json')),
    *(f'fit/task{task}_oof.npz' for task in TASKS if task),
)


@dataclass
class Capture:
    cls: np.ndarray
    roster_reliable: np.ndarray
    image_ids: np.ndarray
    roster_ids: np.ndarray
    counts: np.ndarray
    identity: dict


@dataclass
class Stage:
    cls: torch.Tensor
    roster_reliable: torch.Tensor
    roster_inverse: torch.Tensor
    score_rows: torch.Tensor
    targets: torch.Tensor
    reliable: torch.Tensor
    inverse: torch.Tensor
    branch_logits: torch.Tensor
    image_ids: np.ndarray
    sample_ids: np.ndarray
    roster_ids: np.ndarray
    counts: np.ndarray


def read_capture(directory, split, task, smoke, seal_sha=None):
    path = (directory / 'train' / f'task{task}.npz' if split == 'train' else directory / f'{split}.npz')
    meta = read(path.with_suffix('.json'))
    identity = meta['identity']
    expected = dict(source=capture.SOURCE, split=split, task=task, smoke=smoke, probe=capture.PROBE,
                    batch=capture.BATCH, code_sha256=sha256_file(Path(capture.__file__)))
    if split == 'test':
        expected['validation_seal_sha256'] = seal_sha
    if (any(identity.get(key) != value for key, value in expected.items())
            or meta['view_order'] != list(VIEWS) or meta['cls_width'] != 512):
        raise ValueError(f'Unexpected anchored-gate capture identity: {path}')
    require_digest(path, meta['sha256'])
    source = capture.source_path(capture.SOURCE)
    if str(source) != identity['source_path']:
        raise ValueError(f'Unexpected C-source checkpoint path: {path}')
    require_digest(source / 'train_image_roles.json', identity['roles_sha256'])
    native, native_identity = capture.read_native(split, task)
    if any(identity[key] != native_identity[key] for key in ('native_sha256', 'config_sha256', 'checkpoint_sha256')):
        raise ValueError(f'Native score or checkpoint signature no longer matches: {path}')
    with np.load(path, allow_pickle=False) as data:
        images, counts, roster, masks, features = (data[key] for key in (
            'image_ids', 'counts', 'roster_ids', 'roster_reliable', 'cls'))
        saved = {key: data[key] for key in ('sample_ids', 'targets', 'reliable', 'branch_logits')}
    people = len(roster)
    shape = (people, 3, 512) if split == 'train' else (people, len(TASKS), 3, 512)
    if (not len(images) or images.shape != (len(images),) or images.tolist() != sorted(set(images.tolist()))
            or counts.shape != (len(images),) or counts.dtype.kind not in 'iu' or np.any(counts < 1)
            or counts.sum() != people or roster.shape != (people,) or len(set(roster.tolist())) != people
            or masks.shape != (people,) or masks.dtype != np.bool_ or features.shape != shape
            or features.dtype != np.float32 or not np.isfinite(features).all()):
        raise ValueError(f'Invalid complete original-image roster or cached CLS shape: {path}')
    np.testing.assert_allclose(np.linalg.norm(features, axis=-1), 1., rtol=0, atol=1e-5)
    keys = [group_key(person, split) for person in roster]
    if keys != np.repeat(images, counts).tolist():
        raise ValueError('Complete roster ordering differs from its original images')
    if split == 'train':
        assert_train_roles(source, images)
    native_selection = np.isin(native['sample_ids'], saved['sample_ids'])
    if not smoke and not native_selection.all():
        raise ValueError(f'Official native scored people were omitted from {path}')
    for name, value in saved.items():
        if not np.array_equal(value, native[name][native_selection]):
            raise ValueError(f'Captured {name} differ from the original score order: {path}')
    block = Capture(features, masks, images, roster, counts, identity)
    _, validated = select_stage(block, saved, split, smoke=False)
    if not np.array_equal(validated.image_ids, images):
        raise ValueError(f'Complete roster contains unexpected unscored images: {path}')
    return block, validated


def select_stage(block, native, split, smoke):
    """Keep all people on the current stage's scored originals and score archived rows only."""
    selected = np.isin(native['sample_ids'], block.roster_ids)
    if not selected.any() or (not smoke and not selected.all()):
        raise ValueError('Final-checkpoint capture does not cover the stage score roster')
    ids, targets, reliability, logits = (native[key][selected] for key in (
        'sample_ids', 'targets', 'reliable', 'branch_logits'))
    image_keys = [group_key(person, split) for person in ids]
    keep_images = np.isin(block.image_ids, image_keys)
    images = block.image_ids[keep_images]
    counts = block.counts[keep_images]
    keep_people = np.repeat(keep_images, block.counts)
    roster = block.roster_ids[keep_people]
    reliable = block.roster_reliable[keep_people]
    positions = {person: row for row, person in enumerate(roster)}
    score_rows = torch.tensor([positions[person] for person in ids], dtype=torch.long)
    owners = torch.from_numpy(np.repeat(np.arange(len(images)), counts))
    if (not np.array_equal(reliable[score_rows.numpy()], reliability)
            or images[owners[score_rows].numpy()].tolist() != image_keys):
        raise ValueError('Scored person identities or Face masks differ from the complete roster')
    cls = torch.from_numpy(block.cls[keep_people])
    stage = Stage(cls, torch.from_numpy(reliable), owners, score_rows,
                  torch.from_numpy(targets.astype(np.float32, copy=False)), torch.from_numpy(reliability),
                  owners[score_rows], torch.from_numpy(logits), images, ids, roster, counts)
    return selected, stage


def checkpoint_state(identity):
    source = Path(identity['source_path'])
    task = identity['task']
    checkpoint = source / 'compact_checkpoints' / f'task{task}.pth'
    config = source / 'config.json'
    require_digest(checkpoint, identity['checkpoint_sha256'])
    require_digest(config, identity['config_sha256'])
    return read_state(checkpoint, read(config), task)


def head_rows(state, task):
    rows = list(task_indices(task))
    kernels, biases = [], []
    for view in VIEWS:
        branch = state['branches'][view]
        kernel, bias = branch['head.weight'], branch['head.bias']
        if (kernel.ndim != 2 or kernel.shape[1] != 512 or bias.shape != (len(kernel),)
                or rows[-1] >= len(kernel)):
            raise ValueError(f'Checkpoint lacks the original head rows for task {task} and {view}')
        kernels.append(kernel[rows])
        biases.append(bias[rows])
    return torch.stack(kernels), torch.stack(biases)


def code_digests():
    files = dict(eval=__file__, capture=capture.__file__, fit_model=model.__file__,
                 gate_model=base_gate.__file__, anchor_model=anchor_model.__file__)
    return {name: sha256_file(Path(path)) for name, path in files.items()}


def previous_task0(smoke, train_identity):
    directory = PREVIOUS_OUT / ('smoke' if smoke else 'formal')
    lock = directory / 'validation_seal.json'
    seal = read(lock)
    for name, suffix in (('eval', 'eval'), ('capture', 'capture'), ('model', 'model')):
        require_digest(PREVIOUS_ROOT / f'scripts/emotic/d9_cls_anchored_gate_{suffix}.py', seal['code_sha256'][name])
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)
    fit = read(directory / 'fit.json')
    old = fit['train_identity']
    for key in ('source', 'source_path', 'config_sha256', 'roles_sha256', 'checkpoint_sha256', 'native_sha256'):
        if old[key] != train_identity[key]:
            raise ValueError(f'Task 0 reuse source differs in {key}')
    if fit['smoke'] != smoke:
        raise ValueError('Task 0 reuse phase differs from the eight-stage fit')
    state = torch.load(directory / 'fit.pt', map_location='cpu', weights_only=True)
    provenance = dict(validation_seal_sha256=sha256_file(lock), files=seal['files'], code_sha256=seal['code_sha256'])
    return state['models']['image_channel'], fit, provenance


def fit_task(directory, task, smoke):
    config = directory / 'fit' / f'task{task}.json'
    output = config.with_suffix('.pt')
    oof_path = config.with_name(f'task{task}_oof.npz')
    if config.is_file():
        verify_task_fit(directory, task, smoke)
        print(f'Task {task} fit already complete', flush=True)
        return
    if (directory / 'validation_seal.json').exists():
        raise ValueError('All task fits are locked by the shared Validation seal')
    config.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(task=task, smoke=smoke, code_sha256=code_digests())
    if task == 0:
        _, identity = capture.read_native('train', 0)
        state, prior_fit, provenance = previous_task0(smoke, identity)
        heads = head_rows(checkpoint_state(identity), task)
        fitted = base_gate.AnchorGate('image_channel', *heads)
        fitted.load_state_dict(state)
        metadata.update(reused_task0=provenance, images=prior_fit['original_images'], people=prior_fit['scored_people'])
        history = prior_fit['histories']['image_channel']
    else:
        capture_block, stage = read_capture(directory, 'train', task, smoke)
        identity = capture_block.identity
        heads = head_rows(checkpoint_state(identity), task)
        folds = model.make_task_folds(stage, task, smoke=smoke)
        fitted, history, oof = model.fit_task(stage, *heads, task=task, smoke=smoke, folds=folds)
        save_npz(oof_path, image_ids=stage.image_ids, sample_ids=stage.sample_ids, inverse=stage.inverse.numpy(),
                 folds=folds, logits=np.asarray(oof))
        capture_path = directory / 'train' / f'task{task}.npz'
        metadata.update(oof_sha256=sha256_file(oof_path), capture_sha256=sha256_file(capture_path),
                        images=len(stage.image_ids), people=len(stage.sample_ids))
    state = fitted.state_dict()
    for key, value in zip(('head_weights', 'head_biases'), heads):
        if not torch.equal(state[key], value.double()):
            raise ValueError(f'Task {task} frozen original head changed during fitting')
    temporary = output.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(state, temporary)
    temporary.replace(output)
    write_json(config, dict(**metadata, train_identity=identity, fit_sha256=sha256_file(output), history=history))
    print(f'Task {task} fit recorded', flush=True)


def verify_task_fit(directory, task, smoke):
    path = directory / 'fit' / f'task{task}.json'
    info = read(path)
    if info['task'] != task or info['smoke'] != smoke or info['code_sha256'] != code_digests():
        raise ValueError(f'Task {task} fit code or phase changed')
    require_digest(path.with_suffix('.pt'), info['fit_sha256'])
    if task:
        training = directory / 'train' / f'task{task}.npz'
        require_digest(training, info['capture_sha256'])
        if read(training.with_suffix('.json'))['identity'] != info['train_identity']:
            raise ValueError(f'Task {task} TRAIN archive identity changed')
        require_digest(path.with_name(f'task{task}_oof.npz'), info['oof_sha256'])
    else:
        prev = PREVIOUS_OUT / ('smoke' if smoke else 'formal') / 'validation_seal.json'
        require_digest(prev, info['reused_task0']['validation_seal_sha256'])
    return info


def evaluation_heads(directory, stage_identity, smoke):
    final_state = checkpoint_state(stage_identity)
    result = []
    for task in TASKS:
        fit = verify_task_fit(directory, task, smoke)
        identity = fit['train_identity']
        for key in ('source', 'source_path', 'config_sha256', 'roles_sha256'):
            if identity[key] != stage_identity[key]:
                raise ValueError(f'Task {task} fit and final CLS capture differ in {key}')
        if task == capture.LAST_TASK and identity['checkpoint_sha256'] != stage_identity['checkpoint_sha256']:
            raise ValueError('Final Task checkpoint differs from its fitted source')
        heads = head_rows(checkpoint_state(identity), task)
        final_heads = head_rows(final_state, task)
        if any(not torch.equal(old, last) for old, last in zip(heads, final_heads)):
            raise ValueError(f'Task {task} head rows changed before final CLS extraction')
        fixed = base_gate.AnchorGate('fixed', *heads).eval()
        dynamic = base_gate.AnchorGate('image_channel', *heads).eval()
        state = torch.load(directory / 'fit' / f'task{task}.pt', map_location='cpu', weights_only=True)
        dynamic.load_state_dict(state)
        if any(not torch.equal(state[key], original.double())
               for key, original in zip(('head_weights', 'head_biases'), heads)):
            raise ValueError(f'Task {task} adapted readout no longer uses its native frozen head')
        result.append((heads, fixed, dynamic))
    return result


def prefix_metrics(stage, logits):
    scores = logits.float().sigmoid().numpy()
    targets = stage.targets.numpy()
    ap = {name: 100. * average_precision(values, labels)
          for name, values, labels in zip(CLASS_ORDER, scores.T, targets.T)}
    return dict(mAP=float(batch_map(logits.float().numpy()[None], targets)[0]),
                image_bce=float(per_image_bce(stage, logits).mean()), class_AP=ap)


def compatibility(stage, raw_replay, fixed, archived, smoke):
    abs_diff = (raw_replay - stage.branch_logits).abs()
    groups = (abs_diff[:, :, 0], abs_diff[:, :, 1], abs_diff[stage.reliable, :, 2])
    per_view = {name: dict(entries=values.numel(),
                           mean_abs=float(values.mean()) if values.numel() else None,
                           max_abs=float(values.max()) if values.numel() else None)
                for name, values in zip(VIEWS, groups)}
    drift = fixed['mAP'] - archived['mAP']
    compatible = (abs(drift) < MAX_MAP_DRIFT and
                  all(row['mean_abs'] is None or row['mean_abs'] < MAX_BRANCH_MEAN_ABS for row in per_view.values()))
    return dict(pass_configured_thresholds=compatible, required=not smoke,
                per_branch=per_view, fixed_mAP_drift=drift,
                limits=dict(abs_mAP=MAX_MAP_DRIFT, branch_mean_abs=MAX_BRANCH_MEAN_ABS))


@torch.inference_mode()
def report(directory, split, block, smoke):
    previous = evaluation_heads(directory, block.identity, smoke)
    report_path = directory / f'{split}_metrics.json'
    pred_dir = directory / f'{split}_predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)
    stages = []
    for task in TASKS:
        native, identity = capture.read_native(split, task)
        _, stage = select_stage(block, native, split, smoke)
        earlier_fit = read(directory / 'fit' / f'task{task}.json')['train_identity']
        for key in ('source', 'source_path', 'config_sha256', 'checkpoint_sha256'):
            if earlier_fit[key] != identity[key]:
                raise ValueError(f'Task {task} archived scores do not match its fitted checkpoint')
        width = sum(TASK_SIZES[:task + 1])
        if stage.targets.shape[1] != width:
            raise ValueError(f'Task {task} archive has an unexpected seen prefix')
        archives = fuse_logits(*stage.branch_logits.unbind(dim=2), stage.reliable)
        native_logits, raw_scores, fixed_scores, learned_scores = [], [], [], []
        max_difference = 0.
        for earlier in range(task + 1):
            heads, fixed, dynamic = previous[earlier]
            task_stage = replace(stage, cls=stage.cls[:, earlier])
            scored = SimpleNamespace(cls=task_stage.cls[task_stage.score_rows], roster_reliable=stage.reliable)
            reference, branches = score_native_cls(scored, heads)
            base, _ = fixed(task_stage)
            torch.testing.assert_close(base, reference, rtol=0, atol=PARITY_ATOL)
            adaptive, _ = dynamic(task_stage)
            max_difference = max(max_difference, float((base - reference).abs().max()))
            native_logits.append(reference)
            raw_scores.append(branches.transpose(1, 2))
            fixed_scores.append(base)
            learned_scores.append(adaptive)
        fixed = torch.cat(fixed_scores, dim=1)
        native_same = torch.cat(native_logits, dim=1)
        dynamic = torch.cat(learned_scores, dim=1)
        raw_replay = torch.cat(raw_scores, dim=1)
        hist_metrics = prefix_metrics(stage, archives)
        reference_metrics = prefix_metrics(stage, native_same)
        fixed_metrics = prefix_metrics(stage, fixed)
        np.testing.assert_allclose(
            [fixed_metrics['mAP'], fixed_metrics['image_bce'], *fixed_metrics['class_AP'].values()],
            [reference_metrics['mAP'], reference_metrics['image_bce'], *reference_metrics['class_AP'].values()],
            rtol=0, atol=PARITY_ATOL)
        learned = prefix_metrics(stage, dynamic)
        compat = compatibility(stage, raw_replay, fixed_metrics, hist_metrics, smoke)
        rows = dict(archived_fixed=hist_metrics, fixed_anchor=fixed_metrics, image_channel=learned)
        stages.append(dict(task=task, images=len(stage.image_ids), people=len(stage.sample_ids), roster_people=len(stage.cls),
                           prefix_width=width, capture_native_sha256=identity['native_sha256'],
                           anchor_native_max_difference=max_difference, archive_compatibility=compat, metrics=rows))
        save_npz(pred_dir / f'task{task}.npz', image_ids=stage.image_ids, sample_ids=stage.sample_ids,
                 inverse=stage.inverse.numpy(), reliable=stage.reliable.numpy(), labels=stage.targets.numpy(),
                 archived_fixed=archives.numpy(), fixed_anchor=fixed.numpy(), native_on_cls=native_same.numpy(),
                 image_channel=dynamic.numpy())
    aggregate = {key: dict(final_mAP=stages[-1]['metrics'][key]['mAP'],
                           average_mAP=float(np.mean([row['metrics'][key]['mAP'] for row in stages])))
                 for key in stages[0]['metrics']}
    write_json(report_path, dict(smoke=smoke, split=split, stages=stages, aggregate=aggregate))
    failures = [row['task'] for row in stages if not row['archive_compatibility']['pass_configured_thresholds']]
    if failures and not smoke:
        raise ValueError(f'{split} archive compatibility exceeds agreed tolerance at stages {failures}; see {report_path}')
    return aggregate


def verify_seal(directory):
    seal = read(directory / 'validation_seal.json')
    if seal['code_sha256'] != code_digests() or set(seal['files']) != set(SEALED_FILES):
        raise ValueError('The joint Validation lock no longer matches its study code or artifact list')
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)


def run(split, task, smoke):
    directory = capture.OUT / ('smoke' if smoke else 'formal')
    if split == 'fit':
        fit_task(directory, task, smoke)
        return
    seal = directory / 'validation_seal.json'
    if split == 'val' and seal.exists():
        verify_seal(directory)
        print('All eight Validation stages already sealed', flush=True)
        return
    if split == 'test':
        verify_seal(directory)
    block, _ = read_capture(directory, split, capture.LAST_TASK, smoke,
                            sha256_file(seal) if split == 'test' else None)
    summary = report(directory, split, block, smoke)
    if split == 'val':
        write_json(seal, dict(code_sha256=code_digests(), files={name: sha256_file(directory / name)
                                                               for name in SEALED_FILES}))
    print(split, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('fit', 'val', 'test'))
    parser.add_argument('--task', type=int, choices=TASKS)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if (args.split == 'fit') != (args.task is not None):
        parser.error('--task is required only for fit')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split, args.task, args.smoke)
