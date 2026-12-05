"""Fit the original three Task CLS exposure arms for each incremental stage."""

import argparse
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_cls_anchored_gate_eval as task0
from scripts.emotic import d9_cls_anchored_gate_model as gate
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_full_train_gate_loss_fit as prior
from scripts.emotic import d9_full_train_loss_eight_fit as history
from scripts.emotic import d9_full_train_oof_capture as task0_capture
from scripts.emotic import d9_full_train_oof_eight_capture as capture
from scripts.emotic import d9_full_train_oof_fit as previous
from scripts.emotic import d9_pca_width_fit as shared
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_gate_eight_model import task_metrics
from scripts.emotic.d9_full_train_oof_fit import (
    ARMS, STEPS, TOL, blank_capture, capture_rows, frame_drift, prepare_for_model,
)
from scripts.emotic.evaluate_d9_relation import write_json


TASKS = tuple(range(len(TASK_SIZES)))


def fit_paths(out, task):
    path = Path(out) / 'fit' / f'task{task}.pt'
    return path, path.with_suffix('.json')


def load_fit(out, task):
    path, sidecar = fit_paths(out, task)
    details = read(sidecar)
    identity = details['identity']
    if (identity['task'] != task or identity['methods'] != list(ARMS)
            or identity['fit_code_sha256'] != sha256_file(Path(__file__))
            or identity['partition_sha256'] != sha256_file(Path(out) / 'folds.json')):
        raise ValueError(f'Task {task} gate fit does not match this partition or implementation')
    require_digest(path, details['weights_sha256'])
    payload = torch.load(path, map_location='cpu', weights_only=True)
    states, means = payload['models'], payload['train_mean_gates']
    if set(states) != set(ARMS) or set(means) != set(ARMS):
        raise ValueError('Incomplete stage-two gate state')
    models = {}
    for name, state in states.items():
        model = shared.WidthGate(gate.PCA_DIM, state['head_weights'], state['head_biases'])
        model.load_state_dict(state)
        models[name] = model.eval()
        if 'all_train' not in means[name]:
            raise ValueError(f'Missing global TRAIN average for {name}')
        task0.checked_gates(torch.stack(list(means[name].values())), len(means[name]))
    details['train_mean_gates'] = means
    return models, details


def train_identity(source, anchored, task, partition):
    directory = anchored if task == 0 else source
    field = 'anchor_seal_sha256' if task == 0 else 'source_seal_sha256'
    seal = directory / 'validation_seal.json'
    require_digest(seal, partition[field])
    train = Path('train.npz') if task == 0 else Path('train') / f'task{task}.npz'
    meta = train.with_suffix('.json')
    source_train_sha = partition['source_train_sha256'][str(task)]
    signed = read(seal)['files']
    if source_train_sha != signed[str(train)]:
        raise ValueError(f'Task {task} uses a different canonical TRAIN capture')
    require_digest(directory / train, source_train_sha)
    require_digest(directory / meta, signed[str(meta)])
    return partition[field], source_train_sha


def legacy_task0_artifacts(directory, partition, mode, train_sha):
    lock = directory / 'validation_seal.json'
    require_digest(lock, partition['prior_task0_seal_sha256'])
    validation = read(lock)
    if validation['mode'] != mode or validation['anchored_seal_sha256'] != partition['anchor_seal_sha256']:
        raise ValueError('Task 0 provenance changed across this continuation')
    manifest = directory / 'folds.json'
    require_digest(manifest, validation['files']['folds.json'])
    require_digest(manifest, partition['prior_task0_folds_sha256'])
    old = read(manifest)
    ids = partition['tasks']['0']
    if (old['source_train_sha256'] != train_sha or old['mode'] != mode
            or ids['all_image_ids'] != old['all_image_ids']
            or ids['all_score_ids'] != old['all_score_ids']
            or len(old['folds']) != partition['n_folds']):
        raise ValueError('Canonical Task 0 TRAIN membership changed')
    names = [p.relative_to(directory) for p in previous.fit_paths(directory)]
    captures = []
    for row, original in zip(partition['folds'], old['folds']):
        if (row['fold'] != original['fold'] or row['cyclic_seen_fold'] != original['cyclic_seen_fold']
                or any(original[key] != value for key, value in row['task_holdouts']['0'].items())):
            raise ValueError(f"Task 0 continuation changed fold {row['fold']} assignment")
        captures.extend(p.relative_to(directory)
                        for p in task0_capture.capture_paths(directory, row['fold'], 'train'))
    signed = validation['files']
    for name in (*names, *captures):
        require_digest(directory / name, signed[str(name)])
    ident = read(directory / names[1])['identity']
    if (ident['task'] != 0 or ident['mode'] != mode or ident['steps'] != STEPS[mode]
            or ident['source_train_sha256'] != train_sha or ident['train_capture_sha256']
            != {str(name): signed[str(name)] for name in captures}):
        raise ValueError('Prior Task 0 gate did not use the same signed inputs and budget')
    return directory / names[0], directory / names[1], partition['prior_task0_seal_sha256']


def assemble_train(out, task, full_stage, full_readout, partition):
    full_prepared = full_readout.prepare(full_stage)
    arms = {'full_seen': full_prepared, **{name: blank_capture(full_prepared) for name in ARMS[1:]}}
    task_key = str(task)
    assignments = [row['task_holdouts'][task_key]['holdout_images'] for row in partition['folds']]
    rows = {name: np.zeros(len(full_stage.image_ids), dtype=bool) for name in ARMS[1:]}
    for entry in partition['folds']:
        fold, seen = entry['fold'], entry['cyclic_seen_fold']
        fold_stage, heads = capture.load_capture(out, fold, 'train', task)
        expected = set(assignments[fold]) | set(assignments[seen])
        if set(fold_stage.image_ids.tolist()) != expected:
            raise ValueError(f'Task {task} fold {fold} misses held-out or cyclic seen TRAIN images')
        prepared = prepare_for_model(fold_stage, full_readout, heads)
        for arm, slot in (('oof', fold), ('fold_seen', seen)):
            originals = np.flatnonzero(np.isin(full_stage.image_ids, assignments[slot]))
            own, full_people, fold_people = capture_rows(full_stage, fold_stage, originals)
            target = arms[arm]
            if rows[arm][originals].any() or not torch.equal(target.face_fraction[originals],
                                                            prepared.face_fraction[own]):
                raise ValueError(f'Duplicate originals or different Face masks in {arm} from fold {fold}')
            rows[arm][originals] = True
            target.image_means[originals] = prepared.image_means[own]
            target.aligned[full_people] = prepared.aligned[fold_people]
            target.reference[full_people] = prepared.reference[fold_people]
    if any(not selected.all() for selected in rows.values()):
        raise ValueError(f'All Task {task} TRAIN originals must appear exactly once per exposure arm')
    return arms


def fit_new_task(args, partition, reference, identity, destination, sidecar):
    task, mode, out = args.task, args.mode, args.out
    block, full_stage = eight.read_capture(args.source, 'train', task, mode == 'smoke')
    task_roster = partition['tasks'][str(task)]
    if (full_stage.image_ids.tolist() != task_roster['all_image_ids']
            or full_stage.sample_ids.tolist() != task_roster['all_score_ids']):
        raise ValueError(f'Task {task} canonical TRAIN roster has changed')
    native_heads = eight.head_rows(eight.checkpoint_state(block.identity), task)
    fixed = gate.AnchorGate('fixed', *native_heads).eval()
    assembled = assemble_train(out, task, full_stage, fixed, partition)
    center, basis, eigvals = shared.shared_pca(assembled['full_seen'])
    width = gate.PCA_DIM
    drift = {f'{b}_vs_{a}': frame_drift(assembled[a], assembled[b], basis[:, :width], center)
             for a, b in (('full_seen', 'fold_seen'), ('full_seen', 'oof'), ('fold_seen', 'oof'))}
    states, histories, means = {}, {}, {}
    patterns = task0.face_patterns(full_stage)
    initial_digest = None
    for arm, prepared in assembled.items():
        fixed_logits, _ = fixed.forward_prepared(prepared)
        torch.testing.assert_close(fixed_logits, prepared.reference, rtol=0, atol=TOL)
        model = shared.initialize(width, *native_heads, center, basis)
        digest = prior.tensor_digest(model.state_dict())
        if initial_digest is None:
            initial_digest = digest
        elif initial_digest != digest:
            raise ValueError(f'Task {task} starts the three arms from different gate parameters')
        report = shared.train_gate(model, prepared, full_stage, task, STEPS[mode])
        with torch.no_grad():
            _, weights = model.forward_prepared(prepared)
            task0.checked_gates(weights, len(patterns))
            means[arm] = task0.training_mean_gates(patterns, weights)
            report.update(fixed_metrics=task_metrics(full_stage, fixed_logits.float().numpy(), task),
                          fixed_logit_parity=float((fixed_logits - prepared.reference).abs().max()),
                          gate_variation=task0.variation(weights), train_mean_pattern_count=len(means[arm]))
        if arm == 'full_seen' and reference is not None:
            archived = torch.load(reference, map_location='cpu', weights_only=True)
            report['historical_full_seen_parameter_parity'] = history.state_parity(
                model.state_dict(), archived, f'Task {task} previous full-TRAIN BCE gate')
        states[arm], histories[arm] = model.state_dict(), report
        print(f'Task {task}, {arm}: train mAP {report["train_metrics"]["mAP"]:.4f}', flush=True)
    tmp = destination.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(models=states, train_mean_gates=means), tmp)
    tmp.replace(destination)
    write_json(sidecar, dict(identity=identity, weights_sha256=sha256_file(destination), histories=histories,
                             initial_gate_sha256=initial_digest, drift=drift,
                             retained_pca_train_variance=float(eigvals[:width].sum() / eigvals.sum()),
                             train_images=len(full_stage.image_ids), train_people=len(full_stage.sample_ids),
                             train_full_roster_people=len(full_stage.roster_ids),
                             train_capture_identity=block.identity))


def fit(args):
    task, out, mode = args.task, args.out, args.mode
    manifest = out / 'folds.json'
    partition = read(manifest)
    if (partition['mode'] != mode or partition['n_folds'] != 5
            or partition['task_sizes'] != list(TASK_SIZES)):
        raise ValueError('Unexpected mode, folds or task sequence')
    seal_sha, train_sha = train_identity(args.source, args.anchored, task, partition)
    destination, sidecar = fit_paths(out, task)
    reused, reference = None, None
    if task == 0:
        if args.previous_task0 is None:
            raise ValueError('Task 0 needs the signed prior five-fold output')
        reused = legacy_task0_artifacts(args.previous_task0, partition, mode, train_sha)
        provenance = dict(source_seal_sha256=reused[2], fit_sha256=sha256_file(reused[0]),
                          fit_summary_sha256=sha256_file(reused[1]))
    else:
        paths = [p for fold in range(partition['n_folds'])
                 for p in capture.capture_paths(out, fold, 'train', task)]
        provenance = {str(path.relative_to(out)): sha256_file(path) for path in paths}
        if args.baseline is not None and mode == 'formal':
            reference, report = history.fit_paths(args.baseline, task, 'bce')
            history.signed_files(args.baseline, [str(p.relative_to(args.baseline)) for p in (reference, report)])
            archived = read(report)['identity']
            if archived['train_sha256'] != train_sha or archived['steps'] != STEPS[mode]:
                raise ValueError(f'Task {task} previous full-TRAIN BCE used different TRAIN input or budget')
    identity = dict(task=task, mode=mode, methods=list(ARMS), opt='AdamW', objective='image_equal_bce',
                    lr=gate.LEARNING_RATE, weight_decay=gate.WEIGHT_DECAY, offset_max=gate.OFFSET_CAP,
                    offset_penalty=gate.PENALTY, seed=gate.SEED, rank=gate.RANK, pca_width=gate.PCA_DIM,
                    steps=STEPS[mode], fit_code_sha256=sha256_file(Path(__file__)),
                    source_train_sha256=train_sha, source_seal_sha256=seal_sha,
                    partition_sha256=sha256_file(manifest), fold_sources=provenance,
                    baseline_sha256=sha256_file(reference) if reference is not None else None,
                    frame='shared_architecture_native_axes_with_full_head_score_preserving_projection',
                    pca='shared_legacy_full_seen_train_pca')
    if sidecar.is_file():
        if read(sidecar)['identity'] != identity:
            raise ValueError(f'Existing Task {task} fit differs from the current inputs')
        return load_fit(out, task)
    if (out / 'validation_seal.json').exists():
        raise ValueError('Cannot change a fit after sealing Validation')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if reused is not None:
        previous.load_fit(args.previous_task0)
        tmp = destination.with_suffix(f'.{os.getpid()}.tmp')
        shutil.copyfile(reused[0], tmp)
        require_digest(tmp, provenance['fit_sha256'])
        tmp.replace(destination)
        details = read(reused[1])
        details.update(identity=identity, reused_task0=provenance)
        write_json(sidecar, details)
        print('Task 0: reused byte-identical three-arm fit and TRAIN mean ratios', flush=True)
    else:
        fit_new_task(args, partition, reference, identity, destination, sidecar)
    return load_fit(out, task)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, type=int, choices=TASKS)
    parser.add_argument('--mode', required=True, choices=tuple(STEPS))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--anchored', required=True, type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--previous-task0', type=Path)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fit(parser.parse_args())
