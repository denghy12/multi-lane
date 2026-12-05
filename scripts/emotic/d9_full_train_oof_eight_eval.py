"""Evaluate all eight frozen stage-two exposure arms on the same official cohorts."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_full_train_oof_eight_capture as capture
from scripts.emotic import d9_full_train_oof_eight_fit as fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_full_train_oof_eval import (
    ARMS, FIXED, OWN, bootstrap, cohort_metadata, match_cohort, predict, verified_metrics,
)
from scripts.emotic.d9_full_train_oof_fit import frame_drift, prepare_for_model
from scripts.emotic.d9_full_train_oof_partition import FOLDS
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_swap import REPEATS, paired_donors
from scripts.emotic.evaluate_d9_relation import write_json


TASKS = tuple(range(len(TASK_SIZES)))
LAST = TASKS[-1]
LIMITS = np.r_[0, np.cumsum(TASK_SIZES)]


def validation_identity(args):
    paths = [args.out / 'folds.json', args.out / 'val_metrics.json', args.out / 'val_swap_predictions.npz']
    for task in TASKS:
        paths.extend(fit.fit_paths(args.out, task))
        paths.append(args.out / 'val_predictions' / f'task{task}.npz')
    for fold in range(FOLDS):
        paths.extend(capture.capture_paths(args.out, fold, 'val'))
        for task in TASKS[1:]:
            paths.extend(capture.capture_paths(args.out, fold, 'train', task))
    modules = (Path(__file__), Path(capture.__file__), Path(fit.__file__))
    return dict(mode=args.mode, source_seal_sha256=sha256_file(args.source / 'validation_seal.json'),
                anchor_seal_sha256=sha256_file(args.anchored / 'validation_seal.json'),
                prior_task0_seal_sha256=sha256_file(args.previous_task0 / 'validation_seal.json'),
                files={str(path.relative_to(args.out)): sha256_file(path) for path in paths},
                code_sha256={path.name: sha256_file(path) for path in modules})


def lane(stage, task):
    first, last = LIMITS[task:task + 2]
    return replace(stage, cls=stage.cls[:, task], targets=stage.targets[:, first:last],
                   branch_logits=stage.branch_logits[:, first:last])


def full_heads(block):
    state = eight.checkpoint_state(block.identity)
    return [eight.head_rows(state, task) for task in TASKS]


def evaluate_endpoint(stage, heads, fits, donors, production=False, production_frames=None):
    head_scores, head_replays, frames, geometry = [], [], [], []
    borrowed = {name: [] for name in ARMS}
    for task in TASKS:
        gates, metadata = fits[task]
        current = lane(stage, task)
        if production:
            for buf, native in zip(('head_weights', 'head_biases'), heads[task]):
                torch.testing.assert_close(getattr(gates['full_seen'], buf), native.double(), rtol=0, atol=0)
        scores, shuffled, checks = predict(current, heads[task], gates, metadata['train_mean_gates'], donors,
                                           production=production)
        head_scores.append(scores)
        head_replays.append(checks)
        for name in ARMS:
            borrowed[name].append(shuffled[name])
        model = gates['full_seen']
        prepared = prepare_for_model(current, model, heads[task])
        if production:
            frames.append(prepared)
        else:
            geometry.append(frame_drift(production_frames[task], prepared, model.pca_basis, model.pca_center))
    return head_scores, {name: np.concatenate(rows, axis=-1) for name, rows in borrowed.items()}, head_replays, frames, geometry


def prefix_scores(head_scores, terminal, stage, task):
    rows_by_id = {person: row for row, person in enumerate(terminal.sample_ids)}
    rows = np.asarray([rows_by_id[person] for person in stage.sample_ids])
    np.testing.assert_array_equal(terminal.targets[rows, :LIMITS[task + 1]].numpy(), stage.targets.numpy())
    np.testing.assert_array_equal(terminal.reliable[rows].numpy(), stage.reliable.numpy())
    np.testing.assert_array_equal(terminal.image_ids[terminal.inverse[rows].numpy()],
                                  stage.image_ids[stage.inverse.numpy()])
    return {name: np.concatenate([head[name][rows] for head in head_scores[:task + 1]], axis=1) for name in OWN}


def historical_replay(args, scores, stage, task):
    name = f'{args.split}_predictions/task{task}.npz'
    # The historical eight-task smoke has a different coverage protocol for
    # archived BCE. For smoke only, fixed comes from matching cached endpoint.
    if args.mode == 'smoke':
        path = args.source / name
        if args.split == 'val':
            sealed = read(args.source / 'validation_seal.json')['files']
            require_digest(path, sealed[name])
        with np.load(path, allow_pickle=False) as old:
            for key, values in cohort_metadata(stage).items():
                np.testing.assert_array_equal(old[key], values)
            error = float(np.max(np.abs(old['fixed_anchor'] - scores[FIXED])))
        np.testing.assert_allclose(error, 0, atol=1e-9, rtol=0)
        return dict(fixed_anchor=error)

    history = read(args.baseline / f'{args.split}_metrics.json')['stages'][task]
    path = args.baseline / name
    require_digest(path, history['prediction_sha256'])
    with np.load(path, allow_pickle=False) as old:
        for key, values in cohort_metadata(stage).items():
            np.testing.assert_array_equal(old[key], values)
        errors = {name: float(np.max(np.abs(old[key] - scores[name])))
                  for name, key in ((FIXED, 'fixed_anchor'), ('full_seen', 'bce'))}
    np.testing.assert_allclose(errors[FIXED], 0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(errors['full_seen'], 0, atol=1e-8, rtol=0)
    return errors


def aggregate(stages):
    return {key: dict(final_mAP=stages[-1]['metrics'][key]['mAP'],
                      average_mAP=float(np.mean([stage['metrics'][key]['mAP'] for stage in stages])),
                      final_image_bce=stages[-1]['metrics'][key]['image_bce'])
            for key in OWN}


def source_for_split(args):
    from scripts.emotic.d9_cls_gate_eight_capture import read_native

    seal = args.source / 'validation_seal.json'
    if args.split == 'val':
        signed = read(seal)['files']
        for name in ('val.npz', 'val.json'):
            require_digest(args.source / name, signed[name])
    block, stage = eight.read_capture(args.source, args.split, LAST, args.mode == 'smoke',
                                      sha256_file(seal) if args.split == 'test' else None)
    stages = []
    for task in TASKS:
        native, _ = read_native(args.split, task)
        _, current = eight.select_stage(block, native, args.split, args.mode == 'smoke')
        stages.append(current)
    match_cohort(stage, stages[-1])
    return block, stage, stages


@torch.inference_mode()
def evaluate(args):
    block, final, stages = source_for_split(args)
    donor_rows, _, movable = paired_donors(final)
    donors = torch.from_numpy(donor_rows[1:])
    fits = [fit.load_fit(args.out, task) for task in TASKS]
    all_scores, shuffled, rehearse, frames, _ = evaluate_endpoint(final, full_heads(block), fits, donors,
                                                                  production=True)
    production, per_stage = [], []
    for task, stage in enumerate(stages):
        own = prefix_scores(all_scores, final, stage, task)
        results, _ = verified_metrics(stage, own, {})
        archived = historical_replay(args, own, stage, task)
        production.append(dict(task=task, images=len(stage.image_ids), people=len(stage.sample_ids),
                               roster_people=len(stage.roster_ids), prefix_width=int(LIMITS[task + 1]),
                               metrics=results, archived_logit_max_abs_error=archived, gate_checks=rehearse[task]))
        per_stage.append(own)
        print(args.split, task, {name: round(results[name]['mAP'], 4) for name in OWN}, flush=True)
    repeats = 12 if args.mode == 'smoke' else 400
    final_own = per_stage[-1]
    _, swaps = verified_metrics(final, final_own, shuffled)
    contrasts = bootstrap(final, final_own, shuffled, repeats)

    fold_reports, fold_predictions = [], [dict() for _ in TASKS]
    for fold in range(FOLDS):
        _, fold_stage, heads = capture.load_capture(args.out, fold, args.split)
        match_cohort(final, fold_stage)
        output, predictions, _, _, geometry = evaluate_endpoint(fold_stage, heads, fits, donors,
                                                                  production_frames=frames)
        rows = []
        for task, stage in enumerate(stages):
            own = prefix_scores(output, fold_stage, stage, task)
            results, _ = verified_metrics(stage, own, {})
            rows.append(dict(task=task, metrics=results))
            fold_predictions[task].update({f'fold{fold}_{name}': value for name, value in own.items()})
        _, swap_own = verified_metrics(final, own, predictions)
        fold_reports.append(dict(fold=fold, aggregate=aggregate(rows), stages=rows, swaps=swap_own,
                                 frame_drift=geometry))
        print(args.split, 'fold', fold, {name: round(rows[-1]['metrics'][name]['mAP'], 4) for name in OWN}, flush=True)
    for task in TASKS:
        path = args.out / f'{args.split}_predictions/task{task}.npz'
        save_npz(path, **cohort_metadata(stages[task]), **per_stage[task], **fold_predictions[task])
        production[task]['prediction_sha256'] = sha256_file(path)
    swap_path = args.out / f'{args.split}_swap_predictions.npz'
    save_npz(swap_path, **cohort_metadata(final), **shuffled)
    return dict(split=args.split, mode=args.mode, stages=production, aggregate=aggregate(production),
                folds=fold_reports, swaps=swaps, comparisons=contrasts, bootstrap_draws=repeats,
                swap_repeats=REPEATS, swapped_images=int(movable), swap_predictions_sha256=sha256_file(swap_path))


def run(args):
    seal = args.out / 'validation_seal.json'
    if args.split == 'test' or seal.exists():
        if read(seal) != validation_identity(args):
            raise ValueError('Validation seal differs from the signed cohorts, fits, or code')
        if args.split == 'val':
            print('Validation already sealed', flush=True)
            return
    result = evaluate(args)
    if args.split == 'test':
        result['validation_seal_sha256'] = sha256_file(seal)
    write_json(args.out / f'{args.split}_metrics.json', result)
    if args.split == 'val':
        write_json(seal, validation_identity(args))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--anchored', type=Path, required=True)
    parser.add_argument('--previous-task0', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(parser.parse_args())
