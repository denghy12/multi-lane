"""Evaluate Task 0 CLS loss variants and lock both configuration families on Validation."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_classwise_gate_eval as classwise
from scripts.emotic import d9_cls_gate_eight_eval as source_eval
from scripts.emotic import d9_full_train_gate_loss_fit as fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_cls_anchored_gate_eval import FORMAL_COUNTS
from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_pca_width_eval import summarize_gate
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_swap import REPEATS, SEED, paired_donors
from scripts.emotic.evaluate_d9_relation import write_json


TASK = 0
FIXED = 'fixed_anchor'
COMMON = ('bce', 'balanced_bce')
FAMILIES = {'asl': ('asl2', 'asl4'), 'guard': ('guard01', 'guard03')}
METHODS = ('bce', 'asl2', 'asl4', 'balanced_bce', 'guard01', 'guard03')
ROSTER_FIELDS = classwise.ROSTER_FIELDS


def select_configurations(metrics):
    """Select on Validation mAP, then BCE, then less aggressive hyperparameters."""
    return {
        family: min(enumerate(candidates),
                    key=lambda item: (-metrics[item[1]]['mAP'], metrics[item[1]]['image_bce'], item[0]))[1]
        for family, candidates in FAMILIES.items()
    }


def fingerprint(source, out, mode, selection):
    files = [f'val_predictions/task{TASK}.npz', 'val_swap_predictions.npz', 'val_metrics.json']
    files.extend(str(path.relative_to(out)) for name in METHODS for path in fit.fit_paths(out, name))
    modules = (__file__, fit.__file__, classwise.__file__, source_eval.__file__)
    return dict(mode=mode, selection=selection,
                source_seal_sha256=sha256_file(source / 'validation_seal.json'),
                code_sha256={Path(path).name: sha256_file(Path(path)) for path in modules},
                files={name: sha256_file(out / name) for name in files})


def load_selection(source, out, mode):
    lock_path = out / 'validation_seal.json'
    if not lock_path.is_file():
        raise ValueError('Complete and seal Validation before loading the Test cohort')
    lock = read(lock_path)
    report = read(out / 'val_metrics.json')
    selection = select_configurations(report['stages'][0]['metrics'])
    if selection != report['selection'] or lock != fingerprint(source, out, mode, selection):
        raise ValueError('Validation selection, implementation, or inputs differ from their lock')
    return selection, sha256_file(lock_path)


def load_stage(source, split, mode, source_lock):
    smoke = mode == 'smoke'
    if split == 'val':
        sealed = read(source_lock)['files']
        for name in ('val.npz', 'val.json'):
            require_digest(source / name, sealed[name])
    block, _ = source_eval.read_capture(source, split, max(source_eval.TASKS), smoke,
                                        sha256_file(source_lock) if split == 'test' else None)
    native, native_identity = source_eval.capture.read_native(split, TASK)
    _, stage = source_eval.select_stage(block, native, split, smoke)
    if not smoke and (len(stage.image_ids), len(stage.sample_ids)) != FORMAL_COUNTS[split]:
        raise ValueError(f'Unexpected Task 0 original/person counts for {split}')
    for key in ('source', 'source_path', 'config_sha256', 'roles_sha256'):
        if native_identity[key] != block.identity[key]:
            raise ValueError(f'Task 0 native scores and final CLS differ in {key}')
    return replace(stage, cls=stage.cls[:, TASK]), block.identity, native_identity


def evaluate_gates(out, stage, methods, donors):
    gates = fit.load_models(out, names=methods)
    baseline = gates['bce']
    fixed = AnchorGate('fixed', baseline.head_weights, baseline.head_biases).eval()
    prepared = fixed.prepare(stage)
    base_logits, _ = fixed.forward_prepared(prepared)
    torch.testing.assert_close(base_logits, prepared.reference, rtol=0, atol=1e-9)
    scores = {FIXED: base_logits.numpy()}
    swapped, diagnostics = {}, {}

    frozen = ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights', 'pca_center', 'pca_basis')
    for name in methods:
        gate = gates[name]
        for key in frozen:
            torch.testing.assert_close(getattr(gate, key), getattr(baseline, key), rtol=0, atol=0)
        logits, weights = gate.forward_prepared(prepared)
        scores[name] = logits.numpy()
        replay = classwise.complete_original_check(gate, stage, prepared, weights, logits)
        diagnostics[name] = dict(gate_summary=summarize_gate(weights), complete_original_replay=replay)
        donor_logits = []
        for donor in donors:
            borrowed = weights.index_select(0, torch.from_numpy(donor))
            donor_score, _ = gate.forward_prepared(prepared, gate_override=borrowed)
            donor_logits.append(donor_score.float().numpy())
        swapped[name] = np.stack(donor_logits)
    return scores, swapped, diagnostics


def comparisons(stage, scores, swapped, draws):
    """Compute original-image paired contrasts, holding donor assignments together."""
    names = tuple(swapped)
    own = np.stack([value.astype(np.float32) for value in scores.values()])
    all_scores = np.concatenate((own, *swapped.values()), axis=0)
    targets, inverse = stage.targets.numpy(), stage.inverse.numpy()
    counts = np.bincount(inverse, minlength=len(stage.image_ids))
    if not (counts > 0).all():
        raise ValueError('Expected every original image to contain a scoring row')
    groups = np.split(np.argsort(inverse, kind='stable'), counts.cumsum()[:-1])
    losses = np.stack([per_image_bce(stage, torch.from_numpy(row)) for row in all_scores])
    by_metric = {'mAP': batch_map(all_scores, targets), 'image_bce': losses.mean(axis=1)}

    contrast_names = [f'{name}_minus_{comparison}' for name in names
                      for comparison in ('fixed', 'bce', 'its_swap')
                      if name != 'bce' or comparison != 'bce']

    def split_values(values):
        return values[:len(own)], values[len(own):].reshape(len(names), REPEATS)

    def deltas(values):
        actual, copy = split_values(values)
        changes = []
        for i, swapped_mean in enumerate(copy.mean(axis=1), 1):
            changes.append(actual[i] - actual[0])
            if names[i - 1] != 'bce':
                changes.append(actual[i] - actual[1])
            changes.append(actual[i] - swapped_mean)
        return np.array(changes)

    rng = np.random.default_rng(SEED)
    distributions = {metric: [] for metric in by_metric}
    for _ in range(draws):
        selection = rng.integers(len(groups), size=len(groups))
        rows = np.concatenate([groups[i] for i in selection])
        distributions['mAP'].append(deltas(batch_map(all_scores[:, rows], targets[rows])))
        distributions['image_bce'].append(deltas(losses[:, selection].mean(axis=1)))

    swaps, paired = {name: {} for name in names}, {}
    for metric, values in by_metric.items():
        actual, copy = split_values(values)
        for i, name in enumerate(names):
            swaps[name][metric] = dict(own=float(actual[i + 1]), swapped_mean=float(copy[i].mean()),
                                       own_minus_swapped_mean=float(actual[i + 1] - copy[i].mean()),
                                       swapped_each=copy[i].tolist())
        interval = np.quantile(distributions[metric], [.025, .975], axis=0).T
        paired[metric] = {name: dict(delta=float(delta), interval_95=bounds.tolist())
                          for name, delta, bounds in zip(contrast_names, deltas(values), interval)}
    return dict(swaps=swaps, comparisons=paired, paired_bootstrap_draws=draws, paired_bootstrap_seed=SEED)


@torch.inference_mode()
def run(source, out, mode, split):
    source_lock = source / 'validation_seal.json'
    lock_path = out / 'validation_seal.json'
    validation_sha = None
    if split == 'val':
        if lock_path.is_file():
            load_selection(source, out, mode)
            print('Task 0 Validation already sealed', flush=True)
            return
        methods = METHODS
    else:
        selection, validation_sha = load_selection(source, out, mode)
        methods = (*COMMON, *selection.values())

    stage, capture_identity, native_identity = load_stage(source, split, mode, source_lock)
    assignments, _, movable = paired_donors(stage)
    scores, swapped, details = evaluate_gates(out, stage, methods, assignments[1:])
    metadata = dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids,
                    reliable=stage.reliable.numpy(), inverse=stage.inverse.numpy(), labels=stage.targets.numpy())
    prediction = f'{split}_predictions/task{TASK}.npz'
    if split == 'val':
        require_digest(source / prediction, read(source_lock)['files'][prediction])
    with np.load(source / prediction, allow_pickle=False) as old:
        parity = classwise.compare_history({**metadata, **scores}, old, mode)
    metrics = {name: classwise.metrics(stage, values) for name, values in scores.items()}
    if split == 'val':
        selection = select_configurations(metrics)

    report = comparisons(stage, scores, swapped, 12 if mode == 'smoke' else 400)
    for name, details_by_metric in report['swaps'].items():
        for metric, summary in details_by_metric.items():
            np.testing.assert_allclose(summary['own'], metrics[name][metric], rtol=0, atol=1e-8)

    save_npz(out / prediction, **metadata, **scores)
    swap_prediction = out / f'{split}_swap_predictions.npz'
    save_npz(swap_prediction, **metadata, **swapped)
    current = dict(task=TASK, images=len(stage.image_ids), people=len(stage.sample_ids),
                   roster_people=len(stage.roster_ids), prefix_width=stage.targets.shape[1],
                   metrics=metrics, historical_max_abs_error=parity,
                   prediction_sha256=sha256_file(out / prediction))
    aggregate = {name: dict(final_mAP=row['mAP'], average_mAP=row['mAP']) for name, row in metrics.items()}
    write_json(out / f'{split}_metrics.json',
               dict(mode=mode, split=split, selection=selection, stages=[current],
                    aggregate=aggregate, heads=[dict(task=TASK, gates=details)],
                    source_seal_sha256=sha256_file(source_lock), validation_seal_sha256=validation_sha,
                    cls_capture_identity=capture_identity, native_task0_identity=native_identity,
                    swaps_repeats=REPEATS, movable_images=movable,
                    swap_predictions_sha256=sha256_file(swap_prediction), **report))
    if split == 'val':
        write_json(lock_path, fingerprint(source, out, mode, selection))
    print(split, {name: round(row['mAP'], 4) for name, row in metrics.items()}, flush=True)
    print(f'{split} locked configurations {selection}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.source, args.out, args.mode, args.split)
