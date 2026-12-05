"""Evaluate locked full-TRAIN loss settings on the eight EMOTIC task prefixes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_classwise_gate_eval as classwise
from scripts.emotic import d9_cls_gate_eight_eval as source_eval
from scripts.emotic import d9_full_train_loss_eight_fit as fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_pca_width_eval import summarize_gate
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_swap import REPEATS, SEED, paired_donors
from scripts.emotic.evaluate_d9_relation import write_json


FIXED = 'fixed_anchor'
METHODS = (FIXED, *fit.METHODS)
ROSTER_FIELDS = classwise.ROSTER_FIELDS


def validation_identity(source, out, mode):
    paths = [out / 'val_metrics.json', out / 'val_swap_predictions.npz']
    for task in classwise.tasks(mode):
        paths.append(out / 'val_predictions' / f'task{task}.npz')
        for name in fit.METHODS:
            paths.extend(fit.fit_paths(out, task, name))
    # Include the experiment code and the evaluation, capture, and model helpers it uses.
    module_dir = Path(__file__).resolve().parent
    review_names = (
        Path(__file__).name, Path(fit.__file__).name, 'd9_literature_fusion_losses.py',
        'd9_classwise_gate_eval.py', 'd9_cls_gate_eight_eval.py', 'd9_cls_gate_eight_capture.py',
        'd9_full_train_gate_loss_fit.py', 'd9_pca_width_fit.py', 'd9_pca_width_eval.py',
        'd9_cls_gate_eight_model.py',
        'd9_cls_anchored_gate_model.py', 'd9_cls_anchor_eval.py',
        'd9_viewclip_swap.py', 'd9_direction_permutation.py',
    )
    review_paths = [module_dir / name for name in review_names]
    return dict(mode=mode, methods=list(METHODS),
                source_seal_sha256=sha256_file(source / 'validation_seal.json'),
                files={str(path.relative_to(out)): sha256_file(path) for path in paths},
                code_sha256={path.name: sha256_file(path) for path in sorted(review_paths)})


@torch.inference_mode()
def evaluate_heads(out, stage, head_tasks, donors, mode, source_sha):
    """Compute each gate from that original's complete roster, then replay borrowed gates."""
    head_scores = []
    swaps = {name: [] for name in fit.METHODS}
    diagnostics = []
    donor_rows = torch.from_numpy(donors)
    shared = ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights', 'pca_center', 'pca_basis')
    for task in head_tasks:
        reports = {name: read(fit.fit_paths(out, task, name)[1]) for name in fit.METHODS}
        first = reports['bce']
        shared_fields = ('images', 'people', 'full_roster_people', 'initial_gate_sha256')
        history_fields = ('fixed_logits_sha256', 'guard_pairs_sha256')
        for report in reports.values():
            identity = report['identity']
            if (identity['mode'], identity['source_seal_sha256'], identity['train_sha256']) != (
                    mode, source_sha, first['identity']['train_sha256']):
                raise ValueError(f'Task {task} fit does not match the common TRAIN and source seal')
            if (any(report[key] != first[key] for key in shared_fields)
                    or any(report['history'][key] != first['history'][key] for key in history_fields)):
                raise ValueError(f'Task {task} does not share counts, initialization, and fixed-order reference')
        gates = fit.load_models(out, task)
        baseline = gates['bce']
        fixed = AnchorGate('fixed', baseline.head_weights, baseline.head_biases).eval()
        task_stage = replace(stage, cls=stage.cls[:, task])
        prepared = fixed.prepare(task_stage)
        base_logits, _ = fixed.forward_prepared(prepared)
        torch.testing.assert_close(base_logits, prepared.reference, rtol=0, atol=1e-9)
        scores = {FIXED: base_logits.numpy()}
        details = {}
        for name in fit.METHODS:
            gate = gates[name]
            for key in shared:
                torch.testing.assert_close(getattr(gate, key), getattr(baseline, key), rtol=0, atol=0)
            for key in shared[:4]:
                torch.testing.assert_close(getattr(gate, key), getattr(fixed, key), rtol=0, atol=1e-12)
            logits, weights = gate.forward_prepared(prepared)
            scores[name] = logits.numpy()
            replay = classwise.complete_original_check(gate, task_stage, prepared, weights, logits)
            details[name] = dict(gate_summary=summarize_gate(weights), complete_original_replay=replay)
            borrowed_logits = []
            for donor in donor_rows:
                borrowed = weights.index_select(0, donor)
                current, _ = gate.forward_prepared(prepared, gate_override=borrowed)
                borrowed_logits.append(current.float().numpy())
            swaps[name].append(np.stack(borrowed_logits))
        head_scores.append(scores)
        diagnostics.append(dict(task=task, gates=details,
                                fit_identity={name: report['identity'] for name, report in reports.items()}))
        print(f'Gate and donor replay complete for Task {task}', flush=True)
    return head_scores, {name: np.concatenate(blocks, axis=-1) for name, blocks in swaps.items()}, diagnostics


def prefix_arrays(heads, final, stage, task):
    index = {person: row for row, person in enumerate(final.sample_ids)}
    rows = np.asarray([index[person] for person in stage.sample_ids])
    width = sum(TASK_SIZES[:task + 1])
    np.testing.assert_array_equal(final.targets[rows, :width].numpy(), stage.targets.numpy())
    np.testing.assert_array_equal(final.reliable[rows].numpy(), stage.reliable.numpy())
    np.testing.assert_array_equal(final.image_ids[final.inverse[rows].numpy()], stage.image_ids[stage.inverse.numpy()])
    arrays = {name: np.concatenate([head[name][rows] for head in heads[:task + 1]], axis=1)
              for name in METHODS}
    arrays.update(image_ids=stage.image_ids, sample_ids=stage.sample_ids, reliable=stage.reliable.numpy(),
                  inverse=stage.inverse.numpy(), labels=stage.targets.numpy())
    return arrays


def comparisons(stage, scores, swapped, draws):
    """Pair every arm and donor repeat on the same original-image bootstrap draws."""
    names = tuple(swapped)
    own = np.stack([scores[name].astype(np.float32) for name in METHODS])
    all_scores = np.concatenate((own, *swapped.values()), axis=0)
    targets, inverse = stage.targets.numpy(), stage.inverse.numpy()
    counts = np.bincount(inverse, minlength=len(stage.image_ids))
    if not (counts > 0).all():
        raise ValueError('Expected every original image to contain a scoring row')
    groups = np.split(np.argsort(inverse, kind='stable'), counts.cumsum()[:-1])
    losses = np.stack([per_image_bce(stage, torch.from_numpy(row)) for row in all_scores])
    point = {'mAP': batch_map(all_scores, targets), 'image_bce': losses.mean(axis=1)}
    contrasts = [(name, comparison) for name in names for comparison in ('fixed', 'bce', 'its_swap')
                 if name != 'bce' or comparison != 'bce']
    own_index = {name: i for i, name in enumerate(METHODS)}

    def split_values(values):
        return values[:len(own)], values[len(own):].reshape(len(names), REPEATS)

    def deltas(values):
        actual, copies = split_values(values)
        references = {'fixed': actual[0], 'bce': actual[own_index['bce']]}
        swap_means = dict(zip(names, copies.mean(axis=1)))
        return np.array([actual[own_index[name]] - (swap_means[name] if comparison == 'its_swap'
                                                   else references[comparison])
                         for name, comparison in contrasts])

    def draw(selection):
        rows = np.concatenate([groups[i] for i in selection])
        return deltas(batch_map(all_scores[:, rows], targets[rows])), deltas(losses[:, selection].mean(axis=1))

    # Limit nested CPU work while independently sorting logits for each paired draw.
    rng = np.random.default_rng(SEED)
    selections = [rng.integers(len(groups), size=len(groups)) for _ in range(draws)]
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ThreadPoolExecutor(max_workers=8) as threads:
            distribution = []
            for step, result in enumerate(threads.map(draw, selections), 1):
                distribution.append(result)
                if step == draws or step % 50 == 0:
                    print(f'Original-image bootstrap {step}/{draws}', flush=True)
    finally:
        torch.set_num_threads(previous_threads)

    swaps, paired = {name: {} for name in names}, {}
    for (metric, values), draws_by_contrast in zip(point.items(), np.asarray(distribution).transpose(1, 0, 2)):
        actual, copies = split_values(values)
        for name, repeated in zip(names, copies):
            current = actual[own_index[name]]
            swaps[name][metric] = dict(own=float(current), swapped_mean=float(repeated.mean()),
                                       own_minus_swapped_mean=float(current - repeated.mean()),
                                       swapped_each=repeated.tolist())
        interval = np.quantile(draws_by_contrast, [.025, .975], axis=0).T
        paired[metric] = {f'{name}_minus_{comparison}': dict(delta=float(delta), interval_95=bounds.tolist())
                          for (name, comparison), delta, bounds in zip(contrasts, deltas(values), interval)}
    return dict(swaps=swaps, comparisons=paired, paired_bootstrap_draws=draws, paired_bootstrap_seed=SEED)


@torch.inference_mode()
def evaluate(source, out, mode, split, validation_sha):
    source_lock = source / 'validation_seal.json'
    source_sha = sha256_file(source_lock)
    hashed = read(source_lock)['files']
    if split == 'val':
        for name in ('val.npz', 'val.json'):
            require_digest(source / name, hashed[name])
    smoke = mode == 'smoke'
    block, final = source_eval.read_capture(source, split, max(source_eval.TASKS), smoke,
                                           source_sha if split == 'test' else None)
    if smoke:
        native, _ = source_eval.capture.read_native(split, 0)
        _, final = source_eval.select_stage(block, native, split, smoke=True)
    tasks = classwise.tasks(mode)
    assignments, _, movable = paired_donors(final)
    heads, swapped, diagnostics = evaluate_heads(out, final, tasks, assignments[1:], mode, source_sha)
    stages = []
    for task in tasks:
        native, native_identity = source_eval.capture.read_native(split, task)
        for key in ('source', 'source_path', 'config_sha256', 'roles_sha256'):
            if native_identity[key] != block.identity[key]:
                raise ValueError(f'Task {task} native scores and final CLS differ in {key}')
        _, stage = source_eval.select_stage(block, native, split, smoke)
        arrays = prefix_arrays(heads, final, stage, task)
        prediction = f'{split}_predictions/task{task}.npz'
        if split == 'val':
            require_digest(source / prediction, hashed[prediction])
        with np.load(source / prediction, allow_pickle=False) as archived:
            parity = classwise.compare_history(arrays, archived, mode)
        summaries = {name: classwise.metrics(stage, arrays[name]) for name in METHODS}
        save_npz(out / prediction, **arrays)
        stages.append(dict(task=task, images=len(stage.image_ids), people=len(stage.sample_ids),
                           roster_people=len(stage.roster_ids), prefix_width=stage.targets.shape[1], metrics=summaries,
                           historical_max_abs_error=parity, prediction_sha256=sha256_file(out / prediction)))
        print(split, task, {name: round(row['mAP'], 4) for name, row in summaries.items()}, flush=True)
    np.testing.assert_array_equal(final.sample_ids, stage.sample_ids)
    np.testing.assert_array_equal(final.image_ids, stage.image_ids)
    report = comparisons(stage, arrays, swapped, 12 if smoke else 400)
    for name, results in report['swaps'].items():
        for metric, row in results.items():
            np.testing.assert_allclose(row['own'], stages[-1]['metrics'][name][metric], rtol=0, atol=1e-8)
    swap_file = out / f'{split}_swap_predictions.npz'
    save_npz(swap_file, **{field: arrays[field] for field in ROSTER_FIELDS}, **swapped)
    aggregate = {name: dict(final_mAP=stages[-1]['metrics'][name]['mAP'],
                            average_mAP=float(np.mean([row['metrics'][name]['mAP'] for row in stages])))
                 for name in METHODS}
    write_json(out / f'{split}_metrics.json',
               dict(split=split, mode=mode, stages=stages, aggregate=aggregate, heads=diagnostics,
                    source_seal_sha256=source_sha, validation_seal_sha256=validation_sha,
                    cls_capture_identity=block.identity, swaps_repeats=REPEATS, movable_images=movable,
                    swap_predictions_sha256=sha256_file(swap_file), **report))


def run(source, out, mode, split):
    seal = out / 'validation_seal.json'
    validation_sha = None
    if split == 'test' or seal.exists():
        if not seal.is_file():
            raise ValueError('Complete and seal Validation before loading the Test cohort')
        if read(seal) != validation_identity(source, out, mode):
            raise ValueError('Validation artifacts, implementation, or source differ from the lock')
        if split == 'val':
            print(f'{mode} Validation already sealed', flush=True)
            return
        validation_sha = sha256_file(seal)
    evaluate(source, out, mode, split, validation_sha)
    if split == 'val':
        write_json(seal, validation_identity(source, out, mode))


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
