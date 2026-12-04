"""Evaluate whole-image CLS gates trained with BCE or BCE plus class-wise ranking."""
import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES, average_precision
from scripts.emotic import d9_classwise_gate_fit as fit
from scripts.emotic import d9_cls_gate_eight_eval as source_eval
from scripts.emotic import d9_pca_width_eval as width_eval
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_swap import REPEATS, SEED, paired_donors
from scripts.emotic.evaluate_d9_relation import write_json


METHODS = ('fixed_anchor', 'bce', 'rank')
ADAPTIVE = METHODS[1:]
ROSTER_FIELDS = ('sample_ids', 'image_ids', 'inverse', 'reliable', 'labels')
CONTRASTS = ('rank_minus_fixed', 'rank_minus_bce', 'rank_minus_its_swap',
             'bce_minus_fixed', 'bce_minus_its_swap')


def tasks(mode):
    return (0,) if mode == 'smoke' else tuple(source_eval.TASKS)


def validation_identity(source, out, mode):
    files = ['val_metrics.json', 'val_swap_predictions.npz']
    for task in tasks(mode):
        files.extend((f'fit/task{task}.pt', f'fit/task{task}.json', f'val_predictions/task{task}.npz'))
    modules = (__file__, fit.__file__, source_eval.__file__)
    return dict(mode=mode, source_seal_sha256=sha256_file(source / 'validation_seal.json'),
                code_sha256={Path(p).name: sha256_file(Path(p)) for p in modules},
                files={name: sha256_file(out / name) for name in files})


@torch.inference_mode()
def complete_original_check(gate, stage, prepared, weights, logits):
    """Replay a few original images independently, supplying all persons and no labels."""
    counts = stage.counts
    scored_counts = torch.bincount(stage.inverse, minlength=len(counts)).numpy()
    selected = {0, len(counts) - 1, int(counts.argmax()), int((counts - scored_counts).argmax())}
    max_weight_error, max_logit_error = 0., 0.
    for image in sorted(selected):
        begin = int(counts[:image].sum())
        end = begin + counts[image]
        scored = stage.inverse == image
        cls, reliable = stage.cls[begin:end], stage.roster_reliable[begin:end]
        scores = stage.score_rows[scored] - begin
        single = SimpleNamespace(cls=cls, roster_reliable=reliable,
                                 roster_inverse=torch.zeros(len(cls), dtype=torch.long),
                                 score_rows=scores, inverse=torch.zeros(len(scores), dtype=torch.long),
                                 image_ids=stage.image_ids[image:image + 1])
        current = gate.prepare(single)
        raw = cls.double()
        face = raw[reliable, 2]
        face_mean = face.mean(0) if len(face) else torch.zeros_like(raw[0, 2])
        pooled = torch.stack((raw[:, 0].mean(0), raw[:, 1].mean(0), face_mean))
        torch.testing.assert_close(current.image_means[0], pooled, rtol=0, atol=1e-12)
        torch.testing.assert_close(current.image_means[0], prepared.image_means[image], rtol=0, atol=1e-12)
        actual, actual_weights = gate.forward_prepared(current)
        torch.testing.assert_close(actual, logits[scored], rtol=0, atol=1e-9)
        torch.testing.assert_close(actual_weights[0], weights[image], rtol=0, atol=1e-10)
        max_weight_error = max(max_weight_error, float((actual_weights[0] - weights[image]).abs().max()))
        max_logit_error = max(max_logit_error, float((actual - logits[scored]).abs().max()))
    return dict(originals_checked=len(selected), visible_people_checked=int(counts[list(selected)].sum()),
                non_scored_people_checked=int((counts - scored_counts)[list(selected)].sum()),
                max_abs_weight_error=max_weight_error, max_abs_logit_error=max_logit_error)


@torch.inference_mode()
def evaluate_heads(out, stage, head_tasks, donors):
    """Every weight is computed from the active CLS roster, then swapped in memory."""
    heads, swapped, details = [], {name: [] for name in ADAPTIVE}, []
    for task in head_tasks:
        models = fit.load_models(out, task)
        bce_gate = models['bce']
        fixed = AnchorGate('fixed', bce_gate.head_weights, bce_gate.head_biases).eval()
        task_stage = replace(stage, cls=stage.cls[:, task])
        prepared = fixed.prepare(task_stage)
        logits, _ = fixed.forward_prepared(prepared)
        torch.testing.assert_close(logits, prepared.reference, rtol=0, atol=1e-9)
        scores, diagnostics = {'fixed_anchor': logits.numpy()}, {}
        for name in ADAPTIVE:
            gate = models[name]
            for parameter in ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights'):
                torch.testing.assert_close(getattr(gate, parameter), getattr(fixed, parameter), rtol=0, atol=1e-12)
            current, weights = gate.forward_prepared(prepared)
            scores[name] = current.numpy()
            gate_summary = width_eval.summarize_gate(weights)
            replay = complete_original_check(gate, task_stage, prepared, weights, current)
            diagnostics[name] = dict(gate_summary=gate_summary, complete_original_replay=replay)
            values = []
            for donor in donors:
                borrowed = weights.index_select(0, torch.from_numpy(donor))
                borrowed_logits, _ = gate.forward_prepared(prepared, gate_override=borrowed)
                values.append(borrowed_logits.float().numpy())
            swapped[name].append(np.stack(values))
        heads.append(scores)
        details.append(dict(task=task, gates=diagnostics))
    return heads, {name: np.concatenate(swapped[name], axis=-1) for name in ADAPTIVE}, details


def prefix_arrays(heads, final, stage, task):
    index = {person: row for row, person in enumerate(final.sample_ids)}
    rows = np.asarray([index[p] for p in stage.sample_ids])
    width = sum(TASK_SIZES[:task + 1])
    np.testing.assert_array_equal(final.targets[rows, :width].numpy(), stage.targets.numpy())
    np.testing.assert_array_equal(final.reliable[rows].numpy(), stage.reliable.numpy())
    arrays = {name: np.concatenate([head[name][rows] for head in heads[:task + 1]], axis=1)
              for name in METHODS}
    arrays.update(image_ids=stage.image_ids, sample_ids=stage.sample_ids, reliable=stage.reliable.numpy(),
                  inverse=stage.inverse.numpy(), labels=stage.targets.numpy())
    return arrays


def compare_history(arrays, old, mode):
    for field in ROSTER_FIELDS:
        np.testing.assert_array_equal(arrays[field], old[field])
    parity = {}
    comparisons = [('fixed_anchor', 'fixed_anchor', 1e-9)]
    if mode == 'formal':
        comparisons.append(('bce', 'image_channel', 1e-6))
    for method, archive_name, tolerance in comparisons:
        current, archived = arrays[method], old[archive_name]
        np.testing.assert_allclose(current, archived, atol=tolerance, rtol=0)
        parity[method] = float(np.abs(current - archived).max())
    return parity


def metrics(stage, logits):
    result = source_eval.prefix_metrics(stage, torch.from_numpy(logits))
    # Recompute per-class AP with the scalar metric, independently of packed mAP.
    scores = torch.from_numpy(logits).float().sigmoid().numpy()
    scalar = [100. * average_precision(p, y) for p, y in zip(scores.T, stage.targets.numpy().T)]
    np.testing.assert_allclose(scalar, list(result['class_AP'].values()), atol=1e-8, rtol=0)
    np.testing.assert_allclose(np.mean(scalar), result['mAP'], atol=1e-8, rtol=0)
    return result


def deltas(values):
    fixed, bce, rank = values[:3]
    bce_swap = values[3:3 + REPEATS].mean(axis=0)
    rank_swap = values[3 + REPEATS:].mean(axis=0)
    return np.asarray((rank - fixed, rank - bce, rank - rank_swap, bce - fixed, bce - bce_swap))


def final_comparisons(stage, arrays, swapped, draws):
    # Bootstrap each recipient original as a unit so people in the same image move together.
    original = np.stack([arrays[name].astype(np.float32) for name in METHODS])
    all_logits = np.concatenate([original, *(swapped[name] for name in ADAPTIVE)], axis=0)
    targets, inverse = arrays['labels'], arrays['inverse']
    counts = np.bincount(inverse)
    grouped = np.split(np.argsort(inverse, kind='stable'), np.cumsum(counts)[:-1])
    ap = batch_map(all_logits, targets)
    loss = np.stack([per_image_bce(stage, torch.from_numpy(x)) for x in all_logits])
    bce = loss.mean(axis=1)
    scores = {'mAP': ap, 'image_bce': bce}
    summary = {name: {} for name in ADAPTIVE}
    for i, name in enumerate(ADAPTIVE, 1):
        start = 3 + (i - 1) * REPEATS
        for key, vec in scores.items():
            swaps = vec[start:start + REPEATS]
            summary[name][key] = dict(own=float(vec[i]), swapped_mean=float(swaps.mean()),
                                      own_minus_swapped_mean=float(vec[i] - swaps.mean()),
                                      swapped_each=swaps.tolist())
    rng = np.random.default_rng(SEED)
    changes = {key: [] for key in scores}
    for _ in range(draws):
        sampled = rng.integers(len(counts), size=len(counts))
        rows = np.concatenate([grouped[i] for i in sampled])
        changes['mAP'].append(deltas(batch_map(all_logits[:, rows], targets[rows])))
        changes['image_bce'].append(deltas(loss[:, sampled].mean(axis=1)))
    comparisons = {}
    for key, vec in scores.items():
        observed, interval = deltas(vec), np.quantile(changes[key], [.025, .975], axis=0).T
        comparisons[key] = {name: dict(delta=float(point), interval_95=ci.tolist())
                            for name, point, ci in zip(CONTRASTS, observed, interval)}
    return dict(swaps=summary, paired_bootstrap_draws=draws, paired_bootstrap_seed=SEED,
                comparisons=comparisons)


@torch.inference_mode()
def evaluate(source, out, mode, split):
    source_lock = source / 'validation_seal.json'
    hashed = read(source_lock)['files']
    if split == 'val':
        require_digest(source / 'val.npz', hashed['val.npz'])
        require_digest(source / 'val.json', hashed['val.json'])
    smoke = mode == 'smoke'
    capture_task = max(source_eval.TASKS)
    block, final = source_eval.read_capture(source, split, capture_task, smoke,
                                           sha256_file(source_lock) if split == 'test' else None)
    selected = tasks(mode)
    if smoke:
        native, _ = source_eval.capture.read_native(split, 0)
        _, final = source_eval.select_stage(block, native, split, smoke=True)
    donors, _, movable = paired_donors(final)
    heads, swapped, details = evaluate_heads(out, final, selected, donors[1:])
    stages = []
    for task in selected:
        native, _ = source_eval.capture.read_native(split, task)
        _, stage = source_eval.select_stage(block, native, split, smoke)
        arrays = prefix_arrays(heads, final, stage, task)
        predictions = f'{split}_predictions/task{task}.npz'
        if split == 'val':
            require_digest(source / predictions, hashed[predictions])
        with np.load(source / predictions, allow_pickle=False) as old:
            parity = compare_history(arrays, old, mode)
        summary = {name: metrics(stage, arrays[name]) for name in METHODS}
        save_npz(out / predictions, **arrays)
        stages.append(dict(task=task, images=len(stage.image_ids), people=len(stage.sample_ids),
                           roster_people=len(stage.cls), prefix_width=stage.targets.shape[1], metrics=summary,
                           historical_max_abs_error=parity, prediction_sha256=sha256_file(out / predictions)))
        print(split, task, {k: round(v['mAP'], 4) for k, v in summary.items()}, flush=True)
    np.testing.assert_array_equal(final.sample_ids, stage.sample_ids)
    np.testing.assert_array_equal(final.image_ids, stage.image_ids)
    draws = 12 if smoke else 400
    contrasts = final_comparisons(stage, arrays, swapped, draws)
    for name, results in contrasts['swaps'].items():
        for key, row in results.items():
            np.testing.assert_allclose(row['own'], stages[-1]['metrics'][name][key], atol=1e-8, rtol=0)
    swap_file = out / f'{split}_swap_predictions.npz'
    save_npz(swap_file, **{field: arrays[field] for field in ROSTER_FIELDS}, **swapped)
    aggregate = {name: dict(final_mAP=stages[-1]['metrics'][name]['mAP'],
                            average_mAP=float(np.mean([row['metrics'][name]['mAP'] for row in stages])))
                 for name in METHODS}
    write_json(out / f'{split}_metrics.json',
               dict(split=split, mode=mode, stages=stages, aggregate=aggregate, heads=details,
                    swaps_repeats=REPEATS, movable_images=movable,
                    swap_predictions_sha256=sha256_file(swap_file), **contrasts))
    print(split, 'final contrasts', contrasts['comparisons'], flush=True)


def run(source, out, mode, split):
    seal = out / 'validation_seal.json'
    if split == 'test' or seal.exists():
        if not seal.is_file():
            raise ValueError('Complete Validation before Test')
        if read(seal) != validation_identity(source, out, mode):
            raise ValueError('Validation artifacts, implementation, or source disagree with the lock')
        if split == 'val':
            return
    evaluate(source, out, mode, split)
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
