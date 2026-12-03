"""Evaluate frozen CLS gates with different PCA input widths on all eight cumulative prefixes."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_cls_gate_eight_eval as prior
from scripts.emotic import d9_pca_width_fit as fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json


METHODS = ('fixed_anchor', 'pca32', 'pca128', 'pca512')
TASKS = range(len(TASK_SIZES))
ROSTER_FIELDS = ('sample_ids', 'image_ids', 'inverse', 'reliable', 'labels')
PARITY_ATOL = {'fixed_anchor': 1e-9, 'pca32': 1e-6}


def code_signature():
    files = (__file__, fit.__file__, prior.__file__)
    return {Path(p).name: sha256_file(Path(p)) for p in files}


def validation_identity(source, out, mode):
    files = ['val_metrics.json']
    for task in TASKS:
        files.extend((f'fit/task{task}.json', f'fit/task{task}.pt', f'val_predictions/task{task}.npz'))
    return dict(mode=mode, code_sha256=code_signature(),
                source_seal_sha256=sha256_file(source / 'validation_seal.json'),
                files={name: sha256_file(out / name) for name in files})


def verify_seal(source, out, mode):
    path = out / 'validation_seal.json'
    if not path.is_file():
        raise ValueError('Complete Validation before Test')
    if validation_identity(source, out, mode) != read(path):
        raise ValueError('Validation lock differs from current code, source, fits, or predictions')


def compare_history(arrays, old):
    for key in ROSTER_FIELDS:
        np.testing.assert_array_equal(arrays[key], old[key])
    differences = {}
    for name, previous in [('fixed_anchor', 'fixed_anchor'), ('pca32', 'image_channel')]:
        current, archived = arrays[name], old[previous]
        np.testing.assert_allclose(current, archived, atol=PARITY_ATOL[name], rtol=0)
        differences[name] = float(np.abs(current - archived).max())
    return differences


def summarize_gate(weights):
    # Variation across originals with the same channel index, before the per-person face mask.
    if (not torch.isfinite(weights).all() or (weights < 0).any()
            or weights.ndim != 3 or weights.shape[1:] != (3, 512)):
        raise ValueError('Expected finite normalized original-image gates')
    torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:, 0]), rtol=0, atol=1e-10)
    means = weights.mean(dim=(0, 2)).tolist()
    stds = weights.std(0, unbiased=False).mean(1).tolist()
    return {view: dict(mean_weight=means[i], mean_across_image_sd=stds[i]) for i, view in enumerate(VIEWS)}


def prefix_arrays(heads, final, stage, index, task):
    rows = np.asarray([index[p] for p in stage.sample_ids])
    width = sum(TASK_SIZES[:task + 1])
    np.testing.assert_array_equal(final.targets[rows, :width].numpy(), stage.targets.numpy())
    np.testing.assert_array_equal(final.reliable[rows].numpy(), stage.reliable.numpy())
    arrays = {name: np.concatenate([head[name][rows] for head in heads[:task + 1]], axis=1)
              for name in METHODS}
    arrays.update(image_ids=stage.image_ids, sample_ids=stage.sample_ids, reliable=stage.reliable.numpy(),
                  inverse=stage.inverse.numpy(), labels=stage.targets.numpy())
    return arrays


@torch.inference_mode()
def evaluate(source, out, mode, split):
    smoke = mode == 'smoke'
    source_seal = source / 'validation_seal.json'
    if split == 'val':
        require_digest(source / 'val.npz', read(source_seal)['files']['val.npz'])
    block, final = prior.read_capture(source, split, max(TASKS), smoke,
                                     sha256_file(source_seal) if split == 'test' else None)
    index = {person: i for i, person in enumerate(final.sample_ids)}
    heads, gate_summaries = [], []
    for task in TASKS:
        models = fit.load_models(out, task)
        stage = replace(final, cls=final.cls[:, task])
        old_name = f'fit/task{task}.pt'
        require_digest(source / old_name, read(source_seal)['files'][old_name])
        old = torch.load(source / old_name, map_location='cpu', weights_only=True)
        fixed = AnchorGate('fixed', old['head_weights'], old['head_biases'])
        prepared = fixed.prepare(stage)
        logits, _ = fixed.forward_prepared(prepared)
        torch.testing.assert_close(logits, prepared.reference, rtol=0, atol=1e-9)
        scores = {'fixed_anchor': logits.numpy()}
        details = {}
        for width in fit.WIDTHS:
            model = models[width]
            for parameter in ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights'):
                torch.testing.assert_close(getattr(model, parameter), getattr(fixed, parameter), rtol=0, atol=1e-12)
            logits, weights = model.forward_prepared(prepared)
            name = f'pca{width}'
            scores[name] = logits.numpy()
            details[name] = summarize_gate(weights)
        heads.append(scores)
        gate_summaries.append(dict(task=task, original_images=len(final.image_ids), widths=details))

    stages = []
    for task in TASKS:
        native, _ = prior.capture.read_native(split, task)
        _, stage = prior.select_stage(block, native, split, smoke)
        arrays = prefix_arrays(heads, final, stage, index, task)
        name = f'{split}_predictions/task{task}.npz'
        if split == 'val':
            require_digest(source / name, read(source_seal)['files'][name])
        with np.load(source / name, allow_pickle=False) as old:
            parity = compare_history(arrays, old)
        scores = {name: prior.prefix_metrics(stage, torch.from_numpy(arrays[name])) for name in METHODS}
        save_npz(out / name, **arrays)
        stages.append(dict(task=task, images=len(stage.image_ids), people=len(stage.sample_ids),
                           prefix_width=stage.targets.shape[1], metrics=scores, historical_max_abs_error=parity,
                           prediction_sha256=sha256_file(out / name)))
        print(split, task, {k: round(v['mAP'], 4) for k, v in scores.items()}, flush=True)
    aggregate = {name: dict(final_mAP=stages[-1]['metrics'][name]['mAP'],
                            average_mAP=float(np.mean([s['metrics'][name]['mAP'] for s in stages])))
                 for name in METHODS}
    write_json(out / f'{split}_metrics.json', dict(split=split, mode=mode, stages=stages, aggregate=aggregate,
                                                    head_gate_summary=gate_summaries))


def run(source, out, mode, split):
    seal = out / 'validation_seal.json'
    if split == 'test':
        verify_seal(source, out, mode)
    elif seal.is_file():
        verify_seal(source, out, mode)
        return
    evaluate(source, out, mode, split)
    if split == 'val':
        write_json(seal, validation_identity(source, out, mode))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--mode', required=True, choices=('smoke', 'formal'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.source, args.out, args.mode, args.split)
