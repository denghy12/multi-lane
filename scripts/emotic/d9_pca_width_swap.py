"""Compare own-image and donor-image PCA gates at the final 26-class stage."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, task_indices
from scripts.emotic import d9_cls_gate_eight_eval as previous
from scripts.emotic import d9_pca_width_eval as study
from scripts.emotic import d9_pca_width_fit as fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_swap import REPEATS, SEED, paired_donors
from scripts.emotic.evaluate_d9_relation import write_json


def read_borrowed(gate, prepared, donors):
    """Apply another original's pre-mask weights to the recipient's own CLS and Face mask."""
    own, weights = gate.forward_prepared(prepared)
    yield own
    for donor_index in donors[1:]:
        borrowed = weights.index_select(0, torch.from_numpy(donor_index))
        logits, _ = gate.forward_prepared(prepared, gate_override=borrowed)
        yield logits


@torch.inference_mode()
def run(args):
    study.verify_seal(args.source, args.out, args.mode)
    last = max(previous.TASKS)
    pred_file = args.out / f'{args.split}_predictions' / f'task{last}.npz'
    final_row = read(args.out / f'{args.split}_metrics.json')['stages'][-1]
    require_digest(pred_file, final_row['prediction_sha256'])
    old_seal = args.source / 'validation_seal.json'
    _, stage = previous.read_capture(args.source, args.split, last, args.mode == 'smoke',
                                     sha256_file(old_seal) if args.split == 'test' else None)
    with np.load(pred_file, allow_pickle=False) as data:
        for name, expected in (('sample_ids', stage.sample_ids), ('image_ids', stage.image_ids),
                               ('inverse', stage.inverse.numpy()), ('reliable', stage.reliable.numpy()),
                               ('labels', stage.targets.numpy())):
            np.testing.assert_array_equal(expected, data[name])
        reference = {width: data[f'pca{width}'] for width in fit.WIDTHS}

    # Same assignments for every task head and every input width. Row zero is always identity.
    donors, _, movable = paired_donors(stage)
    rows, labels = len(stage.sample_ids), len(CLASS_ORDER)
    predictions = {width: np.empty((len(donors), rows, labels), dtype=np.float64) for width in fit.WIDTHS}
    for task in previous.TASKS:
        cols = list(task_indices(task))
        block = slice(cols[0], cols[-1] + 1)
        head_stage = replace(stage, cls=stage.cls[:, task], targets=stage.targets[:, block],
                             branch_logits=stage.branch_logits[:, block])
        models = fit.load_models(args.out, task)
        for width, gate in models.items():
            prepared = gate.prepare(head_stage)
            for repeat, logits in enumerate(read_borrowed(gate, prepared, donors)):
                predictions[width][repeat, :, block] = logits.numpy()
        print(f'{args.split}: finished paired gate swaps for head {task}', flush=True)

    aggregate, all_rows = {}, {}
    for width, scores in predictions.items():
        method = f'pca{width}'
        np.testing.assert_allclose(scores[0], reference[width], atol=1e-8, rtol=0)
        metrics = [previous.prefix_metrics(stage, torch.from_numpy(logits)) for logits in scores]
        aggregate[method] = {}
        for key in ('mAP', 'image_bce'):
            own = metrics[0][key]
            np.testing.assert_allclose(own, final_row['metrics'][method][key], atol=1e-8, rtol=0)
            swapped = np.asarray([row[key] for row in metrics[1:]])
            aggregate[method][key] = dict(own=own, swapped_mean=float(swapped.mean()),
                                          own_minus_swapped_mean=float(own - swapped.mean()),
                                          swapped_min=float(swapped.min()), swapped_max=float(swapped.max()))
        all_rows[method] = metrics

    donor_file = args.out / f'{args.split}_gate_swap_donors.npz'
    save_npz(donor_file, image_ids=stage.image_ids, donor_image_index=donors)
    write_json(args.out / f'{args.split}_gate_swap.json', dict(
        split=args.split, mode=args.mode, stage=last, classes=labels,
        images=len(stage.image_ids), people=rows, movable_images=movable,
        repeats=REPEATS, seed=SEED, aggregate=aggregate, metrics_by_assignment=all_rows,
        final_predictions_sha256=sha256_file(pred_file),
        validation_seal_sha256=sha256_file(args.out / 'validation_seal.json'),
        donors_sha256=sha256_file(donor_file), script_sha256=sha256_file(Path(__file__))))
    print(args.split, aggregate, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(parser.parse_args())
