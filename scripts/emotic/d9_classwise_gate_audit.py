"""Independently replay class-wise gate metrics and spot-check raw Validation inference."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision, set_seed
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json


METHODS = ('fixed_anchor', 'bce', 'rank')
ROSTER = ('sample_ids', 'image_ids', 'inverse', 'reliable', 'labels')


def replay_metrics(logits, labels, inverse):
    probabilities = torch.from_numpy(logits).float().sigmoid().numpy()
    aps = [100. * average_precision(p, y) for p, y in zip(probabilities.T, labels.T)]
    values = logits.astype(np.float32).astype(np.float64)
    person_loss = np.logaddexp(0., np.where(labels == 1, -values, values)).mean(axis=1)
    image_loss = np.bincount(inverse, weights=person_loss) / np.bincount(inverse)
    return dict(mAP=float(np.mean(aps)), image_bce=float(np.mean(image_loss)), class_AP=aps)


def changed_pairs(before, after, labels):
    """Count changes in official score order, preserving ties as a separate outcome."""
    old, new = (torch.from_numpy(z).float().sigmoid().numpy() for z in (before, after))
    classes = {}
    for emotion, p0, p1, y in zip(CLASS_ORDER, old.T, new.T, labels.T):
        positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        counts = np.zeros((3, 3), dtype=np.int64)
        for begin in range(0, len(positive), 128):
            rows = positive[begin:begin + 128]
            former = np.sign(p0[rows, None] - p0[negative]).astype(np.int8) + 1
            later = np.sign(p1[rows, None] - p1[negative]).astype(np.int8) + 1
            counts += np.bincount((former * 3 + later).ravel(), minlength=9).reshape(3, 3)
        classes[emotion] = dict(pairs=int(counts.sum()), reversed_to_correct=int(counts[0, 2]),
                                reversed_to_incorrect=int(counts[2, 0]), tied_to_correct=int(counts[1, 2]),
                                tied_to_incorrect=int(counts[1, 0]), correct_to_tied=int(counts[2, 1]),
                                incorrect_to_tied=int(counts[0, 1]))
    return classes


def replay_split(out, source, split, mode):
    report = read(out / f'{split}_metrics.json')
    tasks = tuple(range(len(TASK_SIZES))) if mode == 'formal' else (0,)
    if report['split'] != split or report['mode'] != mode or tuple(s['task'] for s in report['stages']) != tasks:
        raise ValueError(f'Unexpected stage coverage: {split}')
    prefix_maps = {method: [] for method in METHODS}
    own, copied, checks = {}, {}, []
    final_scores = None
    for stage in report['stages']:
        task = stage['task']
        width = sum(TASK_SIZES[:task + 1])
        relative = f'{split}_predictions/task{task}.npz'
        require_digest(out / relative, stage['prediction_sha256'])
        with np.load(out / relative, allow_pickle=False) as fresh, np.load(source / relative, allow_pickle=False) as old:
            roster = {key: fresh[key] for key in ROSTER}
            for key in ROSTER:
                np.testing.assert_array_equal(roster[key], old[key])
            labels, inverse = roster['labels'], roster['inverse']
            if (labels.shape != (stage['people'], width) or len(np.unique(roster['sample_ids'])) != len(labels)
                    or len(np.unique(roster['image_ids'])) != stage['images']
                    or not np.array_equal(np.unique(inverse), np.arange(stage['images']))):
                raise ValueError(f'Invalid scored cohort for {split}/task{task}')
            assert np.isin(labels, [0, 1]).all()
            parity = dict(fixed_anchor=float(np.max(np.abs(fresh['fixed_anchor'] - old['fixed_anchor']))))
            np.testing.assert_allclose(fresh['fixed_anchor'], old['fixed_anchor'], atol=1e-9, rtol=0)
            if mode == 'formal':
                parity['bce'] = float(np.max(np.abs(fresh['bce'] - old['image_channel'])))
                np.testing.assert_allclose(fresh['bce'], old['image_channel'], atol=1e-6, rtol=0)
            for method in METHODS:
                assert fresh[method].shape == labels.shape and np.isfinite(fresh[method]).all()
                result = replay_metrics(fresh[method], labels, inverse)
                expected = stage['metrics'][method]
                for key in ('mAP', 'image_bce'):
                    np.testing.assert_allclose(result[key], expected[key], atol=2e-8, rtol=0)
                np.testing.assert_allclose(result['class_AP'], [expected['class_AP'][c] for c in CLASS_ORDER[:width]],
                                           atol=2e-8, rtol=0)
                prefix_maps[method].append(result['mAP'])
                own[method] = result
            if task == tasks[-1]:
                final_scores = {method: fresh[method] for method in METHODS}
        checks.append(dict(task=task, people=stage['people'], classes=width, historical_max_logit_diff=parity))

    for method in METHODS:
        expected = report['aggregate'][method]
        np.testing.assert_allclose(np.mean(prefix_maps[method]), expected['average_mAP'], atol=2e-8, rtol=0)
        np.testing.assert_allclose(prefix_maps[method][-1], expected['final_mAP'], atol=2e-8, rtol=0)
    path = out / f'{split}_swap_predictions.npz'
    require_digest(path, report['swap_predictions_sha256'])
    with np.load(path, allow_pickle=False) as swaps:
        for key in ROSTER:
            np.testing.assert_array_equal(swaps[key], roster[key])
        for method in ('bce', 'rank'):
            values = swaps[method]
            assert values.shape == (report['swaps_repeats'], *labels.shape) and np.isfinite(values).all()
            replayed = [replay_metrics(logits, labels, inverse) for logits in values]
            copied[method] = {}
            for key in ('mAP', 'image_bce'):
                per_swap = [record[key] for record in replayed]
                saved = report['swaps'][method][key]
                copied[method][key] = float(np.mean(per_swap))
                np.testing.assert_allclose(per_swap, saved['swapped_each'], atol=2e-8, rtol=0)
                np.testing.assert_allclose([copied[method][key], own[method][key], own[method][key] - copied[method][key]],
                                           [saved['swapped_mean'], saved['own'], saved['own_minus_swapped_mean']],
                                           atol=2e-8, rtol=0)
    contrasts = {}
    for key in ('mAP', 'image_bce'):
        values = {method: own[method][key] for method in METHODS}
        fixed, bce, rank = (values[m] for m in METHODS)
        deltas = dict(rank_minus_fixed=rank - fixed, rank_minus_bce=rank - bce,
                      rank_minus_its_swap=rank - copied['rank'][key], bce_minus_fixed=bce - fixed,
                      bce_minus_its_swap=bce - copied['bce'][key])
        for comparison, value in deltas.items():
            np.testing.assert_allclose(value, report['comparisons'][key][comparison]['delta'], atol=2e-8, rtol=0)
        contrasts[key] = deltas
    pair_changes = {f'rank_minus_{other}': changed_pairs(final_scores[other], final_scores['rank'], labels)
                    for other in ('fixed_anchor', 'bce')}
    return dict(stages=checks, final_contrasts=contrasts, swap_assignments_per_method=report['swaps_repeats'],
                changes_to_positive_negative_pairs=pair_changes)


@torch.inference_mode()
def pixel_check(out, source, mode):
    from scripts.emotic.d9_classwise_gate_fit import load_models
    from scripts.emotic.d9_cls_gate_eight_capture import LAST_TASK, capture_features, source_path
    from scripts.emotic.d9_cls_gate_eight_eval import read_capture
    from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key
    from scripts.emotic.run_d9_relation_training import load_evaluation_model
    from scripts.emotic.run_r1_frozen_cross_view import input_paths

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    set_seed(1, True)
    block, stage = read_capture(source, 'val', LAST_TASK, mode == 'smoke')
    archive_owners = np.repeat(np.arange(len(block.image_ids)), block.counts)
    archive_reliable = np.bincount(archive_owners, weights=block.roster_reliable).astype(np.int64)
    largest = int(np.argmax(block.counts))
    singles = np.flatnonzero(block.counts == 1)
    mixed = np.flatnonzero((archive_reliable > 0) & (archive_reliable < block.counts))
    selected = {largest, int(singles[0]) if len(singles) else 0}
    if len(mixed):
        selected.add(int(mixed[np.argmax(block.counts[mixed])]))
    for other in range(len(block.image_ids)):
        if len(selected) >= 3:
            break
        selected.add(other)
    selected_ids = block.image_ids[sorted(selected)]
    image_for_score = [group_key(person, 'val') for person in stage.sample_ids]
    scored = np.isin(image_for_score, selected_ids)
    data = OriginalImages(input_paths(), 'val', stage.sample_ids[scored], stage.reliable.numpy()[scored], False)
    model = load_evaluation_model(source_path('full'), LAST_TASK).requires_grad_(False).eval()
    encoded, _ = capture_features(model, data, 'val', LAST_TASK)
    reliable = torch.as_tensor(data.face_reliable, dtype=torch.bool)
    counts = np.asarray([len(rows) for rows in data.rows], dtype=np.int64)
    owners = torch.from_numpy(np.repeat(np.arange(len(counts)), counts))
    archive_rows = np.isin(archive_owners, sorted(selected))
    np.testing.assert_array_equal(selected_ids, data.names)
    np.testing.assert_array_equal(block.roster_ids[archive_rows], data.sample_ids)
    np.testing.assert_array_equal(block.roster_reliable[archive_rows], reliable.numpy())
    assert np.isfinite(encoded).all()

    def group(tokens, face, ownership, names):
        return SimpleNamespace(cls=torch.from_numpy(tokens), roster_reliable=face, image_ids=names,
                               roster_inverse=ownership, score_rows=torch.arange(len(tokens)), inverse=ownership)

    max_differences = dict(weights=0., logits=0.)
    tasks = range(LAST_TASK + 1) if mode == 'formal' else (0,)
    for task in tasks:
        gates = load_models(out, task)
        for gate in gates.values():
            batched_logits, batched_weights = gate(group(encoded[:, task], reliable, owners, selected_ids))
            for i in range(len(selected_ids)):
                matching = owners == i
                single = group(encoded[matching.numpy(), task], reliable[matching], owners[matching] - i,
                               selected_ids[i:i + 1])
                single_logits, single_weights = gate(single)
                torch.testing.assert_close(single_logits, batched_logits[matching], atol=1e-9, rtol=0)
                torch.testing.assert_close(single_weights[0], batched_weights[i], atol=1e-10, rtol=0)
                max_differences['logits'] = max(max_differences['logits'], float((single_logits - batched_logits[matching]).abs().max()))
                max_differences['weights'] = max(max_differences['weights'], float((single_weights[0] - batched_weights[i]).abs().max()))
    return dict(originals=len(selected_ids), people=len(reliable), heads=len(tasks),
                max_abs_single_vs_batch=max_differences,
                max_abs_raw_cls_vs_archive=float(np.abs(encoded - block.cls[archive_rows]).max()))


def run(out, source, mode, pixel_val):
    seal = read(out / 'validation_seal.json')
    assert seal['mode'] == mode
    require_digest(source / 'validation_seal.json', seal['source_seal_sha256'])
    for path, digest in seal['files'].items():
        require_digest(out / path, digest)
    output = {split: replay_split(out, source, split, mode) for split in ('val', 'test')}
    if pixel_val:
        output['pixel_val'] = pixel_check(out, source, mode)
    output['validation_seal_sha256'] = sha256_file(out / 'validation_seal.json')
    write_json(out / 'independent_replay.json', output)
    print('Verified scalar AP and independent BCE for every stage, including all final-stage swaps.', flush=True)
    if pixel_val:
        print('Fresh pixel Validation spot check:', output['pixel_val'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--pixel-val', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.out, args.source, args.mode, args.pixel_val)
