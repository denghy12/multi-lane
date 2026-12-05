"""Independently replay the Task 0 loss comparison and count ranking changes."""

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_classwise_gate_audit import ROSTER, replay_metrics
from scripts.emotic.evaluate_d9_relation import write_json


BASE = ('fixed_anchor', 'bce', 'balanced_bce')
FAMILIES = {'asl': ('asl2', 'asl4'), 'guard': ('guard01', 'guard03')}
METRICS = ('mAP', 'image_bce')
TASK_LABELS = CLASS_ORDER[:TASK_SIZES[0]]
COUNT_KEYS = (
    'positive_negative_pairs', 'reference_incorrect', 'reference_tied', 'reference_correct',
    'incorrect_to_correct', 'incorrect_to_tied', 'correct_to_incorrect', 'correct_to_tied',
    'tied_to_incorrect', 'tied_to_correct',
)
TOLERANCE = 2e-8
LEARNED = ('bce', 'balanced_bce', *(name for values in FAMILIES.values() for name in values))


def check_value(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=TOLERANCE, rtol=0)


def probability(logits):
    return torch.from_numpy(logits).float().sigmoid().numpy()


def top_precision(scores, labels):
    top = max(1, math.ceil(0.05 * len(labels)))
    positive_in_top = {}
    for name, values, truth in zip(TASK_LABELS, scores.T, labels.T):
        ordered = np.argsort(values)[::-1]
        positive = int(truth[ordered[:top]].sum())
        positive_in_top[name] = dict(top=top, positives_in_top=positive, precision=positive / top)
    return positive_in_top


def describe_transitions(counts):
    # Index 0 is wrong, 1 a tie, and 2 correct, for both the reference and the gate.
    previous = counts.sum(axis=1)
    return dict(zip(COUNT_KEYS, (
        int(counts.sum()), int(previous[0]), int(previous[1]), int(previous[2]),
        int(counts[0, 2]), int(counts[0, 1]), int(counts[2, 0]), int(counts[2, 1]),
        int(counts[1, 0]), int(counts[1, 2]),
    )))


def with_rates(counts):
    wrong, right = counts['reference_incorrect'], counts['reference_correct']
    return dict(
        **counts,
        correction_rate=counts['incorrect_to_correct'] / wrong if wrong else None,
        regression_rate=counts['correct_to_incorrect'] / right if right else None,
    )


def rank_changes(before, after, labels, owners):
    per_class = {'all': {}, 'across_originals': {}}
    for emotion, previous, current, truth in zip(TASK_LABELS, before.T, after.T, labels.T):
        positives = np.flatnonzero(truth == 1)
        negatives = np.flatnonzero(truth == 0)
        across = np.zeros((3, 3), dtype=np.int64)
        whole = np.zeros_like(across)
        for start in range(0, len(positives), 128):
            pos = positives[start:start + 128]
            old_order = np.sign(previous[pos, None] - previous[negatives]).astype(np.int8) + 1
            new_order = np.sign(current[pos, None] - current[negatives]).astype(np.int8) + 1
            state = old_order * 3 + new_order
            cross_image = owners[pos, None] != owners[negatives]
            whole += np.bincount(state.ravel(), minlength=9).reshape(3, 3)
            across += np.bincount(state[cross_image], minlength=9).reshape(3, 3)
        per_class['all'][emotion] = describe_transitions(whole)
        per_class['across_originals'][emotion] = describe_transitions(across)
    result = {}
    for scope, classes in per_class.items():
        totals = Counter({key: 0 for key in COUNT_KEYS})
        for values in classes.values():
            totals.update(values)
        result[scope] = dict(total=with_rates(totals), by_class={
            name: with_rates(values) for name, values in classes.items()
        })
    return result


def selected_by_validation(methods):
    selected = {}
    for family, names in FAMILIES.items():
        # min is stable, so the registered weaker setting wins an exact tie.
        selected[family] = min(names, key=lambda name: (-methods[name]['mAP'], methods[name]['image_bce']))
    return selected


def check_same_training_inputs(out, seal, mode):
    hashes = {'train_cls': set(), 'initial_gate': set(), 'guard_pairs': set(), 'fixed_logits': set()}
    counts = set()
    for name in LEARNED:
        stem = f'fit/{name}'
        fit_path, model_path = f'{stem}.json', f'{stem}.pt'
        if not {fit_path, model_path} <= set(seal['files']):
            raise ValueError(f'Validation lock omits the {name} training artifacts')
        fit = read(out / fit_path)
        identity, history = fit['identity'], fit['history']
        if ((identity['method'], identity['mode'], identity['task'], identity['steps'])
                != (name, mode, 0, 5 if mode == 'smoke' else 100)):
            raise ValueError(f'Unexpected fitted method configuration for {name}')
        if fit['weights_sha256'] != seal['files'][model_path]:
            raise ValueError(f'Training sidecar/checkpoint mismatch for {name}')
        hashes['train_cls'].add(identity['train_sha256'])
        hashes['initial_gate'].add(fit['initial_gate_sha256'])
        hashes['guard_pairs'].add(history['guard_pairs_sha256'])
        hashes['fixed_logits'].add(history['fixed_logits_sha256'])
        counts.add((fit['images'], fit['people']))
    if len(counts) != 1 or any(len(values) != 1 for values in hashes.values()):
        raise ValueError('Compared modes used different training rows, initial weights, or fixed-order references')
    (images, people), = counts
    if mode == 'formal' and (images, people) != (4817, 5353):
        raise ValueError('The formal Task 0 fit did not use the complete planned TRAIN cohort')
    return dict(images=images, people=people, sha256={name: next(iter(values)) for name, values in hashes.items()})


def replay_split(out, source, split, mode, expected_methods, selection):
    report = read(out / f'{split}_metrics.json')
    if report['split'] != split or report['mode'] != mode or len(report['stages']) != 1:
        raise ValueError(f'Expected one Task 0 stage for {split}')
    stage = report['stages'][0]
    if stage['task'] != 0 or set(stage['metrics']) != set(expected_methods):
        raise ValueError(f'Unexpected Task 0 analysis groups for {split}')
    if report['selection'] != selection:
        raise ValueError(f'{split} did not use the Validation-locked configuration')
    if report['paired_bootstrap_draws'] != (12 if mode == 'smoke' else 400):
        raise ValueError(f'Unexpected number of paired bootstrap draws for {split}')
    path = f'{split}_predictions/task0.npz'
    require_digest(out / path, stage['prediction_sha256'])
    with np.load(out / path, allow_pickle=False) as evaluated, np.load(source / path, allow_pickle=False) as reference:
        if set(evaluated.files) != set(ROSTER) | set(expected_methods):
            raise ValueError(f'Unexpected saved predictions for {split}')
        roster = {key: evaluated[key] for key in ROSTER}
        for key, value in roster.items():
            np.testing.assert_array_equal(value, reference[key])
        labels, owners = roster['labels'], roster['inverse']
        if (labels.shape != (stage['people'], len(TASK_LABELS))
                or not np.isin(labels, [0, 1]).all()
                or owners.dtype.kind not in 'iu' or owners.shape != (len(labels),)
                or len(np.unique(roster['sample_ids'])) != len(labels)
                or len(np.unique(roster['image_ids'])) != stage['images']
                or not np.array_equal(np.unique(owners), np.arange(stage['images']))):
            raise ValueError(f'Invalid Task 0 population for {split}')
        np.testing.assert_allclose(evaluated['fixed_anchor'], reference['fixed_anchor'], rtol=0, atol=1e-9)
        parity = {'fixed_anchor': float(np.max(np.abs(evaluated['fixed_anchor'] - reference['fixed_anchor'])))}
        if mode == 'formal':
            np.testing.assert_allclose(evaluated['bce'], reference['image_channel'], rtol=0, atol=1e-6)
            parity['bce'] = float(np.max(np.abs(evaluated['bce'] - reference['image_channel'])))
        logits = {name: evaluated[name] for name in expected_methods}

    own = {}
    probs = {}
    for name, values in logits.items():
        if values.shape != labels.shape or not np.isfinite(values).all():
            raise ValueError(f'Invalid prediction array for {split}/{name}')
        replayed = replay_metrics(values, labels, owners)
        expected = stage['metrics'][name]
        check_value([replayed[k] for k in METRICS], [expected[k] for k in METRICS])
        check_value(replayed['class_AP'], [expected['class_AP'][emotion] for emotion in TASK_LABELS])
        for key in ('final_mAP', 'average_mAP'):
            check_value(replayed['mAP'], report['aggregate'][name][key])
        own[name], probs[name] = replayed, probability(values)

    adaptive = set(expected_methods) - {'fixed_anchor'}
    swap_path = out / f'{split}_swap_predictions.npz'
    require_digest(swap_path, report['swap_predictions_sha256'])
    count = report['swaps_repeats']
    if set(report['swaps']) != adaptive or count != 20:
        raise ValueError(f'Expected twenty same-condition swaps for each adaptive group on {split}')
    swaps = {}
    with np.load(swap_path, allow_pickle=False) as borrowed:
        if set(borrowed.files) != set(ROSTER) | adaptive:
            raise ValueError(f'Unexpected saved swaps for {split}')
        for key, value in roster.items():
            np.testing.assert_array_equal(borrowed[key], value)
        for name in sorted(adaptive):
            values = borrowed[name]
            if values.shape != (count, *labels.shape) or not np.isfinite(values).all():
                raise ValueError(f'Invalid swap array for {split}/{name}')
            replayed = [replay_metrics(one, labels, owners) for one in values]
            swaps[name] = {}
            for key in METRICS:
                each = np.asarray([entry[key] for entry in replayed])
                saved = report['swaps'][name][key]
                mean = float(each.mean())
                check_value(each, saved['swapped_each'])
                check_value([mean, own[name][key], own[name][key] - mean],
                            [saved['swapped_mean'], saved['own'], saved['own_minus_swapped_mean']])
                swaps[name][key] = mean

    comparisons = {}
    for key in METRICS:
        deltas = {}
        for name in sorted(adaptive):
            deltas[f'{name}_minus_fixed'] = own[name][key] - own['fixed_anchor'][key]
            if name != 'bce':
                deltas[f'{name}_minus_bce'] = own[name][key] - own['bce'][key]
            deltas[f'{name}_minus_its_swap'] = own[name][key] - swaps[name][key]
        for contrast, delta in deltas.items():
            saved = report['comparisons'][key][contrast]
            check_value(delta, saved['delta'])
            low, high = saved['interval_95']
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError(f'Invalid paired interval for {split}/{contrast}/{key}')
        comparisons[key] = deltas

    comparisons_in_ranking = {}
    for name in sorted(adaptive):
        comparisons_in_ranking[f'{name}_minus_fixed'] = rank_changes(probs['fixed_anchor'], probs[name], labels, owners)
        if name != 'bce':
            comparisons_in_ranking[f'{name}_minus_bce'] = rank_changes(probs['bce'], probs[name], labels, owners)
    return dict(
        images=stage['images'], people=stage['people'], historical_max_logit_difference=parity,
        metrics=own, swap_assignments_per_adaptive_group=count, final_point_contrasts=comparisons,
        changes_to_positive_negative_pairs=comparisons_in_ranking,
        precision_at_top_5pct={name: top_precision(p, labels) for name, p in probs.items()},
    )


def run(out, source, mode):
    seal_path = out / 'validation_seal.json'
    seal = read(seal_path)
    if seal['mode'] != mode:
        raise ValueError('Validation seal mode differs from requested evaluation')
    require_digest(source / 'validation_seal.json', seal['source_seal_sha256'])
    needed = {'val_metrics.json', 'val_predictions/task0.npz', 'val_swap_predictions.npz'}
    if not needed <= set(seal['files']):
        raise ValueError('The Validation seal does not include every scored output')
    for path, digest in seal['files'].items():
        require_digest(out / path, digest)
    training = check_same_training_inputs(out, seal, mode)
    seal_sha = sha256_file(seal_path)
    val = read(out / 'val_metrics.json')
    if val['source_seal_sha256'] != seal['source_seal_sha256']:
        raise ValueError('Validation results reference a different source lock')
    selection = selected_by_validation(val['stages'][0]['metrics'])
    if selection != seal['selection'] or selection != val['selection']:
        raise ValueError(f'Incorrect Validation winner. Expected {selection}')

    val_methods = ('fixed_anchor', *LEARNED)
    validation = replay_split(out, source, 'val', mode, val_methods, selection)
    test = read(out / 'test_metrics.json')
    if test['validation_seal_sha256'] != seal_sha or test['source_seal_sha256'] != seal['source_seal_sha256']:
        raise ValueError('Test results reference a different Validation lock')
    testing = replay_split(out, source, 'test', mode, BASE + tuple(selection.values()), selection)
    write_json(out / 'independent_replay.json', dict(
        mode=mode, selection=selection, validation_seal_sha256=seal_sha, training=training, val=validation, test=testing,
    ))
    print(f'Replayed Task 0 selection, final AP/BCE, 20 swaps per gate and ranking changes: {selection}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.out, args.source, args.mode)
