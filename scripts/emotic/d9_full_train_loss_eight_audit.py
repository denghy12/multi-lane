"""Replay eight-stage mAP, per-class AP and image-equal BCE from saved logits."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_classwise_gate_audit import replay_metrics
from scripts.emotic.d9_full_train_loss_eight_eval import METHODS, ROSTER_FIELDS
from scripts.emotic.d9_full_train_loss_eight_fit import fit_paths
from scripts.emotic.evaluate_d9_relation import write_json


CHECKS = ('mAP', 'image_bce')


def verify_metrics(logits, labels, owners, expected):
    result = replay_metrics(logits, labels, owners)
    for key in CHECKS:
        np.testing.assert_allclose(result[key], expected[key], rtol=0, atol=2e-8)
    order = CLASS_ORDER[:labels.shape[1]]
    np.testing.assert_allclose(result['class_AP'], [expected['class_AP'][name] for name in order],
                               rtol=0, atol=2e-8)
    return result


def verify_split(source, out, task0_result, split, mode):
    summary = read(out / f'{split}_metrics.json')
    tasks = (0,) if mode == 'smoke' else tuple(range(8))
    if tuple(s['task'] for s in summary['stages']) != tasks:
        raise ValueError(f'Unexpected cumulative stages on {split}')
    prefix_scores = {name: [] for name in METHODS}
    stage_results = []
    for item in summary['stages']:
        task = item['task']
        rel = f'{split}_predictions/task{task}.npz'
        path = out / rel
        require_digest(path, item['prediction_sha256'])
        with np.load(path, allow_pickle=False) as new, np.load(source / rel, allow_pickle=False) as old:
            assert set(new.files) == set(ROSTER_FIELDS) | set(METHODS)
            metadata = {key: new[key] for key in ROSTER_FIELDS}
            for key, values in metadata.items():
                np.testing.assert_array_equal(values, old[key])
            people, image_count = len(metadata['labels']), len(metadata['image_ids'])
            assert people == item['people'] and image_count == item['images']
            assert np.array_equal(np.unique(metadata['inverse']), np.arange(image_count))
            parity = {}
            for name, archived, tolerance in (('fixed_anchor', 'fixed_anchor', 1e-9),
                                               ('bce', 'image_channel', 1e-6)):
                if name == 'bce' and mode == 'smoke':
                    continue
                v = np.abs(new[name] - old[archived]).max()
                assert v <= tolerance
                parity[name] = float(v)
            for name in METHODS:
                scores = new[name]
                assert scores.shape == metadata['labels'].shape and np.isfinite(scores).all()
                result = verify_metrics(scores, metadata['labels'], metadata['inverse'], item['metrics'][name])
                prefix_scores[name].append(result['mAP'])
            if task == 0 and mode == 'formal':
                same_task0 = {}
                previous = read(task0_result / f'{split}_metrics.json')
                require_digest(task0_result / rel, previous['stages'][0]['prediction_sha256'])
                with np.load(task0_result / rel, allow_pickle=False) as archived:
                    for key, values in metadata.items():
                        np.testing.assert_array_equal(values, archived[key])
                    for name in METHODS[:5]:
                        difference = float(np.abs(new[name] - archived[name]).max())
                        assert difference <= 1e-8, (split, name, difference)
                        same_task0[name] = difference
                parity['previous_task0'] = same_task0
        stage_results.append(dict(task=task, images=image_count, people=people, parity=parity))

    for name, rows in prefix_scores.items():
        a = summary['aggregate'][name]
        np.testing.assert_allclose([rows[-1], np.mean(rows)], [a['final_mAP'], a['average_mAP']],
                                   rtol=0, atol=2e-8)

    path = out / f'{split}_swap_predictions.npz'
    require_digest(path, summary['swap_predictions_sha256'])
    repeat = summary['swaps_repeats']
    assert repeat == 20
    final = summary['stages'][-1]['metrics']
    with np.load(path, allow_pickle=False) as swaps:
        for key in ROSTER_FIELDS:
            np.testing.assert_array_equal(metadata[key], swaps[key])
        for name in METHODS[1:]:
            predictions = swaps[name]
            assert predictions.shape == (repeat, *metadata['labels'].shape)
            rows = [replay_metrics(z, metadata['labels'], metadata['inverse']) for z in predictions]
            for metric in CHECKS:
                saved = summary['swaps'][name][metric]
                values = [row[metric] for row in rows]
                m = float(np.mean(values))
                np.testing.assert_allclose(values, saved['swapped_each'], rtol=0, atol=2e-8)
                np.testing.assert_allclose([m, final[name][metric], final[name][metric] - m],
                                           [saved['swapped_mean'], saved['own'], saved['own_minus_swapped_mean']],
                                           rtol=0, atol=2e-8)
    draws = summary['paired_bootstrap_draws']
    assert draws == (12 if mode == 'smoke' else 400)
    for metric in CHECKS:
        for name in METHODS[1:]:
            controls = {'fixed': final['fixed_anchor'][metric],
                        'its_swap': summary['swaps'][name][metric]['swapped_mean']}
            if name != 'bce':
                controls['bce'] = final['bce'][metric]
            for key, control in controls.items():
                contrast = summary['comparisons'][metric][f'{name}_minus_{key}']
                np.testing.assert_allclose(final[name][metric] - control, contrast['delta'], rtol=0, atol=2e-8)
                assert np.isfinite(contrast['interval_95']).all()
    return dict(stages=stage_results, verified_swap_predictions=repeat * (len(METHODS) - 1))


def run(args):
    seal_path = args.out / 'validation_seal.json'
    seal = read(seal_path)
    require_digest(args.source / 'validation_seal.json', seal['source_seal_sha256'])
    assert seal['mode'] == args.mode
    for name, digest in seal['files'].items():
        require_digest(args.out / name, digest)
    stages = tuple(range(8)) if args.mode == 'formal' else (0,)
    proof = {}
    for task in stages:
        manifests = [read(fit_paths(args.out, task, arm)[1]) for arm in METHODS[1:]]
        for path in (p for arm in METHODS[1:] for p in fit_paths(args.out, task, arm)):
            assert str(path.relative_to(args.out)) in seal['files']
        for field in ('images', 'people', 'initial_gate_sha256'):
            assert len({item[field] for item in manifests}) == 1, (task, field)
        assert len({m['identity']['train_sha256'] for m in manifests}) == 1, task
        proof[str(task)] = dict(images=manifests[0]['images'], people=manifests[0]['people'])
    splits = {}
    for split in ('val', 'test'):
        splits[split] = verify_split(args.source, args.out, args.task0_result, split, args.mode)
    write_json(args.out / 'independent_replay.json', dict(mode=args.mode, train=proof, **splits))
    print('Replayed all cumulative stages, archived controls, and final swaps', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--task0-result', type=Path, required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
