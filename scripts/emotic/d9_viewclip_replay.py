"""Replay eight cumulative metrics and paired final-stage differences from person-level predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.evaluate_d9_relation import write_json


METHODS = ('fixed_anchor', 'score_only', 'with_clip')


def affection_examples(directory):
    names = ('val:mscoco/images/COCO_val2014_000000565198.jpg#person=0',
             'val:mscoco/images/COCO_train2014_000000034478.jpg#person=0')
    records = {}
    with np.load(directory / 'val_predictions/task0.npz') as data, np.load(directory / 'val_clip.npz') as clip:
        c = clip['classes'].tolist().index('Affection')
        for name in names:
            selected = np.flatnonzero(data['sample_ids'] == name)
            if not len(selected):
                continue
            person = selected.item()
            entry = np.flatnonzero(clip['roster_ids'] == name).item()
            branch_scores = torch.from_numpy(data['branches'][person, c]).double().sigmoid().tolist()
            records[name] = dict(label=int(data['labels'][person, c]), branch_scores=branch_scores,
                                 clip_cosines=clip['scores'][entry, :, c].tolist(),
                                 add_face_actual=float(data['actual_gain'][person, c, 2]),
                                 add_face_scores_only=float(data['score_only_gain'][person, c, 2]),
                                 add_face_with_clip=float(data['with_clip_gain'][person, c, 2]))
    return records


def replay(directory, reference, draws):
    result = {}
    for split in ('val', 'test'):
        summary = json.loads((directory / f'{split}_metrics.json').read_text())
        split_result = []
        for task, stage in enumerate(summary['stages']):
            name = f'{split}_predictions/task{task}.npz'
            with np.load(directory / name, allow_pickle=False) as new, np.load(reference / name, allow_pickle=False) as old:
                for field in ('sample_ids', 'image_ids', 'labels', 'inverse', 'reliable'):
                    np.testing.assert_array_equal(new[field], old[field])
                np.testing.assert_allclose(new['fixed_anchor'], old['fixed_anchor'], rtol=0, atol=2e-5)
                images, owner, labels = new['image_ids'], new['inverse'], new['labels']
                scores = np.stack([new[method] for method in METHODS])
            classes = sum(TASK_SIZES[:task + 1])
            if labels.shape != (len(owner), classes):
                raise ValueError(f'Unexpected label coverage for {split}/{task}')
            ap_values = []
            for row, method in zip(scores, METHODS):
                probs = torch.from_numpy(row).float().sigmoid().numpy()
                aps = [100 * average_precision(p, y) for p, y in zip(probs.T, labels.T)]
                expected = stage['metrics'][method]
                np.testing.assert_allclose(aps, [expected['class_AP'][c] for c in CLASS_ORDER[:classes]], atol=1e-6, rtol=0)
                ap_values.append(float(np.mean(aps)))
                np.testing.assert_allclose(ap_values[-1], expected['mAP'], atol=1e-6, rtol=0)
                logits = row.astype(np.float32).astype(np.float64)
                losses = (np.logaddexp(0, logits) - logits * labels).mean(axis=1)
                image_losses = np.bincount(owner, weights=losses) / np.bincount(owner)
                np.testing.assert_allclose(image_losses.mean(), expected['image_bce'], atol=2e-7, rtol=0)
            split_result.append(dict(task=task, classes=classes, images=len(images), people=len(owner),
                                     mAP=dict(zip(METHODS, ap_values))))
        if len(split_result) != len(TASK_SIZES):
            raise ValueError(f'Incomplete stages in {split}')
        # Bootstrap original images. Every scored person in each drawn original moves together.
        order = np.argsort(owner, kind='stable')
        people_by_image = np.split(order, np.cumsum(np.bincount(owner))[:-1])
        rng = np.random.default_rng(1)
        differences = []
        for _ in range(draws):
            image_sample = rng.integers(len(images), size=len(images))
            rows = np.concatenate([people_by_image[i] for i in image_sample])
            ap = batch_map(scores[:, rows], labels[rows])
            differences.append([ap[2] - ap[1], ap[2] - ap[0]])
        ranges = np.quantile(differences, [.025, .975], axis=0).T
        result[split] = dict(stages=split_result, final_95pct_mAP_difference={
            key: value.tolist() for key, value in zip(('with_clip_minus_score_only', 'with_clip_minus_fixed'), ranges)})
    examples = affection_examples(directory)
    if directory.name == 'formal' and len(examples) != 2:
        raise ValueError('Expected both previously identified Task 0 Validation examples')
    write_json(directory / 'independent_replay.json', dict(bootstrap_draws=draws, affection_examples=examples, **result))
    print('Verified all cumulative mAP, per-class AP, image BCE and previous fixed logits', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=400)
    args = parser.parse_args()
    torch.set_num_threads(1)
    replay(args.out, args.source, args.draws)
