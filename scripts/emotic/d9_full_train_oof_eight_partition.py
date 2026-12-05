"""Extend the signed Task 0 origin assignment to every legal TRAIN original."""

import argparse
from pathlib import Path

import numpy as np

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_cls_anchored_gate_eval as task0
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_full_train_oof_partition import FOLDS, SEED
from scripts.emotic.evaluate_d9_relation import write_json


def balanced_extension(stages, old):
    """Balance all task counts subject to keeping the five old Task 0 folds."""
    image_ids = sorted({name for stage in stages for name in stage.image_ids.tolist()})
    index = {name: j for j, name in enumerate(image_ids)}
    blocks = []
    for stage in stages:
        owners = stage.inverse.numpy()
        targets = stage.targets.numpy()
        count = np.bincount(owners, minlength=len(stage.image_ids))
        positive = np.zeros((len(count), targets.shape[1]), dtype=np.float64)
        np.add.at(positive, owners, targets)
        local = np.column_stack((positive, count[:, None] - positive, count, np.ones(len(count))))
        values = np.zeros((len(image_ids), local.shape[1]), dtype=np.float64)
        values[[index[name] for name in stage.image_ids.tolist()]] = local
        blocks.append(values / np.maximum(values.sum(axis=0), 1))
    load = np.concatenate(blocks, axis=1)
    assignment = np.full(len(image_ids), -1, dtype=np.int64)
    totals = np.zeros((FOLDS, load.shape[1]), dtype=np.float64)
    for row in old['folds']:
        j = [index[name] for name in row['holdout_images']]
        if (assignment[j] >= 0).any():
            raise ValueError('Archived Task 0 origins appear in multiple folds')
        assignment[j] = row['fold']
        totals[row['fold']] = load[j].sum(axis=0)
    new = np.flatnonzero(assignment < 0)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(new)
    order = order[np.argsort(-load[order].sum(axis=1), kind='stable')]
    for j in order:
        candidates = rng.permutation(FOLDS)
        chosen = candidates[(totals[candidates] @ load[j]).argmin()]
        assignment[j] = chosen
        totals[chosen] += load[j]
    return {name: int(fold) for name, fold in zip(image_ids, assignment)}


def read_stages(source, anchor, mode):
    smoke = mode == 'smoke'
    anchored_seal = read(anchor / 'validation_seal.json')['files']
    for name in ('train.npz', 'train.json'):
        require_digest(anchor / name, anchored_seal[name])
    stages = [task0.read_stage(anchor, 'train', smoke)]
    digests = {'0': anchored_seal['train.npz']}
    source_seal = read(source / 'validation_seal.json')['files']
    for task in range(1, len(TASK_SIZES)):
        base = f'train/task{task}'
        for suffix in ('npz', 'json'):
            name = f'{base}.{suffix}'
            require_digest(source / name, source_seal[name])
        _, stage = eight.read_capture(source, 'train', task, smoke)
        stages.append(stage)
        digests[str(task)] = source_seal[f'{base}.npz']
    return stages, digests


def manifest(source, anchor, prior, mode):
    stages, train_digests = read_stages(source, anchor, mode)
    old_path = prior / 'folds.json'
    old_seal = prior / 'validation_seal.json'
    require_digest(old_path, read(old_seal)['files']['folds.json'])
    old = read(old_path)
    if (old['mode'] != mode or old['n_folds'] != FOLDS or old['seed'] != SEED
            or old['source_train_sha256'] != train_digests['0']
            or old['all_image_ids'] != stages[0].image_ids.tolist()
            or old['all_score_ids'] != stages[0].sample_ids.tolist()):
        raise ValueError('Cannot reuse the previous Task 0 with a different original or person cohort')
    same = balanced_extension(stages, old)
    folds = [dict(fold=f, cyclic_seen_fold=(f + 1) % FOLDS,
                  holdout_images=[name for name, owner in same.items() if owner == f],
                  task_holdouts={}) for f in range(FOLDS)]
    tasks = {}
    for task, stage in enumerate(stages):
        current = np.asarray([same[image] for image in stage.image_ids])
        owners, labels = stage.inverse.numpy(), stage.targets.numpy()
        tasks[str(task)] = dict(all_image_ids=stage.image_ids.tolist(), all_score_ids=stage.sample_ids.tolist(),
                                official_people=len(stage.sample_ids), official_images=len(stage.image_ids))
        for fold, row in enumerate(folds):
            held_images = current == fold
            held_people = held_images[owners]
            labels_train = labels[~held_people]
            if not held_people.any() or not len(labels_train):
                raise ValueError(f'Task {task} fold {fold} has empty TRAIN or holdout')
            if mode == 'formal' and (not labels_train.any(axis=0).all() or not (labels_train == 0).any(axis=0).all()):
                raise ValueError(f'Task {task} fold {fold} lacks an outcome in its training complement')
            record = dict(holdout_images=stage.image_ids[held_images].tolist(),
                          holdout_score_ids=stage.sample_ids[held_people].tolist(),
                          holdout_positives=labels[held_people].sum(0).astype(int).tolist(),
                          holdout_people=int(held_people.sum()),
                          holdout_full_roster_people=int(stage.counts[held_images].sum()),
                          train_images=int((~held_images).sum()), train_people=len(labels_train),
                          train_positives=labels_train.sum(0).astype(int).tolist())
            if task == 0 and any(record[key] != old['folds'][fold][key] for key in record):
                raise ValueError(f'Archived Task 0 fold {fold} changed')
            row['task_holdouts'][str(task)] = record
    return dict(mode=mode, seed=SEED, n_folds=FOLDS, task_count=len(TASK_SIZES),
                task_sizes=list(TASK_SIZES), source_train_sha256=train_digests,
                source_seal_sha256=sha256_file(source / 'validation_seal.json'),
                anchor_seal_sha256=sha256_file(anchor / 'validation_seal.json'),
                prior_task0_seal_sha256=sha256_file(old_seal), prior_task0_folds_sha256=sha256_file(old_path),
                all_image_ids=list(same), tasks=tasks, folds=folds)


def run(args):
    payload = manifest(args.source, args.task0_source, args.previous_task0, args.mode)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'folds.json'
    if path.is_file():
        if read(path) != payload:
            raise ValueError('Existing whole-original split differs from its replay')
    else:
        write_json(path, payload)
    print(f"{args.mode}: {len(payload['all_image_ids'])} unique legal TRAIN originals", flush=True)
    for task, current in payload['tasks'].items():
        print('Task', task, current['official_images'], current['official_people'],
              'holdout people by fold',
              [fold['task_holdouts'][task]['holdout_people'] for fold in payload['folds']], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--task0-source', type=Path, required=True)
    parser.add_argument('--previous-task0', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
