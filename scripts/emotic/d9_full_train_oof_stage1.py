"""Train one Task 0 branch complement, matching the full-TRAIN update budget."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import torch

from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit import restore_rng, rng_state
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.runner import fit_calibration_indices, set_seed, task_indices
from scripts.emotic import run_d9_relation_training as training
from scripts.emotic.d9_equal_update_budget import check_epoch_budget, epoch_budget
from scripts.emotic.d9_sample_training import describe_cohort, image_key
from scripts.emotic.run_r1_frozen_cross_view import input_paths


TASK = 0
FOLDS = 5
FULL_PEOPLE = 5353
FULL_EPOCHS = 30
FULL_BATCH = 64
SMOKE_BATCH = 4
HISTORY_ROOT = Path('../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full')


def checked_partition(path, mode, fold, source):
    partition = read(path)
    records = partition['folds']
    if ((partition['task'], partition['mode'], partition['seed'], partition['n_folds'])
            != (TASK, mode, 1, FOLDS) or [part['fold'] for part in records] != list(range(FOLDS))):
        raise ValueError('Expected sealed Task 0 five-fold partition')

    official_indices, _ = fit_calibration_indices(source, task_indices(TASK), 0.)
    official = {str(source.sample_ids[i]): i for i in official_indices}
    all_scores = set(partition['all_score_ids'])
    if len(all_scores) != len(partition['all_score_ids']) or not all_scores <= official.keys():
        raise ValueError('Partition does not contain unique official TRAIN score IDs')
    if mode == 'formal' and (len(official_indices) != FULL_PEOPLE or all_scores != official.keys()):
        raise ValueError('Formal partition does not include the full Task 0 TRAIN cohort')
    all_images = set(partition['all_image_ids'])
    if len(all_images) != len(partition['all_image_ids']) or all_images != {image_key(k) for k in all_scores}:
        raise ValueError('TRAIN image roster differs from the partition scored roster')
    visited = set()
    for part in records:
        holdout = set(part['holdout_images'])
        holdout_scores = {key for key in all_scores if image_key(key) in holdout}
        if (not holdout or not holdout <= all_images or len(holdout) != len(part['holdout_images'])
                or visited & holdout or set(part['holdout_score_ids']) != holdout_scores
                or len(part['holdout_score_ids']) != len(holdout_scores)
                or part['holdout_people'] != len(holdout_scores)
                or part['train_people'] != len(all_scores) - len(holdout_scores)):
            raise ValueError(f"Invalid whole-original role partition for fold {part['fold']}")
        visited |= holdout
    if visited != all_images:
        raise ValueError('Every Task 0 TRAIN original needs one held-out fold')

    holdout = set(records[fold]['holdout_images'])
    seen = all_images - holdout
    roles = {}
    for image in sorted({image_key(p) for p in source.sample_ids}):
        roles[image] = 'branch' if image in seen else 'fusion' if image in holdout else 'excluded'
    indices = [i for i in official_indices if str(source.sample_ids[i]) in all_scores
               and roles[image_key(source.sample_ids[i])] == 'branch']
    if len(indices) != records[fold]['train_people']:
        raise ValueError('Training complement does not replay the partition')
    return indices, roles, len(all_scores)


def write_identity(path, payload):
    if path.is_file():
        if read(path) != payload:
            raise ValueError(f'Existing Stage 1 provenance differs from this run: {path}')
        return
    write(path, payload)


def configuration(inputs, mode, fold, manifest, people, workers):
    smoke = mode == 'smoke'
    epochs, batch = (1, SMOKE_BATCH) if smoke else (FULL_EPOCHS, FULL_BATCH)
    reference_history = HISTORY_ROOT / 'history/task0.json'
    reference_config = HISTORY_ROOT / 'config.json'
    old = read(reference_config)
    branches = training.branch_configs(inputs)
    if (old['mode'] != 'sample_full' or old['smoke'] or old['seed'] != 1 or old['epochs'] != FULL_EPOCHS
            or old['batch_size'] != FULL_BATCH or old['precision'] != 'bf16' or old['branches'] != branches
            or old['clip_checkpoint'] != str(inputs.clip_checkpoint)):
        raise ValueError('Existing stage-one recipe disagrees with the full-TRAIN branch reference')
    budget = epoch_budget(read(reference_history), TASK, FULL_PEOPLE, FULL_EPOCHS, FULL_BATCH)
    if smoke:
        budget = dict(examples=people, updates=(people + batch - 1) // batch,
                      last_batch_size=1 + (people - 1) % batch)
    elif budget['examples'] != people:
        raise ValueError('Formal equal-update sampling must replay the full-TRAIN scoring count')

    return dict(version=2, deterministic_algorithms=True, mode='sample_holdout',
                image_split='task0_5fold_whole_original', branches_only=True, protect_branches=True,
                seed=1, epochs=epochs, tasks=1, batch_size=batch, micro_batch_size=batch, workers=workers,
                precision='bf16', smoke=smoke, clip_checkpoint=str(inputs.clip_checkpoint), branches=branches,
                clip_checkpoint_sha256=sha256_file(inputs.clip_checkpoint), fold=fold,
                folds_sha256=sha256_file(manifest),
                full_reference_config_sha256=sha256_file(reference_config),
                full_reference_history_sha256=sha256_file(reference_history),
                equal_updates=dict(mode='fold_complement_to_full_epoch_size', tasks={str(TASK): budget}))


def train(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('The replayed stage-one recipe requires a BF16 GPU')

    inputs = input_paths()
    source = build_joint_source(inputs, 'train')
    indices, roles, full_count = checked_partition(args.manifest, args.mode, args.fold, source)
    config = configuration(inputs, args.mode, args.fold, args.manifest, full_count, args.workers)
    root = args.output
    fold = read(args.manifest)['folds'][args.fold]
    branch = describe_cohort(source, indices, task_indices(TASK))
    if (branch['people'] != fold['train_people'] or branch['images'] != fold['train_images']
            or branch['positives'] != fold['train_positives'] or not branch['face_training_valid']):
        raise ValueError('The stage-one branch training cohort differs from its signed complement')
    heldout = dict(images=len(fold['holdout_images']), people=fold['holdout_people'],
                   positives=fold['holdout_positives'],
                   sample_id_sha256=hashlib.sha256('\n'.join(sorted(fold['holdout_score_ids'])).encode()).hexdigest())
    write_identity(root / 'config.json', config)
    write_identity(root / 'train_image_roles.json', roles)
    write_identity(root / 'cohorts/task0.json', dict(branch=branch, holdout=heldout))
    coverage = dict(count=branch['people'], face_training_valid=branch['face_training_valid'],
                    reliable_face=branch['reliable_face'], sample_id_sha256=branch['sample_id_sha256'])
    destination = root / 'compact_checkpoints/task0.pth'
    recovery = root / 'epoch_recovery/latest.pth'
    if destination.is_file():
        completed = training.read_state(destination, config, TASK)
        if (completed['coverage'] != coverage or len(completed['history']) != config['epochs']
                or read(root / 'history/task0.json') != dict(coverage=coverage, epochs=completed['history'])):
            raise ValueError('Existing completed checkpoint fails the training-cohort and history check')
        print(f'Fold {args.fold} already complete at {destination}', flush=True)
        return

    set_seed(config['seed'], tf32=True)
    model = training.make_model(config)
    model.activate_task(TASK)
    primary, adapters, optimizer, scheduler = training.optimizer_for_task(model, config, TASK)
    history = []
    if recovery.is_file():
        state = training.read_state(recovery, config, TASK)
        if state['coverage'] != coverage or len(state['history']) > config['epochs']:
            raise ValueError('TRAIN cohort or schedule changed since epoch recovery')
        training.restore(model, state, TASK)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        restore_rng(state['rng'])
        history = state['history']
        del state

    print(f'Fold {args.fold}: {branch["images"]} branch TRAIN originals, {branch["people"]} unique scored people, '
          f'{heldout["images"]} held-out originals. Equal update target {config["equal_updates"]}', flush=True)
    # The legacy audit expects its historical smoke 'extra' representation; the
    # fold sampler itself consumes the explicitly stored total examples.
    audit_config = {**config, 'equal_updates': {
        **config['equal_updates'], 'smoke_extra_examples': full_count - branch['people']}}
    for epoch in range(len(history) + 1, config['epochs'] + 1):
        row = training.train_epoch(model, source, indices, TASK, epoch, config, primary, adapters, optimizer, {})
        check_epoch_budget(TASK, epoch, audit_config, optimizer, scheduler, row)
        history.append(row)
        scheduler.step()
        state = dict(config=config, task=TASK, coverage=coverage, history=history, rng=rng_state(),
                     **training.snapshot(model))
        training.save_atomic(recovery, dict(**state, optimizer=optimizer.state_dict(),
                                            scheduler=scheduler.state_dict()))
        write(root / 'progress.json', {k: value for k, value in row.items() if k != 'sampling'})
        report = {k: value for k, value in row.items() if k != 'sampling'}
        report['sampling'] = {k: value for k, value in row['sampling'].items() if k != 'extra_indices'}
        print(json.dumps(report), flush=True)

    state = dict(config=config, task=TASK, coverage=coverage, history=history, rng=rng_state(), **training.snapshot(model))
    write(root / 'history/task0.json', dict(coverage=coverage, epochs=history))
    training.save_atomic(destination, state)
    print(f'Published Fold {args.fold} Task 0 checkpoint: {destination}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(FOLDS), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'stage1.lock').open('a') as mutex:
        fcntl.flock(mutex.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == '__main__':
    main()
