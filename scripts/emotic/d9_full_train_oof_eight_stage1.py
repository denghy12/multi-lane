"""Continue an audited Task 0 fold through all eight independent branch stages."""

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
from multi_lane.track_a.runner import TASK_SIZES, fit_calibration_indices, set_seed, task_indices
from scripts.emotic import run_d9_relation_training as training
from scripts.emotic.d9_a_eight_eval import require_digest
from scripts.emotic.d9_equal_update_budget import check_epoch_budget, epoch_budget
from scripts.emotic.d9_full_train_oof_stage1 import (
    FOLDS, FULL_BATCH, FULL_EPOCHS, HISTORY_ROOT, SMOKE_BATCH, write_identity)
from scripts.emotic.d9_sample_training import describe_cohort, image_key
from scripts.emotic.run_r1_frozen_cross_view import input_paths


def load_partition(path, mode, source, n_folds=FOLDS):
    partition = read(path)
    tasks = set(map(str, range(len(TASK_SIZES))))
    folds = partition['folds']
    if (partition['mode'] != mode or partition['seed'] != 1 or partition['n_folds'] != n_folds
            or partition['task_count'] != len(TASK_SIZES) or partition['task_sizes'] != list(TASK_SIZES)
            or set(partition['tasks']) != tasks or [row['fold'] for row in folds] != list(range(n_folds))
            or any(set(row['task_holdouts']) != tasks for row in folds)):
        raise ValueError('Expected one locked original-image assignment across all eight TRAIN tasks')
    assignment = {}
    for row in folds:
        for image in row['holdout_images']:
            if image in assignment:
                raise ValueError(f'Original appears in more than one fold: {image}')
            assignment[image] = row['fold']
    source_images = {image_key(person) for person in source.sample_ids}
    if (set(assignment) != set(partition['all_image_ids']) or len(assignment) != len(partition['all_image_ids'])
            or not set(assignment) <= source_images):
        raise ValueError('Global fold roster does not match official TRAIN originals')
    selected_by_task, union = [], set()
    for task in range(len(TASK_SIZES)):
        official, _ = fit_calibration_indices(source, task_indices(task), 0.)
        selected = partition['tasks'][str(task)]
        score_ids = set(selected['all_score_ids'])
        official_ids = {str(source.sample_ids[i]) for i in official}
        if (len(score_ids) != len(selected['all_score_ids']) or not score_ids <= official_ids
                or (mode == 'formal' and score_ids != official_ids)):
            raise ValueError(f'Task {task} score IDs differ from the selected official TRAIN cohort')
        images = {image_key(person) for person in score_ids}
        if (images != set(selected['all_image_ids']) or len(images) != len(selected['all_image_ids'])
                or not images <= assignment.keys() or selected['official_people'] != len(score_ids)
                or selected['official_images'] != len(images)):
            raise ValueError(f'Task {task} original roster and scored people disagree')
        for row in folds:
            record = row['task_holdouts'][str(task)]
            held = {person for person in score_ids if assignment[image_key(person)] == row['fold']}
            held_images = {image_key(person) for person in held}
            if (not held or len(held) >= len(score_ids) or held != set(record['holdout_score_ids'])
                    or len(held) != len(record['holdout_score_ids'])
                    or held_images != set(record['holdout_images'])
                    or len(held_images) != len(record['holdout_images'])
                    or record['holdout_people'] != len(held) or record['train_people'] != len(score_ids) - len(held)
                    or record['train_images'] != len(images) - len(held_images)):
                raise ValueError(f"Task {task} fold {row['fold']} changes the locked original assignment")
        selected_by_task.append([i for i in official if str(source.sample_ids[i]) in score_ids])
        union.update(images)
    if set(assignment) != union:
        raise ValueError('Global fold roster differs from the union of TRAIN task rosters')
    return partition, assignment, selected_by_task


def reference_configuration(inputs, args, partition, source, selected_by_task):
    smoke = args.mode == 'smoke'
    epochs, batch = (1, SMOKE_BATCH) if smoke else (FULL_EPOCHS, FULL_BATCH)
    branches = training.branch_configs(inputs)
    full_config = HISTORY_ROOT / 'config.json'
    old = read(full_config)
    if (old['mode'] != 'sample_full' or old['smoke'] or old['seed'] != 1 or old['epochs'] != FULL_EPOCHS
            or old['tasks'] != len(TASK_SIZES) or old['batch_size'] != FULL_BATCH or old['precision'] != 'bf16'
            or old['branches'] != branches or old['clip_checkpoint'] != str(inputs.clip_checkpoint)):
        raise ValueError('Existing stage-one recipe differs from the historical eight-task reference')
    references = {}
    for task, selected in enumerate(selected_by_task):
        history = HISTORY_ROOT / 'history' / f'task{task}.json'
        cohort = HISTORY_ROOT / 'cohorts' / f'task{task}.json'
        full_history, full_cohort = read(history), read(cohort)['branch']
        budget = epoch_budget(full_history, task, full_cohort['people'], FULL_EPOCHS, FULL_BATCH)
        if full_history['coverage']['sample_id_sha256'] != full_cohort['sample_id_sha256']:
            raise ValueError(f'Historical Task {task} coverage changed')
        if smoke:
            examples = len(selected)
            budget = dict(examples=examples, updates=(examples + batch - 1) // batch,
                          last_batch_size=1 + (examples - 1) % batch)
        elif describe_cohort(source, selected, task_indices(task)) != full_cohort:
            raise ValueError(f'Task {task} does not reproduce the historical full TRAIN cohort')
        references[str(task)] = dict(**budget, full_history_sha256=sha256_file(history),
                                     full_cohort_sha256=sha256_file(cohort))
    require_digest(args.task0_root / 'validation_seal.json', partition['prior_task0_seal_sha256'])
    require_digest(args.task0_root / 'folds.json', partition['prior_task0_folds_sha256'])
    old_capture = f'capture/fold{args.fold}/train.json'
    require_digest(args.task0_root / old_capture, read(args.task0_root / 'validation_seal.json')['files'][old_capture])
    predecessor = read(args.task0_root / old_capture)['identity']
    if (predecessor['task'] != 0 or predecessor['split'] != 'train' or predecessor['mode'] != args.mode
            or predecessor['fold'] != args.fold or predecessor['folds_sha256'] != partition['prior_task0_folds_sha256']):
        raise ValueError('The sealed Task 0 branch endpoint belongs to a different fold or protocol')
    return dict(version=2, deterministic_algorithms=True, mode='sample_holdout',
                image_split='eight_task_5fold_whole_original', branches_only=True, protect_branches=True,
                seed=1, epochs=epochs, tasks=len(TASK_SIZES), batch_size=batch, micro_batch_size=batch,
                workers=args.workers, precision='bf16', smoke=smoke, clip_checkpoint=str(inputs.clip_checkpoint),
                branches=branches, clip_checkpoint_sha256=sha256_file(inputs.clip_checkpoint),
                fold=args.fold, folds_sha256=sha256_file(args.manifest),
                full_reference_config_sha256=sha256_file(full_config),
                task0_source=dict(branch_files=predecessor['branch_files'],
                                  source_seal_sha256=partition['prior_task0_seal_sha256'],
                                  source_folds_sha256=partition['prior_task0_folds_sha256']),
                equal_updates=dict(mode='fold_complement_to_full_epoch_size', tasks=references))


def task_population(source, selected, roles, partition_record, task):
    classes = task_indices(task)
    indices = [i for i in selected if roles[image_key(source.sample_ids[i])] == 'branch']
    withheld = [i for i in selected if roles[image_key(source.sample_ids[i])] == 'fusion']
    branch, holdout = [describe_cohort(source, sample, classes) for sample in (indices, withheld)]
    if (len(indices) + len(withheld) != len(selected)
            or branch['people'] != partition_record['train_people'] or branch['images'] != partition_record['train_images']
            or branch['positives'] != partition_record['train_positives'] or not branch['face_training_valid']
            or holdout['people'] != partition_record['holdout_people']
            or holdout['images'] != len(partition_record['holdout_images'])
            or holdout['positives'] != partition_record['holdout_positives']):
        raise ValueError(f'Task {task} training complement differs from the original-level fold manifest')
    scoped_holdout = dict(images=holdout['images'], people=holdout['people'], positives=holdout['positives'],
                          sample_id_sha256=hashlib.sha256('\n'.join(sorted(
                              str(source.sample_ids[i]) for i in withheld)).encode()).hexdigest())
    coverage = dict(count=branch['people'], face_training_valid=branch['face_training_valid'],
                    reliable_face=branch['reliable_face'], sample_id_sha256=branch['sample_id_sha256'])
    return indices, dict(branch=branch, holdout=scoped_holdout), coverage


def adopt_task0(root, old_root, config, roles, cohort, coverage):
    path = root / 'compact_checkpoints/task0.pth'
    checkpoint = 'compact_checkpoints/task0.pth'
    old_files = config['task0_source']['branch_files']
    for name in ('config.json', 'train_image_roles.json', checkpoint, 'cohorts/task0.json', 'history/task0.json'):
        require_digest(old_root / name, old_files[name])
    earlier = read(old_root / 'config.json')
    matching = ('branches', 'clip_checkpoint', 'clip_checkpoint_sha256', 'seed', 'epochs', 'batch_size',
                'micro_batch_size', 'precision', 'smoke', 'fold', 'branches_only', 'protect_branches')
    if (any(earlier[key] != config[key] for key in matching)
            or earlier['folds_sha256'] != config['task0_source']['source_folds_sha256']
            or read(old_root / 'cohorts/task0.json') != cohort):
        raise ValueError('Reused Task 0 checkpoint has a different training cohort or branch recipe')
    old_roles = read(old_root / 'train_image_roles.json')
    if (set(old_roles) != set(roles)
            or any(roles[image] != role for image, role in old_roles.items() if role != 'excluded')):
        raise ValueError('Extending Task 0 would change a previously seen or withheld original role')
    old_history = read(old_root / 'history/task0.json')
    if old_history['coverage'] != coverage:
        raise ValueError('Reused Task 0 history covers different training people')
    # The reference history reports the equal-update exposure count; checkpoint
    # coverage records the true number of distinct pictures' people.
    budget = config['equal_updates']['tasks']['0']
    observed = epoch_budget(dict(epochs=old_history['epochs'], coverage=dict(count=budget['examples'])),
                            0, budget['examples'], config['epochs'], config['batch_size'])
    if any(observed[key] != budget[key] for key in observed):
        raise ValueError('Reused Task 0 history does not match the equal-update protocol')
    proof_path = root / 'task0_reuse.json'
    if path.is_file() and proof_path.is_file():
        proof = read(proof_path)
        require_digest(path, proof['repacked_checkpoint_sha256'])
        if proof['source_checkpoint_sha256'] != old_files[checkpoint]:
            raise ValueError('Cached Task 0 copy points to a different source')
    else:
        state = training.read_state(old_root / checkpoint, earlier, 0)
        if (state['coverage'] != coverage or state['history'] != old_history['epochs']
                or 'gates' in state or set(state['branches']) != set(config['branches'])):
            raise ValueError('Sealed Task 0 tensor snapshot is incompatible with its cohort history')
        # Repack only metadata so the standard evaluation loader can check the
        # new configuration at every stage, keeping original tensors and RNG.
        training.save_atomic(path, dict(state, config=config))
        write_identity(proof_path, dict(source_checkpoint_sha256=old_files[checkpoint],
                                       repacked_checkpoint_sha256=sha256_file(path)))
    write_identity(root / 'history/task0.json', old_history)


def train(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('The replayed stage-one recipe requires a BF16 GPU')
    inputs = input_paths()
    source = build_joint_source(inputs, 'train')
    partition, assignment, selected = load_partition(args.manifest, args.mode, source)
    roles = {image: ('excluded' if image not in assignment else
                     'fusion' if assignment[image] == args.fold else 'branch')
             for image in sorted({image_key(s) for s in source.sample_ids})}
    config = reference_configuration(inputs, args, partition, source, selected)
    populations = [task_population(source, chosen, roles,
                                  partition['folds'][args.fold]['task_holdouts'][str(task)], task)
                   for task, chosen in enumerate(selected)]
    root = args.output
    write_identity(root / 'config.json', config)
    write_identity(root / 'train_image_roles.json', roles)
    for task, (_, cohort, _) in enumerate(populations):
        write_identity(root / 'cohorts' / f'task{task}.json', cohort)
    adopt_task0(root, args.task0_root / 'branches' / f'fold{args.fold}', config, roles, *populations[0][1:])
    fit_stages(root, source, config, populations, args.fold, config['tasks'])


def fit_stages(root, source, config, populations, fold, stop, expected_sampling=None):
    """Train a contiguous prefix, optionally from scratch, with epoch recovery."""
    checkpoint_dir = root / 'compact_checkpoints'
    recovery = root / 'epoch_recovery/latest.pth'
    completion = 'training_complete.json' if stop == config['tasks'] else f'prefix_{stop}_complete.json'
    completed = [task for task in range(stop) if (checkpoint_dir / f'task{task}.pth').is_file()]
    if completed != list(range(len(completed))):
        raise RuntimeError('Completed fold Task checkpoints are not contiguous')
    if len(completed) == stop:
        write_identity(root / completion, dict(status='complete', tasks=completed, fold=fold))
        return
    set_seed(config['seed'], tf32=True)
    model = training.make_model(config)
    if completed:
        final_task = completed[-1]
        state = training.read_state(checkpoint_dir / f'task{final_task}.pth', config, final_task)
        if (state['coverage'] != populations[final_task][2] or len(state['history']) != config['epochs']
                or read(root / 'history' / f'task{final_task}.json')
                != dict(coverage=state['coverage'], epochs=state['history'])):
            raise ValueError(f'Completed checkpoint for Task {final_task} differs from its expected cohort or history')
        training.restore(model, state, final_task)
        restore_rng(state['rng'])
        del state
        print(f'Fold {fold}, mode={args.mode}, starting after Task {final_task}', flush=True)
    for task in range(len(completed), stop):
        indices, cohort, coverage = populations[task]
        model.activate_task(task)
        primary, adapters, optimizer, scheduler = training.optimizer_for_task(model, config, task)
        history = []
        if recovery.is_file():
            state = training.read_state(recovery, config)
            if state['task'] == task:
                if state['coverage'] != coverage or len(state['history']) > config['epochs']:
                    raise ValueError(f'Task {task} TRAIN cohort or schedule changed since epoch recovery')
                training.restore(model, state, task)
                optimizer.load_state_dict(state['optimizer'])
                scheduler.load_state_dict(state['scheduler'])
                restore_rng(state['rng'])
                history = state['history']
            elif state['task'] != task - 1:
                raise RuntimeError('Epoch recovery is outside the completed task chain')
            del state
        budget = config['equal_updates']['tasks'][str(task)]
        audit_config = {**config, 'equal_updates': {
            **config['equal_updates'], 'smoke_extra_examples': budget['examples'] - len(indices)}}
        print(f'Fold {fold} Task {task}: {len(indices)} distinct TRAIN people, '
              f'{cohort["holdout"]["images"]} held-out originals, {budget["updates"]} updates per epoch', flush=True)
        for epoch in range(len(history) + 1, config['epochs'] + 1):
            row = training.train_epoch(model, source, indices, task, epoch, config, primary, adapters, optimizer, {})
            check_epoch_budget(task, epoch, audit_config, optimizer, scheduler, row)
            if expected_sampling is not None:
                if row['sampling'] != expected_sampling[task][epoch-1]['sampling']:
                    raise ValueError(f'Task {task} epoch {epoch} sampling differs from Fold 0')
                row['peak_reserved_mib'] = torch.cuda.max_memory_reserved()/2**20
            history.append(row)
            scheduler.step()
            state = dict(config=config, task=task, coverage=coverage, history=history, rng=rng_state(),
                         **training.snapshot(model))
            training.save_atomic(recovery, dict(**state, optimizer=optimizer.state_dict(),
                                                scheduler=scheduler.state_dict()))
            progress = {key: value for key, value in row.items() if key != 'sampling'}
            write(root / 'progress.json', progress)
            progress['sampling'] = {key: value for key, value in row['sampling'].items() if key != 'extra_indices'}
            print(json.dumps(progress), flush=True)
        state = dict(config=config, task=task, coverage=coverage, history=history, rng=rng_state(),
                     **training.snapshot(model))
        write_identity(root / 'history' / f'task{task}.json', dict(coverage=coverage, epochs=history))
        training.save_atomic(checkpoint_dir / f'task{task}.pth', state)
        print(f'Published fold {fold} checkpoint at Task {task}', flush=True)
        del state, optimizer, scheduler
    write_identity(root / completion, dict(status='complete', tasks=list(range(stop)),
                                                         fold=fold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(FOLDS), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task0-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'stage1.lock').open('a') as mutex:
        fcntl.flock(mutex.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == '__main__':
    main()
