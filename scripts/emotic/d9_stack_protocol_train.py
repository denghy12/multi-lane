"""Train a full-TRAIN or an original-held-out branch triplet under the active protocol."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import torch

from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit import restore_rng, rng_state
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.runner import TASK_SIZES, set_seed, task_indices
from scripts.emotic import run_d9_relation_training as training
from scripts.emotic.d9_equal_update_budget import check_epoch_budget
from scripts.emotic.d9_full_train_oof_eight_stage1 import load_partition, task_population
from scripts.emotic.d9_full_train_oof_stage1 import FOLDS, FULL_BATCH, FULL_EPOCHS, SMOKE_BATCH, write_identity
from scripts.emotic.d9_sample_training import describe_cohort, image_key
from scripts.emotic.d9_stack_protocol import SCHEDULES
from scripts.emotic.d9_stack_protocol_train_partition import make_manifest
from scripts.emotic.run_r1_frozen_cross_view import input_paths


def config_for(args, inputs, selected, manifest):
    smoke = args.mode == 'smoke'
    batch = SMOKE_BATCH if smoke else FULL_BATCH
    budgets = {}
    for task, rows in enumerate(selected):
        n = len(rows)
        budgets[str(task)] = dict(examples=n, updates=(n + batch - 1) // batch, last_batch_size=(n - 1) % batch + 1)
    return dict(version=2, mode='sample_full' if args.arm == 'full' else 'sample_holdout',
                protocol=args.protocol, task_sizes=list(TASK_SIZES), arm=args.arm, seed=1, smoke=smoke,
                tasks=len(TASK_SIZES), precision='bf16', epochs=1 if smoke else FULL_EPOCHS,
                deterministic_algorithms=True, branches_only=True, protect_branches=True, workers=args.workers,
                batch_size=batch, micro_batch_size=batch, clip_checkpoint=str(inputs.clip_checkpoint),
                clip_checkpoint_sha256=sha256_file(inputs.clip_checkpoint), branches=training.branch_configs(inputs),
                folds_sha256=sha256_file(manifest), equal_updates=dict(mode='match_full_epoch_size', tasks=budgets))


def train(args, source, inputs):
    manifest = args.root / 'folds.json'
    partition, assignment, selected = load_partition(manifest, args.mode, source)
    if partition['protocol'] != args.protocol:
        raise ValueError('TRAIN fold assignment uses a different protocol')
    fold = None if args.arm == 'full' else int(args.arm[4:])
    roles = {image: ('excluded' if image not in assignment else 'fusion' if assignment[image] == fold
                     else 'branch') for image in sorted({image_key(person) for person in source.sample_ids})}
    root = args.root / 'branches' / args.arm
    config = config_for(args, inputs, selected, manifest)
    no_cvc = args.protocol == 'b5nocvc'
    if no_cvc:
        from scripts.emotic.d9_k7_nocvc import configure, check_native, cached_inputs
        configure(config)
    legacy = args.protocol == 'b5legacy'
    if legacy:
        from scripts.emotic.d9_k7_legacy_train import Training, use_legacy_pixels
        use_legacy_pixels(source, inputs, True)
        config.update(precision='fp16', dynamic_loss_scaling=True, initialization_threads=72,
                      input_normalization='none', batch_stream='legacy_full',
                      initialization_sha256=sha256_file(args.root.parent/'init.pt'))
    write_identity(root / 'config.json', config)
    write_identity(root / 'train_image_roles.json', roles)
    populations = []
    for task, rows in enumerate(selected):
        if fold is None:
            branch = describe_cohort(source, rows, task_indices(task))
            coverage = {k: branch[k] for k in ('face_training_valid', 'reliable_face', 'sample_id_sha256')}
            coverage['count'] = len(rows)
            cohort = dict(branch=branch)
        else:
            held = partition['folds'][fold]['task_holdouts'][str(task)]
            rows, cohort, coverage = task_population(source, rows, roles, held, task)
        populations.append((rows, coverage))
        write_identity(root / 'cohorts' / f'task{task}.json', cohort)

    final = root / 'compact_checkpoints'
    recovery = root / 'epoch_recovery/latest.pth'
    completed = [t for t in range(len(TASK_SIZES)) if (final / f'task{t}.pth').is_file()]
    if completed != list(range(len(completed))):
        raise ValueError('A stage is missing from the completed checkpoint chain')
    if not legacy and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 training requires a supported GPU')
    set_seed(1, tf32=True)
    model = training.make_model(config)
    if no_cvc:
        check_native(model)
        if args.prefetch:
            source, training.DataLoader = cached_inputs(source, populations, args.prefetch, args.workers)
    if tuple(model.task_sizes) != tuple(SCHEDULES[args.protocol]):
        raise RuntimeError('Model task heads differ from the requested class schedule')
    driver = Training(model, source, populations, args) if legacy else None
    if completed:
        task = completed[-1]
        state = training.read_state(final / f'task{task}.pth', config, task)
        if (state['coverage'] != populations[task][1] or len(state['history']) != config['epochs']
                or read(root / 'history' / f'task{task}.json') != dict(coverage=state['coverage'], epochs=state['history'])):
            raise ValueError('Completed task differs from its recorded cohort or history')
        training.restore(model, state, task)
        restore_rng(state['rng'])
        del state

    for task in range(len(completed), len(TASK_SIZES)):
        rows, coverage = populations[task]
        model.activate_task(task)
        primary, adapters, optimizer, scheduler = training.optimizer_for_task(model, config, task)
        if legacy:
            scaler = torch.cuda.amp.GradScaler()
        history = []
        if recovery.is_file():
            state = training.read_state(recovery, config)
            if state['task'] == task:
                history = state['history']
                if state['coverage'] != coverage or len(history) > config['epochs']:
                    raise ValueError('Recovery changed training population or epoch count')
                training.restore(model, state, task)
                optimizer.load_state_dict(state['optimizer'])
                scheduler.load_state_dict(state['scheduler'])
                if legacy:
                    scaler.load_state_dict(state['scaler'])
                restore_rng(state['rng'])
            elif state['task'] != task - 1:
                raise ValueError('Recovery is outside the completed task chain')
            del state
        budget = config['equal_updates']['tasks'][str(task)]
        audit = {**config, 'equal_updates': {**config['equal_updates'],
                                             'smoke_extra_examples': budget['examples'] - len(rows)}}
        print(f'{args.protocol}/{args.mode}/{args.arm} task={task} train_people={len(rows)} '
              f'epoch_people={budget["examples"]} epoch_updates={budget["updates"]}', flush=True)
        for epoch in range(len(history) + 1, config['epochs'] + 1):
            if legacy:
                row = driver.epoch(rows, task, epoch, config, primary, adapters, optimizer, scaler)
            else:
                row = training.train_epoch(model, source, rows, task, epoch, config, primary, adapters, optimizer, {})
            check_epoch_budget(task, epoch, audit, optimizer, scheduler, row)
            history.append(row)
            scheduler.step()
            state = dict(config=config, task=task, coverage=coverage, history=history,
                         rng=rng_state(), **training.snapshot(model))
            if legacy:
                state['scaler'] = scaler.state_dict()
            training.save_atomic(recovery, dict(**state, optimizer=optimizer.state_dict(),
                                                scheduler=scheduler.state_dict()))
            progress = {key: val for key, val in row.items() if key != 'sampling'}
            write(root / 'progress.json', progress)
            print(json.dumps(progress), flush=True)
        state = dict(config=config, task=task, coverage=coverage, history=history,
                     rng=rng_state(), **training.snapshot(model))
        write_identity(root / 'history' / f'task{task}.json', dict(coverage=coverage, epochs=history))
        training.save_atomic(final / f'task{task}.pth', state)
        del state, optimizer, scheduler
    write_identity(root / 'training_complete.json',
                   dict(status='complete', arm=args.arm, protocol=args.protocol, tasks=len(TASK_SIZES)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('partition', 'train'))
    parser.add_argument('--arm', choices=['full', *(f'fold{i}' for i in range(FOLDS))])
    parser.add_argument('--protocol', choices=list(SCHEDULES), required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--prefetch', type=int, choices=(0, 3, 6, 12, 24), default=0)
    args = parser.parse_args()
    if args.prefetch and args.protocol not in ('b5legacy', 'b5nocvc'):
        from torch.utils.data import DataLoader
        from scripts.emotic.d9_tenfold_prefetch import PrefetchedLoader
        def loader(*a, **kw):
            torch.cuda.empty_cache()
            return PrefetchedLoader(DataLoader(*a, **kw), args.prefetch)
        training.DataLoader = loader
        print('GPU input lookahead batches:', args.prefetch, flush=True)
    if tuple(TASK_SIZES) != tuple(SCHEDULES[args.protocol]):
        raise ValueError('Use the isolated d9_stack_protocol entry point to install the requested schedule')
    if args.action == 'train' and not args.arm:
        parser.error('--arm is required when training')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    inputs = input_paths()
    source = build_joint_source(inputs, 'train')
    directory = args.root if args.action == 'partition' else args.root / 'branches' / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'stage1.lock').open('a') as lock:
        # A separate GPU may be training this arm for the main queue.
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if args.action == 'train' and (directory/'training_complete.json').exists():
            print('Already completed by another worker', args.protocol, args.arm, flush=True)
            return
        if args.action == 'partition':
            if args.protocol in ('b5legacy', 'b5nocvc'):
                from scripts.emotic.d9_k7_legacy_train import partition
                partition(args, inputs, source)
                return
            result = make_manifest(source, args.protocol, args.mode)
            write_identity(args.root / 'folds.json', result)
            print(args.protocol, args.mode, 'TRAIN originals:', len(result['all_image_ids']),
                  'current task people:', [r['official_people'] for r in result['tasks'].values()], flush=True)
        else:
            try:
                train(args, source, inputs)
            except torch.cuda.OutOfMemoryError as exc:
                print('CUDA OOM, retry from saved epoch:', exc, flush=True)
                raise SystemExit(75)


if __name__ == '__main__':
    main()
