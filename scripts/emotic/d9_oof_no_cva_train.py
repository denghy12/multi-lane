"""Eight-task native Person/Face fit with the signed Full endpoint for each fold."""
import argparse
import fcntl
import os
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit import compact, restore_rng, rng_state
from multi_lane.track_a.r1_crossvit_experiment import model_from_config, read, single_thread_worker, write
from multi_lane.track_a.runner import (
    TASK_SIZES, build_optimizer_groups, compute_asymmetric_training_loss,
    compute_training_loss, set_seed, task_indices,
)
from scripts.emotic.d9_a_eight_eval import require_digest
from scripts.emotic.d9_equal_update_budget import check_epoch_budget
from scripts.emotic.d9_equal_update_sampler import EqualUpdateSampler
from scripts.emotic.d9_full_train_oof_eight_stage1 import load_partition, task_population
from scripts.emotic.d9_full_train_oof_stage1 import FOLDS, FULL_BATCH, FULL_EPOCHS, HISTORY_ROOT, SMOKE_BATCH, write_identity
from scripts.emotic.d9_sample_training import describe_cohort, image_key
from scripts.emotic.run_d9_relation_training import read_state, save_atomic
from scripts.emotic.run_r1_frozen_cross_view import input_paths


LEARNED = ('person', 'face')


class PairData(Dataset):
    """Keep the three historical random draws in order, sending only two tensors to the GPU."""
    def __init__(self, source, indices, classes):
        self.source, self.indices, self.classes = source, indices, classes

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        source = self.source
        i = self.indices[position]
        with Image.open(source.file_paths[i]) as original:
            full = original.convert('RGB')
        person = source._crop_person(full, source.body_bboxes[i])
        face = source._crop_face(full, i)
        # Evaluation transforms for sender views in JointEMOTIC are deterministic.
        # The supervised Full augmentation still advances the historical worker stream.
        source.transforms_by_view['full'][0](full)
        person = source.transforms_by_view['person'][0](person)
        face = source.transforms_by_view['face'][0](face)
        target = torch.tensor([c in source.targets[i] for c in self.classes], dtype=torch.float32)
        return person, face, target, bool(source.face_training_valid[i]), bool(source.face_reliable[i])


def make_pair(config):
    models = torch.nn.ModuleDict()
    for name in LEARNED:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(config['seed'])
            model = model_from_config(config['branches'][name], Path(config['clip_checkpoint']))
        if name == 'face':
            model.visual_encoder = models['person'].visual_encoder
        models[name] = model
    return models


def restore_pair(models, state):
    for name in LEARNED:
        mismatch = models[name].load_state_dict(state['branches'][name], strict=False)
        if mismatch.unexpected_keys or any(not key.startswith('visual_encoder.') for key in mismatch.missing_keys):
            raise ValueError(f'Incompatible native {name} state at task {state["task"]}')
        models[name].restore_task(state['task'])
    restore_rng(state['rng'])


def native_update(batch, models, groups, optimizer, classes, precision):
    p, f, y, valid, _ = batch
    y = y.cuda(non_blocking=True)
    mask = valid.cuda(non_blocking=True)
    has_valid = bool(valid.any())
    optimizer.zero_grad(set_to_none=True)
    bces, asls = [], []
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
        for name, x in zip(LEARNED, (p, f)):
            if name == 'face' and not has_valid:
                continue
            # Native R1Receiver reads a tensor from its own crop. Passing the original
            # joint dictionary would silently select its Full image for both receivers.
            logits = models[name].lane_logits(x.cuda(non_blocking=True), all_seen_lanes=False)[:, 0]
            target = y
            if name == 'face':
                logits, target = logits[mask], y[mask]
            bces.append(compute_training_loss(logits, target, classes, 1., 'legacy_full_zero'))
            asls.append(compute_asymmetric_training_loss(logits, target, classes, 1., 'legacy_full_zero'))
        bce, asl = sum(bces), sum(asls)
    primary, adapters = groups
    torch.autograd.backward(bce, inputs=primary, retain_graph=True)
    torch.autograd.backward(asl, inputs=adapters)
    norms = torch._foreach_norm([p.grad for p in (*primary, *adapters) if p.grad is not None])
    if not torch.stack([*norms, bce.detach(), asl.detach()]).isfinite().all():
        raise FloatingPointError('Nonfinite native branch gradient or objective')
    optimizer.step()
    return float(bce.detach()), float(asl.detach())


def train_epoch(models, source, indices, config, task, epoch, optimizer, groups, budget):
    task_seed = config['seed'] + task * 10000
    set_seed(task_seed + epoch, tf32=True)
    generator = torch.Generator().manual_seed(task_seed + epoch)
    classes = task_indices(task)
    data = PairData(source, indices, classes)
    sampler = (EqualUpdateSampler(len(data), budget['examples'], config['batch_size'], generator, task_seed, epoch)
               if config['fold'] != 'deploy' else None)
    loader = DataLoader(data, batch_size=config['batch_size'], sampler=sampler, shuffle=sampler is None,
                        num_workers=config['workers'], generator=generator, pin_memory=True,
                        worker_init_fn=single_thread_worker, prefetch_factor=1)
    models.train()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    seen = valid = reliable = retries = 0
    bce = asl = 0.
    for batch in loader:
        try:
            losses = native_update(batch, models, groups, optimizer, classes, 'bf16')
        except FloatingPointError:
            retries += 1
            losses = native_update(batch, models, groups, optimizer, classes, 'fp32')
        bce += losses[0]
        asl += losses[1]
        seen += len(batch[2])
        valid += int(batch[3].sum())
        reliable += int(batch[4].sum())
    if seen != budget['examples'] or len(loader) != budget['updates']:
        raise ValueError('Native training missed its reference epoch budget')
    row = dict(task=task, epoch=epoch, examples=seen, updates=len(loader), valid_face=valid, reliable_face=reliable,
               skipped=0, fp32_retries=retries, seconds=time.monotonic()-start,
               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
               mean_batch_losses=dict(branch_bce_sum=bce/len(loader), adapter_asl_sum=asl/len(loader)))
    if sampler is not None:
        row['sampling'] = sampler.audit
    return row


def reference_files(args, role, source_root, old, seal):
    if role == 'deploy':
        if old['mode'] != 'sample_full' or old['smoke'] or old['epochs'] != FULL_EPOCHS:
            raise ValueError('Expected archived full-TRAIN sample_full deployment reference')
        result = {}
        for task in range(len(TASK_SIZES)):
            protocol = read(source_root / 'evaluation' / 'val' / f'task{task}.json')['protocol']
            if (protocol['task'] != task or protocol['smoke'] or protocol['split'] != 'val'
                    or protocol['config_sha256'] != sha256_file(source_root / 'config.json')):
                raise ValueError('Unexpected deployment reference protocol')
            result[str(task)] = protocol['checkpoint_sha256']
        return result
    filename = f'capture/fold{role}/val.json'
    require_digest(args.reference / filename, seal['files'][filename])
    identity = read(args.reference / filename)['identity']
    if (old['mode'] != 'sample_holdout' or old['fold'] != role or identity['fold'] != role
            or old['folds_sha256'] != seal['files']['folds.json'] or old['smoke'] != (args.mode == 'smoke')):
        raise ValueError('Expected a matching sealed eight-task fold')
    require_digest(source_root / 'config.json', identity['branch_files']['config.json'])
    return {str(t): identity['branch_files'][f'compact_checkpoints/task{t}.pth'] for t in range(len(TASK_SIZES))}


def prepare(args, source, inputs):
    role = 'deploy' if args.fold == 'deploy' else int(args.fold)
    seal = read(args.reference / 'validation_seal.json')
    require_digest(args.reference / 'folds.json', seal['files']['folds.json'])
    require_digest(args.out / 'folds.json', seal['files']['folds.json'])
    manifest, assignment, selected = load_partition(args.out / 'folds.json', args.mode, source)
    fold_name = 'deploy' if role == 'deploy' else f'fold{role}'
    source_root = HISTORY_ROOT if role == 'deploy' else args.reference / 'branches' / fold_name
    old = read(source_root / 'config.json')
    if old['seed'] != 1 or old['precision'] != 'bf16' or old['clip_checkpoint'] != str(inputs.clip_checkpoint):
        raise ValueError('Unexpected historical backbone or branch recipe')
    source_shas = reference_files(args, role, source_root, old, seal)
    branches = {name: dict(values) for name, values in old['branches'].items()}
    for name in LEARNED:
        if branches[name]['r1_receiver'] != name or branches[name]['r1_frozen_mode'] != 'patch':
            raise ValueError(f'Expected the original cross-view {name} branch')
        branches[name].update(r1_kind='native', r1_frozen_mode=None)
    if branches['full']['r1_kind'] != 'native':
        raise ValueError('Expected native Full reference')
    roles = {image: ('excluded' if image not in assignment else
                     'fusion' if assignment[image] == role else 'branch')
             for image in sorted({image_key(p) for p in source.sample_ids})}
    batch = SMOKE_BATCH if args.mode == 'smoke' else FULL_BATCH
    cfg = dict(version=2, seed=1, smoke=args.mode == 'smoke', tasks=len(TASK_SIZES), fold=role,
               mode='sample_full' if role == 'deploy' else 'sample_holdout',
               image_split='all_train' if role == 'deploy' else 'eight_task_5fold_whole_original',
               branches_only=True, protect_branches=True, epochs=1 if args.mode == 'smoke' else FULL_EPOCHS,
               batch_size=batch, micro_batch_size=batch, workers=args.workers, precision='bf16',
               primary_loss='BCE', adapter_loss='ASL', training_loss_mode='legacy_full_zero',
               asl_gamma_neg=9.8, asl_gamma_pos=0., asl_clip=.05, temperature=1.,
               optimizer='Adam', lr=.0125, adapter_lr=.0004, weight_decay=0., scheduler='cosine_per_task',
               clip_checkpoint=str(inputs.clip_checkpoint), clip_checkpoint_sha256=sha256_file(inputs.clip_checkpoint),
               branches=branches, learned_views=list(LEARNED), reused_full_root=str(source_root),
               full_sources_sha256=source_shas, folds_sha256=seal['files']['folds.json'],
               trainer_sha256=sha256_file(Path(__file__)))
    populations, budgets = [], {}
    for t, rows in enumerate(selected):
        if role == 'deploy':
            stat = describe_cohort(source, rows, task_indices(t))
            rec = dict(branch=stat)
            coverage = dict(count=len(rows), sample_id_sha256=stat['sample_id_sha256'],
                            reliable_face=stat['reliable_face'], face_training_valid=stat['face_training_valid'])
            if not cfg['smoke'] and stat != read(source_root / 'cohorts' / f'task{t}.json')['branch']:
                raise ValueError(f'Full deployment training cohort differs for task {t}')
            indices = rows
        else:
            indices, rec, coverage = task_population(source, rows, roles, manifest['folds'][role]['task_holdouts'][str(t)], t)
            if rec != read(source_root / 'cohorts' / f'task{t}.json'):
                raise ValueError(f'Fold complement differs for task {t}')
        budget = dict(examples=len(rows), updates=(len(rows)+batch-1)//batch,
                      last_batch_size=1+(len(rows)-1)%batch)
        if role != 'deploy' and any(old['equal_updates']['tasks'][str(t)][k] != v for k, v in budget.items()):
            raise ValueError(f'Fold sampling budget differs for task {t}')
        budgets[str(t)] = budget
        populations.append((indices, rec, coverage))
    if role != 'deploy':
        cfg['equal_updates'] = dict(mode='fold_complement_to_full_epoch_size', tasks=budgets)
        if roles != read(source_root / 'train_image_roles.json'):
            raise ValueError('Global fold training roles changed')
    return cfg, populations, budgets, roles, old


def fit(args, root):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('The historical training recipe requires a BF16 GPU')
    inputs = input_paths()
    source = build_joint_source(inputs, 'train')
    config, population, budgets, roles, old_config = prepare(args, source, inputs)
    write_identity(root / 'config.json', config)
    write_identity(root / 'train_image_roles.json', roles)
    for task, (_, cohort, _) in enumerate(population):
        write_identity(root / 'cohorts' / f'task{task}.json', cohort)
    paths = [root / 'compact_checkpoints' / f'task{t}.pth' for t in range(len(TASK_SIZES))]
    completed = [t for t, path in enumerate(paths) if path.is_file()]
    if completed != list(range(len(completed))):
        raise ValueError('Incomplete checkpoint prefix')
    set_seed(1, tf32=True)
    models = make_pair(config)
    if completed:
        last = completed[-1]
        state = read_state(paths[last], config, last)
        if (state['reused_full_checkpoint_sha256'] != config['full_sources_sha256'][str(last)]
                or state['coverage'] != population[last][2] or len(state['history']) != config['epochs']
                or read(root/'history'/f'task{last}.json') != dict(coverage=state['coverage'], epochs=state['history'])):
            raise ValueError('Last complete checkpoint does not match its reference or history')
        restore_pair(models, state)
    recovery = root / 'epoch_recovery' / 'latest.pth'
    source_root = Path(config['reused_full_root'])
    for task in range(len(completed), len(paths)):
        indices, _, coverage = population[task]
        old_file = source_root / 'compact_checkpoints' / f'task{task}.pth'
        full_sha = config['full_sources_sha256'][str(task)]
        require_digest(old_file, full_sha)
        borrowed = read_state(old_file, old_config, task)['branches']['full']
        ref = read(source_root/'history'/f'task{task}.json')
        primary, adapter, groups = [], [], []
        for branch in models.values():
            branch.activate_task(task)
            p, a, g = build_optimizer_groups(branch, 0., adapter_learning_rate=.0004)
            primary.extend(p)
            adapter.extend(a)
            groups.extend(g)
        optimizer = torch.optim.Adam(groups, lr=.0125, weight_decay=0.)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
        history = []
        if recovery.is_file():
            state = read_state(recovery, config)
            if state['task'] == task:
                if state['coverage'] != coverage or len(state['history']) > config['epochs']:
                    raise ValueError('Epoch recovery has different training coverage')
                restore_pair(models, state)
                optimizer.load_state_dict(state['optimizer'])
                scheduler.load_state_dict(state['scheduler'])
                history = state['history']
            elif state['task'] != task-1:
                raise ValueError('Recovery lies outside the completed task prefix')
        for epoch in range(len(history)+1, config['epochs']+1):
            budget = budgets[str(task)]
            row = train_epoch(models, source, indices, config, task, epoch, optimizer, (primary, adapter), budget)
            if config['fold'] != 'deploy':
                audit = dict(config, equal_updates=dict(tasks=budgets, smoke_extra_examples=budget['examples']-len(indices)))
                check_epoch_budget(task, epoch, audit, optimizer, scheduler, row)
                if row['sampling'] != ref['epochs'][epoch-1]['sampling']:
                    raise ValueError(f'Task {task} epoch {epoch}: fold person order or supplement changed')
            if config['fold'] != 'deploy' or not config['smoke']:
                counts = ('examples','updates','valid_face','reliable_face')
                if any(row[k] != ref['epochs'][epoch-1][k] for k in counts):
                    raise ValueError('Training update, exposed people, or valid-face counts differ from reference')
            scheduler.step()
            history.append(row)
            state = dict(config=config, task=task, history=history, coverage=coverage,
                         rng=rng_state(), branches={v: compact(models[v]) for v in LEARNED})
            save_atomic(recovery, dict(**state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()))
            write(root/'progress.json', {k: v for k, v in row.items() if k != 'sampling'})
            print(f'{args.fold} task={task} epoch={epoch} examples={row["examples"]} '
                  f'updates={row["updates"]} sec={row["seconds"]:.2f}', flush=True)
        state = dict(config=config, task=task, history=history, coverage=coverage, rng=rng_state(),
                     reused_full_checkpoint_sha256=full_sha,
                     branches={'full': borrowed, **{v: compact(models[v]) for v in LEARNED}})
        write_identity(root/'history'/f'task{task}.json', dict(coverage=coverage, epochs=history))
        save_atomic(paths[task], state)
    write_identity(root / 'training_complete.json', dict(status='complete', fold=config['fold'],
                                                         tasks=list(range(len(paths)))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--fold', choices=(*map(str, range(FOLDS)), 'deploy'), required=True)
    parser.add_argument('--mode', choices=('smoke','formal'), required=True)
    parser.add_argument('--workers', type=int, choices=(2,), default=2)
    args = parser.parse_args()
    root = args.out / 'branches' / ('deploy' if args.fold == 'deploy' else f'fold{args.fold}')
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'stage1.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args, root)
