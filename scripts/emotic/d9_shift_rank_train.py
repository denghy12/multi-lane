"""Retrain only protected Full Task 7 using paired center and safe shifted inputs."""
import argparse
import fcntl
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from multi_lane.continual_datasets.continual_datasets import EMOTIC
from multi_lane.track_a import d9_shift_rank_data as shift_data
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.r1_crossvit import compact
from multi_lane.track_a.r1_crossvit_experiment import read, single_thread_worker, write
from multi_lane.track_a.runner import (
    build_optimizer_groups, compute_asymmetric_training_loss, compute_training_loss,
    fit_calibration_indices, set_seed, task_indices, validate_classes,
)
from scripts.emotic.d9_full_view_capture import SOURCE, load_native
from scripts.emotic.run_d9_relation_training import save_atomic
from scripts.emotic.run_r1_frozen_cross_view import input_paths


TASK = 7
CLASSES = task_indices(TASK)
PARENT_SHA = '41bc06d07cc481e824ac39b38873cbc11f2048902a296dcf695be85b6a45b416'
DIRECTIONS = ('center', 'left', 'right', 'up', 'down')


def digest_state(state, old_only):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        if old_only:
            if name.startswith('adapter_bank.task_adapters.7.'):
                continue
            if name == 'selectors':
                tensor = tensor[:TASK]
            elif name.startswith('prompts.'):
                tensor = tensor[:, :TASK]
            elif name in ('head.weight', 'head.bias'):
                tensor = tensor[:CLASSES[0]]
        digest.update(f'{name}|{tensor.dtype}|{tuple(tensor.shape)}\n'.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def pair_objective(center, shifted, target, owner, direction, eligible):
    """Mine strict center-right -> shifted-wrong pairs; differentiate only their shifted margins."""
    labels = target.bool()
    comparable = (eligible[:, None] & eligible[None, :] & (owner[:, None] != owner[None, :])
                  & (direction[:, None] == direction[None, :]))
    potential = comparable[:, :, None] & labels[:, None, :] & ~labels[None, :, :]
    protected = potential & (center[:, None, :] > center[None, :, :])
    margin = shifted[None, :, :] - shifted[:, None, :]
    reversed_pairs = protected & (margin.detach() > 0)
    n = reversed_pairs.sum()
    loss = (F.softplus(margin) * reversed_pairs).sum() / n.clamp_min(1)
    counts = torch.stack([potential.sum(), protected.sum(), n])
    return loss, counts


def view_loss(model, pixels, target):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model.current_all_logits(shift_data.normalize_views(pixels))
        bce = compute_training_loss(logits, target, CLASSES, 1., 'legacy_full_zero')
        asl = compute_asymmetric_training_loss(logits, target, CLASSES, 1., 'legacy_full_zero')
    return logits[:, list(CLASSES)].float(), bce, asl


def route_losses(primary_loss, adapter_loss, primary, adapters):
    torch.autograd.backward(primary_loss, inputs=primary, retain_graph=True)
    torch.autograd.backward(adapter_loss, inputs=adapters)


def norm(tensors):
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(tensors)))


def train_epoch(model, data, config, epoch, optimizer, primary, adapters):
    seed = config['seed'] + TASK * 10000 + epoch
    set_seed(seed, tf32=True)
    data.set_epoch(epoch - 1)
    workers = config['workers']
    loader = DataLoader(data, batch_size=config['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=workers,
                        pin_memory=True, worker_init_fn=single_thread_worker,
                        **({'prefetch_factor': 1} if workers else {}))
    model.train()
    started = time.monotonic()
    stats = np.zeros(3, dtype=np.int64)
    eligible_people = 0
    constrained = 0
    digest = hashlib.sha256()
    roster = set()
    gradient_probe = None
    totals = torch.zeros(3, dtype=torch.float64, device='cuda')
    batch_counts = []
    for b, batch in enumerate(loader):
        directions = [DIRECTIONS.index(s) for s in batch['direction']]
        eligible = batch['eligible']
        if not torch.equal(eligible, torch.as_tensor(directions) != 0):
            raise ValueError('A safe shift must have a noncentral direction')
        for person, direction in zip(batch['sample_id'], batch['direction']):
            if person in roster:
                raise ValueError('Repeated TRAIN person in epoch')
            roster.add(person)
            digest.update(f'{person}\t{direction}\n'.encode())
        eligible_people += int(eligible.sum())
        owner = torch.as_tensor(np.unique(batch['image_id'], return_inverse=True)[1], device='cuda')
        direction = torch.tensor(directions, device='cuda')
        target = batch['target'].cuda(non_blocking=True)
        pixels = batch['views'].cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # Sequential backwards give each batch both supervised views while keeping just one ViT graph alive.
        center, center_bce, center_asl = view_loss(model, pixels[:, 0].contiguous(), target)
        center = center.detach()
        route_losses(.5 * center_bce, .5 * center_asl, primary, adapters)
        shifted, shift_bce, shift_asl = view_loss(model, pixels[:, 1].contiguous(), target)
        rank, counts = pair_objective(center, shifted, target, owner, direction, eligible.cuda(non_blocking=True))
        row = counts.detach().tolist()
        batch_counts.append(row)
        stats += row
        if row[2]:
            constrained += 1
            if gradient_probe is None and epoch == 1:
                # autograd.grad does not accumulate into .grad. Probe both routes, even in the control.
                grads = torch.autograd.grad(rank, [shifted, model.head.weight, *adapters], retain_graph=True)
                gradient_probe = dict(batch=b, shifted_logit_norm=float(grads[0].norm()),
                                      primary_head_weight_norm=float(grads[1].norm()),
                                      adapter_norm=float(norm(grads[2:])))
                if not all(np.isfinite(v) and v > 0 for k, v in gradient_probe.items() if k != 'batch'):
                    raise FloatingPointError(f'Disconnected/nonfinite rank gradient: {gradient_probe}')
        penalty = config['rank_weight'] * rank
        route_losses(.5 * shift_bce + penalty, .5 * shift_asl + penalty, primary, adapters)
        if not torch.isfinite(norm([p.grad for p in (*primary, *adapters)])):
            raise FloatingPointError('Nonfinite joint gradient')
        optimizer.step()
        totals += torch.stack([.5 * (center_bce.detach() + shift_bce.detach()) * len(target),
                               .5 * (center_asl.detach() + shift_asl.detach()) * len(target),
                               rank.detach() * row[2]]).double()
    if len(roster) != len(data):
        raise ValueError('Training did not include every selected task person')
    bce, asl, rank_sum = totals.tolist()
    if not np.isfinite([bce, asl, rank_sum]).all():
        raise FloatingPointError('Nonfinite training objectives')
    return dict(epoch=epoch, updates=len(loader), people=len(data), eligible_people=eligible_people,
                preferred_direction=data.preferred_direction, input_sha256=digest.hexdigest(),
                eligible_pairs=int(stats[0]), center_right_pairs=int(stats[1]), reversed_pairs=int(stats[2]),
                constrained_updates=constrained, mean_person_bce=bce/len(data), mean_person_asl=asl/len(data),
                mean_reversal_softplus=rank_sum/max(int(stats[2]), 1), gradient_probe=gradient_probe,
                batch_counts=batch_counts, lr=optimizer.param_groups[0]['lr'],
                seconds=round(time.monotonic() - started, 2))


def train(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    set_seed(1, tf32=True)
    root = args.root
    parent = SOURCE / 'compact_checkpoints' / 'task6.pth'
    parent_config_path = SOURCE / 'config.json'
    original = read(parent_config_path)
    parent_config_sha = sha256_file(parent_config_path)
    source_protocol = read(SOURCE / 'evaluation' / 'val' / 'task6.json')['protocol']
    if (source_protocol['checkpoint_sha256'] != PARENT_SHA or sha256_file(parent) != PARENT_SHA
            or source_protocol['config_sha256'] != parent_config_sha or original['seed'] != 1
            or original['mode'] != 'fixed' or not original['protect_branches'] or original['smoke']):
        raise ValueError('Expected the signed protected seed-1 Task 6 checkpoint')
    inputs = input_paths()
    config = dict(arm=args.arm, seed=1, mode='random', smoke=args.smoke, epochs=1 if args.smoke else 30,
                  batch_size=64, workers=args.workers, lr=.0125, adapter_lr=.0004, weight_decay=0.,
                  rank_weight=.1 if args.arm == 'rank' else 0., branch=original['branches']['full'],
                  clip_checkpoint=original['clip_checkpoint'], clip_sha256=OPENAI_VIT_B16_SHA256,
                  parent_checkpoint=str(parent), parent_checkpoint_sha256=PARENT_SHA,
                  parent_config_sha256=parent_config_sha, data_root=str(inputs.data_root), precision='bf16',
                  optimizer='Adam', scheduler='cosine', supervised='half center + half shifted; legacy_full_zero',
                  rank='both safe, same shift, cross-image, same class, center strictly correct, shift strictly wrong; '
                       'mean softplus(negative_shift_logit-positive_shift_logit) on active triples',
                  trainer_sha256=sha256_file(Path(__file__)), data_sha256=sha256_file(Path(shift_data.__file__)))
    config_path = root / 'config.json'
    if config_path.exists() and read(config_path) != config:
        raise ValueError('Existing arm configuration mismatch')
    final_path = root / 'compact_checkpoints' / 'task7.pth'
    if final_path.exists():
        if not config_path.is_file() or not (root / 'history' / 'task7.json').is_file():
            raise ValueError('Unidentified completed checkpoint')
        print(f'{root}: completed checkpoint already exists', flush=True)
        return
    write(config_path, config)
    model = load_native(original, parent, TASK - 1)
    parent_full = compact(model)
    old_digest = digest_state(parent_full, old_only=True)
    model.activate_task(TASK)
    initial = compact(model)
    if digest_state(initial, old_only=True) != old_digest:
        raise ValueError('Task activation changed old Full parameters')
    primary, adapters, groups = build_optimizer_groups(model, 0., adapter_learning_rate=config['adapter_lr'])
    expected_ids = {id(p) for p in (*primary, *adapters)}
    if ({id(p) for group in groups for p in group['params']} != expected_ids
            or {id(p) for p in model.parameters() if p.requires_grad} != expected_ids
            or any(p.requires_grad for p in model.visual_encoder.parameters())):
        raise ValueError('Unexpected optimizer or frozen-backbone configuration')
    optimizer = torch.optim.Adam(groups, lr=config['lr'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    source = EMOTIC(str(inputs.data_root.parent), train=True, input_mode='full')
    validate_classes(source)
    indices, _ = fit_calibration_indices(source, CLASSES, 0.)
    if args.smoke:
        indices = indices[:256]
    ids = [source.sample_ids[i] for i in indices]
    data = shift_data.Task7ShiftPairs(source, seed=config['seed'], indices=indices)
    history = dict(task=TASK, train_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                   initial_full_sha256=digest_state(initial, old_only=False),
                   old_state_before_sha256=old_digest, old_state_after_sha256=None, old_state_unchanged=None,
                   batch_count_fields=['eligible_pairs', 'center_right_pairs', 'reversed_pairs'], epochs=[])
    for epoch in range(1, config['epochs'] + 1):
        row = train_epoch(model, data, config, epoch, optimizer, primary, adapters)
        scheduler.step()
        history['epochs'].append(row)
        write(root / 'history' / 'task7.json', history)
        print(f"arm={args.arm} epoch={epoch} updates={row['updates']} "
              f"reversed={row['reversed_pairs']} active={row['constrained_updates']}", flush=True)
    final = compact(model)
    history['old_state_after_sha256'] = digest_state(final, old_only=True)
    history['old_state_unchanged'] = old_digest == history['old_state_after_sha256']
    if not history['old_state_unchanged']:
        raise RuntimeError('Old Full parameters changed during Task 7')
    write(root / 'history' / 'task7.json', history)
    save_atomic(final_path, dict(config=config, task=TASK, model=final))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--arm', choices=('baseline', 'rank'), required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error('workers must be nonnegative')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'train.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)
