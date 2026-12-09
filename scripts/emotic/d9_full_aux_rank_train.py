"""Replay historical Task 7 Full training, optionally adding a safe-shift pair loss."""
import argparse
import fcntl
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a import d9_full_aux_rank_data as aux_data
from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.d9_validation_perturbations import normalize_views
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.r1_crossvit import compact
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.runner import (
    build_optimizer_groups, compute_asymmetric_training_loss, compute_training_loss,
    fit_calibration_indices, set_seed, validate_classes,
)
from scripts.emotic.d9_full_view_capture import SOURCE, load_native
from scripts.emotic.d9_shift_rank_train import (
    CLASSES, DIRECTIONS, PARENT_SHA, TASK, digest_state, norm, pair_objective, route_losses,
)
from scripts.emotic.run_d9_relation_training import read_state, save_atomic
from scripts.emotic.run_r1_frozen_cross_view import input_paths


def auxiliary_loss(model, batch, target, gradients):
    directions = torch.tensor([DIRECTIONS.index(s) for s in batch['direction']])
    if not torch.equal(directions != 0, batch['eligible']):
        raise ValueError('Auxiliary eligibility mask and selected shift differ')
    _, owner_ids = np.unique(batch['image_id'], return_inverse=True)
    owner = torch.as_tensor(owner_ids, device='cuda')
    views = batch['views'].cuda(non_blocking=True)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        center = model.current_all_logits(normalize_views(views[:, 0].contiguous()))[:, list(CLASSES)].float()
    with torch.set_grad_enabled(gradients), torch.autocast('cuda', dtype=torch.bfloat16):
        shifted = model.current_all_logits(normalize_views(views[:, 1].contiguous()))[:, list(CLASSES)].float()
    loss, counts = pair_objective(center, shifted, target, owner, directions.cuda(), batch['eligible'].cuda())
    return shifted, loss, counts


def train_epoch(model, data, cfg, epoch, optimizer, primary, adapters):
    loader = aux_data.build_historical_loader(data, epoch, batch_size=cfg['batch_size'], workers=cfg['workers'])
    model.train()
    main_hash = hashlib.sha256()
    pair_hash = hashlib.sha256()
    people = set()
    eligible_people = 0
    active_steps = 0
    totals = torch.zeros(3, dtype=torch.float64, device='cuda')
    counts_by_batch = []
    probe = None
    start = time.monotonic()
    for step, batch in enumerate(loader):
        main = batch['full']
        main_hash.update(memoryview(main.contiguous().numpy()).cast('B'))
        for person, shift in zip(batch['sample_id'], batch['direction']):
            if person in people:
                raise ValueError('A TRAIN person was repeated')
            people.add(person)
            pair_hash.update(f'{person}\t{shift}\n'.encode())
        eligible_people += int(batch['eligible'].sum())
        target = batch['target'].cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # This is the original Full branch forward and loss routing. Neither auxiliary view
        # receives BCE/ASL, and the control's accumulated gradients are never modified.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model.lane_logits(main.cuda(non_blocking=True), False)[:, 0]
            bce = compute_training_loss(logits, target, CLASSES, 1., 'legacy_full_zero')
            asl = compute_asymmetric_training_loss(logits, target, CLASSES, 1., 'legacy_full_zero')
        route_losses(bce, asl, primary, adapters)
        need_probe = epoch == 1 and probe is None
        shifted, rank, counts = auxiliary_loss(model, batch, target, cfg['rank_weight'] > 0 or need_probe)
        row = counts.detach().tolist()
        counts_by_batch.append(row)
        if row[2]:
            active_steps += 1
            if need_probe:
                grads = torch.autograd.grad(rank, [shifted, model.head.weight, *adapters],
                                            retain_graph=bool(cfg['rank_weight']))
                probe = dict(batch=step, shifted_logit_norm=float(grads[0].norm()),
                             primary_head_weight_norm=float(grads[1].norm()), adapter_norm=float(norm(grads[2:])))
                if not all(np.isfinite(value) and value > 0 for name, value in probe.items() if name != 'batch'):
                    raise FloatingPointError(f'Invalid ranking gradient: {probe}')
            if cfg['rank_weight']:
                # Both disjoint parameter groups receive exactly one copy of the rank gradient.
                torch.autograd.backward(cfg['rank_weight'] * rank, inputs=[*primary, *adapters])
        checks = [*torch._foreach_norm([p.grad for p in (*primary, *adapters)]),
                  bce.detach(), asl.detach(), rank.detach()]
        if not torch.stack(checks).isfinite().all():
            raise FloatingPointError(f'Nonfinite loss or gradient at epoch {epoch}, step {step}')
        optimizer.step()
        totals += torch.stack((bce.detach()*len(target), asl.detach()*len(target), rank.detach()*row[2])).double()
    if len(people) != len(data):
        raise ValueError('Historical training coverage mismatch')
    eligible_pairs, center_right, reversals = np.sum(counts_by_batch, axis=0).tolist()
    bce, asl, rank_total = totals.tolist()
    pair_hash.update(main_hash.digest())
    return dict(epoch=epoch, updates=len(loader), people=len(people), eligible_people=eligible_people,
                eligible_pairs=eligible_pairs, center_right_pairs=center_right, reversed_pairs=reversals,
                mean_person_bce=bce/len(data), mean_person_asl=asl/len(data),
                mean_reversal_softplus=rank_total/max(reversals, 1), preferred_direction=data.preferred_direction,
                constrained_updates=active_steps, gradient_probe=probe, batch_counts=counts_by_batch,
                main_pixel_sha256=main_hash.hexdigest(), input_sha256=pair_hash.hexdigest(),
                lr=optimizer.param_groups[0]['lr'], seconds=round(time.monotonic()-start, 2))


def check_historical_full(final, original):
    path = SOURCE / 'compact_checkpoints' / 'task7.pth'
    protocol = read(SOURCE / 'evaluation' / 'val' / 'task7.json')['protocol']
    if sha256_file(path) != protocol['checkpoint_sha256'] or protocol['task'] != TASK or protocol['smoke']:
        raise ValueError('Unexpected historic Task 7 checkpoint')
    expected = read_state(path, original, TASK)['branches']['full']
    if set(expected) != set(final):
        raise ValueError('Full state layout differs')
    gaps = {k: float((val.float() - final[k].float()).abs().max()) for k, val in expected.items()
            if val.dtype != final[k].dtype or not torch.equal(val, final[k])}
    if gaps:
        raise RuntimeError(f'Historical Full differs in {len(gaps)} tensors (max differences): {gaps}')
    return dict(checkpoint_sha256=protocol['checkpoint_sha256'], full_state_sha256=digest_state(expected, False),
                equal_tensors=len(final), equal_values=sum(v.numel() for v in final.values()), max_abs_error=0.)


def run(args):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    set_seed(1, tf32=True)
    inputs = input_paths()
    original = read(SOURCE / 'config.json')
    parent = SOURCE / 'compact_checkpoints' / 'task6.pth'
    protocol = read(SOURCE / 'evaluation' / 'val' / 'task6.json')['protocol']
    if (sha256_file(parent) != PARENT_SHA or protocol['checkpoint_sha256'] != PARENT_SHA
            or sha256_file(SOURCE / 'config.json') != protocol['config_sha256'] or original['smoke']
            or original['mode'] != 'fixed' or not original['protect_branches'] or original['seed'] != 1
            or args.workers != original['workers']):
        raise ValueError('Historical Full parent, worker count or configuration differs')
    cfg = dict(arm=args.arm, rank_weight=.1 if args.arm == 'rank' else 0., smoke=args.smoke,
               mode='historical_random_crop', seed=1, epochs=1 if args.smoke else original['epochs'],
               batch_size=original['batch_size'], workers=args.workers, optimizer='Adam', lr=.0125,
               adapter_lr=.0004, weight_decay=0., scheduler='cosine', precision='bf16',
               branch=original['branches']['full'], data_root=str(inputs.data_root),
               clip_checkpoint=original['clip_checkpoint'], clip_sha256=OPENAI_VIT_B16_SHA256,
               parent_checkpoint=str(parent), parent_checkpoint_sha256=PARENT_SHA,
               parent_config_sha256=protocol['config_sha256'], trainer_sha256=sha256_file(Path(__file__)),
               data_sha256=sha256_file(Path(aux_data.__file__)), supervised='historical random Full crop only',
               rank='strict reversal on safe same-direction auxiliary center/shift across original images; '
                    'mean softplus(shifted negative minus positive); detached center')
    root = args.root
    cfg_path = root / 'config.json'
    dest = root / 'compact_checkpoints' / 'task7.pth'
    hist_path = root / 'history' / 'task7.json'
    if cfg_path.exists() and read(cfg_path) != cfg:
        raise ValueError('Cannot reuse an output directory with a different configuration')
    if dest.exists():
        if not (cfg_path.exists() and hist_path.exists() and read(hist_path)['old_state_unchanged']):
            raise ValueError('Incomplete arm artifacts')
        print(f'{root}: checkpoint already complete', flush=True)
        return
    write(cfg_path, cfg)
    source = build_joint_source(inputs, 'train')
    validate_classes(source)
    indices, _ = fit_calibration_indices(source, CLASSES, 0.)
    if args.smoke:
        indices = indices[:256]
    ids = [source.sample_ids[i] for i in indices]
    train_sha = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    if not args.smoke and read(SOURCE / 'history' / 'task7.json')['coverage']['sample_id_sha256'] != train_sha:
        raise ValueError('TRAIN roster differs from the historical Task 7')
    data = aux_data.Task7FullAuxPairs(source, seed=1, indices=indices)
    model = load_native(original, parent, TASK-1)
    old_digest = digest_state(compact(model), True)
    model.activate_task(TASK)
    initial = compact(model)
    if digest_state(initial, True) != old_digest:
        raise ValueError('Task initialization changed an old Full parameter')
    primary, adapters, groups = build_optimizer_groups(model, 0., adapter_learning_rate=cfg['adapter_lr'])
    trainable = {id(p) for p in (*primary, *adapters)}
    if ({id(p) for g in groups for p in g['params']} != trainable
            or {id(p) for p in model.parameters() if p.requires_grad} != trainable
            or any(p.requires_grad for p in model.visual_encoder.parameters())):
        raise ValueError('Unexpected optimizer groups or unfrozen tower')
    optimizer = torch.optim.Adam(groups, lr=cfg['lr'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
    history = dict(task=TASK, train_ids_sha256=train_sha, initial_full_sha256=digest_state(initial, False),
                   old_state_before_sha256=old_digest, old_state_after_sha256=None, old_state_unchanged=None,
                   batch_count_fields=['eligible_pairs','center_right_pairs','reversed_pairs'], epochs=[])
    for epoch in range(1, cfg['epochs'] + 1):
        row = train_epoch(model, data, cfg, epoch, optimizer, primary, adapters)
        history['epochs'].append(row)
        write(hist_path, history)
        scheduler.step()
        print(f"arm={args.arm} epoch={epoch} active={row['constrained_updates']}/{row['updates']} "
              f"bce={row['mean_person_bce']:.5f}", flush=True)
    final = compact(model)
    history['old_state_after_sha256'] = digest_state(final, True)
    history['old_state_unchanged'] = history['old_state_after_sha256'] == old_digest
    if not history['old_state_unchanged']:
        raise ValueError('Training modified an old Full parameter')
    if args.arm == 'baseline' and not args.smoke:
        history['historical_task7_replay'] = check_historical_full(final, original)
    write(hist_path, history)
    save_atomic(dest, dict(config=cfg, task=TASK, model=final))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--arm', required=True, choices=('baseline', 'rank'))
    parser.add_argument('--workers', type=int, choices=(2,), default=2)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'train.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
