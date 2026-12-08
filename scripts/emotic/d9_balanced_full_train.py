"""Train paired Full-only EMOTIC models with matched pixel augmentations."""
import argparse
import fcntl
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from multi_lane.continual_datasets.continual_datasets import EMOTIC
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.r1_crossvit import compact
from multi_lane.track_a.r1_crossvit_experiment import model_from_config, read, single_thread_worker, write
from multi_lane.track_a.runner import (
    LabelView, TASK_SIZES, build_optimizer_groups, build_transforms,
    compute_asymmetric_training_loss, compute_training_loss, fit_calibration_indices,
    set_seed, task_indices, validate_classes,
)
from scripts.emotic import d9_balanced_batches as batching
from scripts.emotic.run_d9_relation_training import branch_configs, save_atomic
from scripts.emotic.run_r1_frozen_cross_view import input_paths


CROP_MODES = ('historical', 'miss_retry', 'random_retry')


def make_full(config):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(config['seed'])
        return model_from_config(config['branch'], Path(config['clip_checkpoint']))


def load_full(root, task):
    root = Path(root)
    config = read(root / 'config.json')
    path = root / 'compact_checkpoints' / f'task{task}.pth'
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['task'] != task or state['config'] != config:
        raise ValueError(f'Full checkpoint identity mismatch: {path}')
    model = make_full(config)
    mismatch = model.load_state_dict(state['model'], strict=False)
    if mismatch.unexpected_keys or any(not k.startswith('visual_encoder.') for k in mismatch.missing_keys):
        raise ValueError(f'Incompatible Full architecture: {path}')
    model.restore_task(task)
    return model.eval()


def task_data(source, task, smoke, include_sample_id=False):
    classes = task_indices(task)
    indices, _ = fit_calibration_indices(source, classes, 0.)
    if smoke:
        indices = indices[:72]
    ids = [source.sample_ids[i] for i in indices]
    labels = np.array([[c in source.targets[i] for c in classes] for i in indices], dtype=bool)
    return LabelView(source, indices, classes, include_sample_id=include_sample_id), ids, labels


def collate_full_crops(rows):
    # Auxiliary views consume their historical RNG draws inside the worker.
    # Transfer only the supervised Full pixels, labels and monitoring fields.
    return default_collate([(views['full'], target, views['crop_counts'], person)
                            for views, target, person in rows])


def historical_batches(dataset, ids, config, task, epoch, seed, order, audit):
    from multi_lane.track_a.d9_full_crop_data import CROP_COUNT_NAMES

    dataset.source.set_epoch(task, epoch)
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True,
                        num_workers=config['workers'], generator=torch.Generator().manual_seed(seed),
                        pin_memory=True, prefetch_factor=1, worker_init_fn=single_thread_worker,
                        collate_fn=collate_full_crops)
    totals = torch.zeros(len(CROP_COUNT_NAMES), dtype=torch.int64)
    seen = []
    for pixels, targets, counts, people in loader:
        totals += counts.sum(dim=0)
        seen.extend(people)
        yield pixels, targets
    if seen != [ids[i] for i in order]:
        raise ValueError('Observed person order differs from the historical sampler')
    audit.update(crop_counts=dict(zip(CROP_COUNT_NAMES, totals.tolist())),
                 observed_order_ids_sha256=hashlib.sha256('\n'.join(seen).encode()).hexdigest())


def train_epoch(model, dataset, labels, ids, config, task, epoch, optimizer, primary, adapters):
    seed = config['seed'] + task * 10000 + epoch
    set_seed(seed, tf32=True)
    crop_experiment = config['mode'] in CROP_MODES
    batch_mode = 'random' if crop_experiment else config['mode']
    batches = batching.make_batches(labels, config['batch_size'], seed, batch_mode)
    counts = batching.batch_label_counts(labels, batches)
    order = np.concatenate(batches).astype('<i8')
    if not np.array_equal(np.sort(order), np.arange(len(dataset))):
        raise ValueError('Each task person must occur exactly once per epoch')
    audit = {}
    if crop_experiment:
        loader = historical_batches(dataset, ids, config, task, epoch, seed, order, audit)
    else:
        dataset = batching.PairedAugmentations(dataset, ids, config['seed'], task, epoch)
        loader = DataLoader(dataset, batch_sampler=batches, num_workers=config['workers'],
                            generator=torch.Generator().manual_seed(seed), pin_memory=True,
                            worker_init_fn=single_thread_worker)
    classes = task_indices(task)
    model.train()
    totals = torch.zeros(2, dtype=torch.float64, device='cuda')
    started = time.monotonic()
    for pixels, targets in loader:
        pixels, targets = pixels.cuda(non_blocking=True), targets.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model.lane_logits(pixels, False)[:, 0]
            bce = compute_training_loss(logits, targets, classes, 1., 'legacy_full_zero')
            asl = compute_asymmetric_training_loss(logits, targets, classes, 1., 'legacy_full_zero')
        torch.autograd.backward(bce, inputs=primary, retain_graph=True)
        torch.autograd.backward(asl, inputs=adapters)
        grads = [p.grad for p in (*primary, *adapters) if p.grad is not None]
        checks = (*torch._foreach_norm(grads), bce.detach(), asl.detach())
        if not torch.stack(checks).isfinite().all():
            raise FloatingPointError(f'Nonfinite Full gradient or objective in task {task}, epoch {epoch}')
        optimizer.step()
        totals += torch.stack((bce.detach(), asl.detach())).double() * len(targets)
    objective = (totals / len(dataset)).tolist()
    if not np.isfinite(objective).all():
        raise FloatingPointError('Nonfinite Full training objective')
    return dict(**audit, epoch=epoch, people=len(dataset), updates=len(batches),
                mean_person_bce=objective[0], mean_person_asl=objective[1],
                lr=optimizer.param_groups[0]['lr'], zero_batches=(counts == 0).sum(0).tolist(),
                class_positives=counts.sum(0).tolist(), order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                elapsed_seconds=round(time.monotonic()-started, 3))


def train(args):
    inputs = input_paths()
    config = dict(seed=args.seed, mode=args.mode, smoke=args.smoke, epochs=1 if args.smoke else 30,
                  batch_size=64, workers=args.workers, branch=branch_configs(inputs)['full'],
                  clip_checkpoint=str(inputs.clip_checkpoint), clip_sha256=OPENAI_VIT_B16_SHA256,
                  data_root=str(inputs.data_root), precision='bf16', optimizer='Adam', lr=.0125,
                  adapter_lr=.0004, weight_decay=0., scheduler='epoch_cosine_reset_per_task',
                  trainer_sha256=sha256_file(Path(__file__)), sampler_sha256=sha256_file(Path(batching.__file__)))
    crop_experiment = args.mode in CROP_MODES
    if crop_experiment:
        from multi_lane.track_a import d9_full_crop_data
        if args.workers != 2:
            raise ValueError('The historical Full crop experiment requires two data workers')
        config.update(crop_module_sha256=sha256_file(Path(d9_full_crop_data.__file__)),
                      crop_count_names=list(d9_full_crop_data.CROP_COUNT_NAMES))
    config_path = args.root / 'config.json'
    if config_path.exists() and read(config_path) != config:
        raise ValueError('Existing training configuration differs')
    write(config_path, config)
    set_seed(args.seed, tf32=True)
    torch.use_deterministic_algorithms(True)
    if crop_experiment:
        source = d9_full_crop_data.make_source(inputs, args.mode, args.seed)
    else:
        transform, _ = build_transforms('clip', (.05, 1.), input_mode='full')
        source = EMOTIC(str(inputs.data_root.parent), train=True, transform=transform, input_mode='full')
    validate_classes(source)
    root = args.root
    paths = [root / 'compact_checkpoints' / f'task{t}.pth' for t in range(len(TASK_SIZES))]
    finished = [t for t, path in enumerate(paths) if path.is_file()]
    if finished != list(range(len(finished))):
        raise ValueError('Completed tasks must form a contiguous prefix')
    if len(finished) > args.last_task:
        print(f'{root}: requested tasks complete', flush=True)
        return
    if (root / 'validation_seal.json').exists():
        raise ValueError('Validation has sealed this model')
    model = load_full(root, finished[-1]) if finished else make_full(config)
    for task in range(len(finished), args.last_task + 1):
        model.activate_task(task)
        primary, adapters, groups = build_optimizer_groups(model, 0., adapter_learning_rate=.0004)
        optimizer = torch.optim.Adam(groups, lr=.0125)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
        dataset, ids, targets = task_data(source, task, args.smoke, include_sample_id=crop_experiment)
        history = []
        train_ids_sha = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
        for epoch in range(1, config['epochs'] + 1):
            row = train_epoch(model, dataset, targets, ids, config, task, epoch, optimizer, primary, adapters)
            history.append(row)
            scheduler.step()
            write(root / 'history' / f'task{task}.json', dict(task=task, train_ids_sha256=train_ids_sha,
                                                            epochs=history))
            print(f"task={task} epoch={epoch}/{config['epochs']} updates={row['updates']} "
                  f"bce={row['mean_person_bce']:.5f} seconds={row['elapsed_seconds']:.1f}", flush=True)
        save_atomic(paths[task], dict(config=config, task=task, model=compact(model)))
        print(f'completed task {task}: {paths[task]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--mode', choices=('random', 'balanced', *CROP_MODES), required=True)
    parser.add_argument('--last-task', type=int, choices=range(len(TASK_SIZES)), default=7)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'train.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)
