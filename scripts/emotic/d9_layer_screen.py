"""K7 Fold 0 layer preselection on EMOTIC B5-C3, Validation only."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path

import torch

from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.runner import LabelView, set_seed, task_indices
from scripts.emotic import run_d9_relation_training as training
from scripts.emotic.d9_a_eight_eval import require_digest
from scripts.emotic.d9_full_train_oof_eight_stage1 import (
    fit_stages, load_partition, task_population, write_identity)
from scripts.emotic.d9_sample_training import image_key
from scripts.emotic.run_r1_frozen_cross_view import input_paths

ROOT = Path('output/d9_layer_screen/seed1')
K7 = Path('../multi-lane-main-d9-fold-count/output/d9_fold_count_eight/seed1/k7/formal')
BASE = K7/'branches/fold0'
TASKS = range(3)
SITES = {
    'Base': (2, (9,)), 'A0': (None, (9,)), 'A1': (6, (9,)), 'A2': (10, (9,)),
    'C0': (2, ()), 'C1': (2, (6,)), 'C2': (2, (10,)), 'C3': (2, (9, 10)),
}
UPDATES = [84, 69, 14]


def configure(reference, arm):
    """Physical positions are one-based. Keep the archived config byte-compatible for Base."""
    cfg = copy.deepcopy(reference)
    if arm == 'Base':
        return cfg
    adapter, sites = SITES[arm]
    if arm == 'C1':
        cfg['serial_branches'] = True
    cfg.pop('task0_source', None)  # all seven variants train from pretrained CLIP
    cfg['screen'] = dict(arm=arm, adapter=adapter, cva=list(sites), cap_per_site=.05,
                         init='pretrained', fold=0)
    for view, branch in cfg['branches'].items():
        if adapter is None:
            branch['screen_adapter_mode'] = 'disabled'
        else:
            branch['screen_adapter_index'] = adapter - 1
        if view == 'full':
            continue
        if not sites:
            branch.update(r1_kind='native', r1_frozen_mode=None, r1_exchange_layer=None)
        else:
            # FrozenR1Receiver divides the cap across its active injection sites.
            branch.update(r1_exchange_layer=sites[0]-1, r1_frozen_cap=.05*len(sites))
            if len(sites) == 2:
                branch.update(r1_exchange_second_layer=sites[1]-1, r1_exchange_sharing='shared')
    return cfg


def preflight():
    inputs = input_paths()
    ref = read(BASE/'config.json')
    require_digest(K7/'folds.json', ref['folds_sha256'])
    require_digest(inputs.clip_checkpoint, ref['clip_checkpoint_sha256'])
    expected = dict(epochs=30, seed=1, batch_size=64, micro_batch_size=64, workers=2, precision='bf16',
                    mode='sample_holdout', fold=0, branches_only=True, protect_branches=True,
                    clip_checkpoint=str(inputs.clip_checkpoint), branches=training.branch_configs(inputs))
    if any(ref[k] != v for k, v in expected.items()):
        raise ValueError('Unexpected K7 branch recipe')
    source = build_joint_source(inputs, 'train')
    manifest, owners, selected = load_partition(K7/'folds.json', 'formal', source, n_folds=7)
    roles = {name: ('excluded' if name not in owners else 'fusion' if owners[name] == 0 else 'branch')
             for name in sorted({image_key(p) for p in source.sample_ids})}
    if roles != read(BASE/'train_image_roles.json'):
        raise ValueError('Changed TRAIN original roles')
    reuse = read(BASE/'task0_reuse.json')
    if reuse['source_checkpoint_sha256'] != ref['task0_source']['branch_files']['compact_checkpoints/task0.pth']:
        raise ValueError('Unexpected Task 0 checkpoint origin')
    require_digest(BASE/'compact_checkpoints/task0.pth', reuse['repacked_checkpoint_sha256'])
    populations, epochs = [], []
    for t in TASKS:
        if t:
            cap = read(K7/f'capture/fold0/train/task{t}.json')['identity']
            for name, digest in cap['branch_files'].items():
                require_digest(BASE/name, digest)
        split = manifest['folds'][0]['task_holdouts'][str(t)]
        pop = task_population(source, selected[t], roles, split, t)
        hist = read(BASE/f'history/task{t}.json')
        budget = ref['equal_updates']['tasks'][str(t)]
        if (read(BASE/f'cohorts/task{t}.json') != pop[1] or hist['coverage'] != pop[2]
                or len(hist['epochs']) != 30 or budget['examples'] != len(selected[t])
                or budget['updates'] != UPDATES[t] or any(
                    row['updates'] != UPDATES[t] or row['skipped'] for row in hist['epochs'])):
            raise ValueError(f'Different Task {t} people or update budget')
        populations.append(pop)
        epochs.append(hist['epochs'])
    return ref, source, roles, populations, epochs


def smoke(config, source, indices, arm):
    """Two actual 64-person batches. No smoke weights enter any fit."""
    set_seed(1, tf32=True)
    model = training.make_model(config)
    model.activate_task(0)
    model.train()
    primary, adapters, optimizer, _ = training.optimizer_for_task(model, config, 0)
    adapter, sites = SITES[arm]
    if bool(adapters) != bool(adapter):
        raise RuntimeError('Adapter routing mismatch')
    for view, branch in model.branches.items():
        intended = () if view == 'full' else tuple(s-1 for s in sites)
        if tuple(getattr(branch, 'frozen_cross_active_layers', ())) != intended:
            raise RuntimeError('Unexpected CVA site')
        if any(branch.cross_agent(0, s).cap != .05 for s in intended):
            raise RuntimeError('Unexpected per-site cap')
        bank = branch.adapter_bank
        if (tuple(bank.layer_indices) if bank is not None else ()) != ((adapter-1,) if adapter else ()):
            raise RuntimeError('Unexpected adapter site')
    loader = torch.utils.data.DataLoader(LabelView(source, indices, task_indices(0)), batch_size=64,
                                         generator=torch.Generator().manual_seed(2), shuffle=True)
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for i, batch in enumerate(loader):
        if i == 0 and config.get('serial_branches'):
            # On the real GPU compare both graph schedules on the same eight people
            # before allocating a complete 64-person early-exchange step.
            piece = {k: v[:8].cuda() for k, v in batch[0].items()}
            target = batch[1][:8].cuda().float()
            mask = piece['face_training_valid']
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(piece, sample_branch_only=True, independent_branches=True)
                _, bce, asl = training.losses(out, target, mask, 8, int(mask.sum()), task_indices(0))
            torch.autograd.backward(bce, inputs=primary, retain_graph=True)
            torch.autograd.backward(asl, inputs=adapters)
            params = primary + adapters
            grads = [p.grad.clone() if p.grad is not None else None for p in params]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                training.backward_independent_views(model, piece, target, task_indices(0), 8, int(mask.sum()), 1.)
            for p, old in zip(params, grads):
                torch.testing.assert_close(p.grad, old, rtol=0, atol=0)
            print('Serial BF16 gradient replay matched', len(params), 'parameters', flush=True)
            optimizer.zero_grad(set_to_none=True)
            del out, bce, asl, grads, piece, target
        result = training.update_batch(model, batch, task_indices(0), config, primary, adapters,
                                       optimizer, 'bf16', {})
        losses.append(result[0])
        for branch in model.branches.values():
            trainable = [*branch.r1_parameters(), *branch.adapter_optimizer_parameters()]
            if any(v.grad is None for v in trainable):
                raise RuntimeError('Missing module gradients')
        if i == 1:
            break
    return dict(arm=arm, updates=len(losses), batch=64, losses=losses,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def run(arm, action):
    torch.set_num_threads(2)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.30)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 required')
    ref, source, roles, populations, epochs = preflight()
    cfg = configure(ref, arm)
    root = ROOT/arm
    weights = BASE if arm == 'Base' else root/'branches'
    print(arm, action, SITES[arm], 'device', os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)
    if action == 'smoke':
        record = smoke(cfg, source, populations[0][0], arm)
        write(ROOT/'smoke'/f'{arm}.json', record)
        print(json.dumps(record), flush=True)
        return
    if arm != 'Base':
        write_identity(weights/'config.json', cfg)
        write_identity(weights/'train_image_roles.json', roles)
        for t, (_, cohort, _) in enumerate(populations):
            write_identity(weights/f'cohorts/task{t}.json', cohort)
        if action in ('run', 'train'):
            fit_stages(weights, source, cfg, populations, 0, len(TASKS), expected_sampling=epochs)
    if action in ('run', 'eval'):
        from scripts.emotic.d9_layer_screen_eval import evaluate
        torch.cuda.empty_cache()
        evaluate(root, weights, source)
    print('COMPLETE', action, arm, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=SITES)
    parser.add_argument('action', choices=('smoke', 'train', 'eval', 'run'))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/f'{args.arm}.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.arm, args.action)
