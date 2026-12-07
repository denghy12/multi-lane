"""Check Full-only loss routing before the first optimizer update of Task 0."""

import argparse
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from scripts.emotic import run_d9_relation_training as train
from scripts.emotic.evaluate_d9_relation import write_json


REFERENCE = Path('../multi-lane-main-d9-protected-fixed-20261117/output/d9_protected_fixed/seed1_20261117/fixed')


def gradient_report(old, new):
    if old.keys() != new.keys() or not old:
        raise ValueError('Expected a nonempty, matching parameter group')
    if any((old[k] is None) != (new[k] is None) for k in old):
        raise ValueError('Gradient connectivity changed')
    pairs = [(old[k], new[k]) for k in old if old[k] is not None]
    if not pairs or not all(a.isfinite().all() and b.isfinite().all() for a, b in pairs):
        raise ValueError('Missing or nonfinite gradients')
    baseline = sum(float(a.double().square().sum()) for a, _ in pairs) ** .5
    delta = sum(float((b.double() - a.double()).square().sum()) for a, b in pairs) ** .5
    if baseline == 0:
        raise ValueError('Entire parameter group had zero baseline gradient')
    return dict(parameters_with_gradient=len(pairs),
                bitwise_changed=sum(not torch.equal(a, b) for a, b in pairs),
                relative_l2=delta / baseline, max_abs=max(float((b - a).abs().max()) for a, b in pairs))


def run(reference, output):
    config = train.read(reference / 'config.json')
    if not (config['mode'] == 'fixed' and config['protect_branches'] and config['precision'] == 'bf16'
            and config['seed'] == 1 and config['batch_size'] == config['micro_batch_size'] == 64
            and config['workers'] == 2 and not config['smoke']):
        raise ValueError('Expected the formal seed 1 protected fixed baseline')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    source = train.build_joint_source(train.input_paths(), 'train')
    classes = train.task_indices(0)
    indices, _ = train.fit_calibration_indices(source, classes, 0.)
    data = train.LabelView(source, indices, classes, include_sample_id=True)
    train.set_seed(config['seed'], tf32=True)
    model = train.make_model(config)
    model.activate_task(0)
    model.train()
    primary, adapters, optimizer, _ = train.optimizer_for_task(model, config, 0)
    epoch_seed = config['seed'] + 1
    train.set_seed(epoch_seed, tf32=True)
    loader = DataLoader(data, batch_size=config['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(epoch_seed), num_workers=config['workers'],
                        pin_memory=True, prefetch_factor=1, worker_init_fn=train.single_thread_worker)
    images, labels, ids = next(iter(loader))
    if not images['face_training_valid'].any():
        raise ValueError('First batch has no supervised Face')
    rng = train.rng_state()
    adapter_ids = {id(p) for p in adapters}
    active_ids = adapter_ids.union(id(p) for p in primary)
    groups = {}
    for view, branch in model.branches.items():
        head_ids = {id(p) for p in branch.head.parameters()}
        for name, p in branch.named_parameters():
            if id(p) in active_ids:
                kind = 'adapter' if id(p) in adapter_ids else 'head' if id(p) in head_ids else 'other'
                groups.setdefault(f'{view}_{kind}', {})[name] = p

    gradients = {}
    # Disabling this single call leaves optimizer state and all weights at initialization.
    with patch.object(optimizer, 'step', return_value=None):
        for arm in ('asl', 'bce'):
            cfg = dict(config) if arm == 'asl' else dict(config, full_adapter_loss='bce')
            train.restore_rng(rng)
            train.update_batch(model, (images, labels), classes, cfg, primary, adapters,
                               optimizer, cfg['precision'], {})
            gradients[arm] = {
                key: {name: None if p.grad is None else p.grad.detach().cpu().clone()
                      for name, p in parameters.items()} for key, parameters in groups.items()
            }
    results = {group: gradient_report(gradients['asl'][group], gradients['bce'][group]) for group in groups}
    for view in ('full', 'person', 'face'):
        for kind in ('head', 'other', 'adapter'):
            group = f'{view}_{kind}'
            if bool(results[group]['bitwise_changed']) != (group == 'full_adapter'):
                raise ValueError(f'Unexpected gradient change for {group}: {results[group]}')

    # Independent oracle for both Full adapter objectives, using only the Full forward.
    train.restore_rng(rng)
    full_params = groups['full_adapter']
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        full_logits = model.branches['full'].lane_logits(images['full'].cuda(), False)[:, 0]
        args = (full_logits, labels.cuda().float(), classes, 1., 'legacy_full_zero')
        objectives = (train.compute_asymmetric_training_loss(*args), train.compute_training_loss(*args))
    for arm, objective in zip(('asl', 'bce'), objectives):
        direct = torch.autograd.grad(objective, tuple(full_params.values()), retain_graph=arm == 'asl',
                                     allow_unused=True)
        oracle = {n: None if g is None else g.detach().cpu() for n, g in zip(full_params, direct)}
        check = gradient_report(oracle, gradients[arm]['full_adapter'])
        if check['bitwise_changed']:
            raise ValueError(f'{arm} Full adapter gradient differs from isolated objective: {check}')

    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(reference=str(reference), reference_config_sha256=hashlib.sha256(
               (reference / 'config.json').read_bytes()).hexdigest(), gradients=results,
               full_adapter_matches_isolated_asl_and_bce=True, task=0, epoch=1, batch_size=len(ids),
               valid_face=int(images['face_training_valid'].sum()), optimizer_steps=0,
               sample_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
               full_input_sha256=hashlib.sha256(images['full'].numpy().tobytes()).hexdigest()))
    print(f'Verified first batch and isolated Full gradients: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-root', type=Path, default=REFERENCE)
    parser.add_argument('--output', type=Path, default=Path('output/d9_full_adapter_bce/seed1/first_batch.json'))
    args = parser.parse_args()
    run(args.reference_root, args.output)
