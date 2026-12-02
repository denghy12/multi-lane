"""Read the sealed Task 0 feature captures and recover their original linear heads."""

from pathlib import Path

import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, task_indices
from scripts.emotic import d9_cls_linear_fit as prior_fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_linear_capture import BATCH, PROBE, TASK, source_path
from scripts.emotic.evaluate_d9_relation import VIEWS
from scripts.emotic.run_d9_relation_training import read_state


OUT = Path('output/d9_cls_anchor/seed1')
PRIOR_OUT = Path('../multi-lane-main-d9-cls-linear-data/output/d9_cls_linear_data/seed1')
FEATURE_WIDTH = 512


def phase(smoke):
    return 'smoke' if smoke else 'formal'


def prior_directory(smoke):
    return PRIOR_OUT / phase(smoke)


def prior_provenance(smoke):
    directory = prior_directory(smoke)
    prior_fit.verify_seal(directory)
    seal = directory / 'validation_seal.json'
    return {
        'root': str(directory),
        'validation_seal_sha256': sha256_file(seal),
        'sealed_files': read(seal)['files'],
    }


def load_stages(split, smoke, *, validation_seal_sha=None):
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'Unknown Task 0 split: {split}')
    if split == 'test':
        seal = OUT / phase(smoke) / 'validation_seal.json'
        if not validation_seal_sha or not seal.is_file():
            raise ValueError('Verify and seal the new Validation results before reading Test')
        require_digest(seal, validation_seal_sha)

    provenance = prior_provenance(smoke)
    # The earlier Test capture sidecars are bound to the earlier experiment's seal.
    prior_seal_sha = provenance['validation_seal_sha256'] if split == 'test' else None
    return prior_fit.paired_stage(prior_directory(smoke), split, smoke, prior_seal_sha)


def load_head_pair(source, identity):
    root = source_path(source)
    if (identity['task'] != TASK or identity['source'] != source or identity['source_path'] != str(root)
            or identity['probe'] != PROBE or identity['batch'] != BATCH):
        raise ValueError(f'Unexpected captured Task 0 source: {source}')
    config = root / 'config.json'
    checkpoint = root / 'compact_checkpoints' / f'task{TASK}.pth'
    require_digest(config, identity['config_sha256'])
    require_digest(checkpoint, identity['checkpoint_sha256'])
    # Reuse the trusted compact-checkpoint loader for its NumPy RNG state.
    state = read_state(checkpoint, read(config), TASK)
    classes = list(task_indices(TASK))
    kernels, biases = [], []
    for view in VIEWS:
        weights = state['branches'][view]
        kernel, bias = weights['head.weight'], weights['head.bias']
        if kernel.ndim != 2 or kernel.shape[1] != FEATURE_WIDTH or bias.shape != (kernel.shape[0],):
            raise ValueError(f'Unexpected original classifier dimensions for {source}/{view}')
        if kernel.shape[0] == len(CLASS_ORDER):
            kernel, bias = kernel[classes], bias[classes]
        elif kernel.shape[0] != len(classes):
            raise ValueError(f'Unexpected original classifier row count for {source}/{view}')
        if not (torch.is_floating_point(kernel) and torch.is_floating_point(bias)
                and torch.isfinite(kernel).all() and torch.isfinite(bias).all()):
            raise ValueError(f'Invalid original classifier parameters for {source}/{view}')
        kernels.append(kernel.detach().float())
        biases.append(bias.detach().float())
    return torch.stack(kernels), torch.stack(biases)


def load_heads(stages):
    return {source: load_head_pair(source, stage.identity) for source, stage in stages.items()}


def replay_branch_logits(stage, heads):
    kernel, bias = heads
    return torch.einsum('nvd,vcd->ncv', stage.cls, kernel) + bias.transpose(0, 1)


def replay_diagnostics(stage, heads):
    difference = (replay_branch_logits(stage, heads) - stage.branch_logits).abs()
    result = {}
    for column, view in enumerate(VIEWS):
        values = difference[..., column]
        if view == 'face':
            values = values[stage.roster_reliable]
        result[view] = {
            'entries': values.numel(),
            'max_abs': float(values.max()) if values.numel() else None,
            'mean_abs': float(values.mean()) if values.numel() else None,
        }
    return result
