"""Fit nested PCA-input gates on each task's complete TRAIN roster."""
import argparse
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_model as old
from scripts.emotic import d9_cls_anchored_gate_eval as task0
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic.d9_cls_gate_eight_model import task_metrics
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json


WIDTHS = (32, 128, 512)


class WidthGate(old.AnchorGate):
    """Reuse the archived gate and extend only its three view-input blocks."""

    def __init__(self, width, weights, biases):
        if width not in WIDTHS:
            raise ValueError(f'Unsupported PCA width {width}')
        super().__init__('image_channel', weights, biases)
        if width == old.PCA_DIM:
            return
        self.pca_basis = self.pca_basis.new_zeros(old.CLS_DIM, width)
        first = self.network[0]
        expanded = nn.Linear(old.N_VIEWS * width + 1, first.out_features, dtype=first.weight.dtype)
        with torch.no_grad():
            expanded.weight.zero_()
            for view in range(old.N_VIEWS):
                start = view * width
                prior = view * old.PCA_DIM
                expanded.weight[:, start:start + old.PCA_DIM].copy_(first.weight[:, prior:prior + old.PCA_DIM])
            expanded.weight[:, -1].copy_(first.weight[:, -1])
            expanded.bias.copy_(first.bias)
        self.network[0] = expanded


@torch.no_grad()
def shared_pca(prepared):
    faces = prepared.image_means[prepared.face_fraction > 0, 2]
    pooled = torch.cat((prepared.image_means[:, :2].flatten(0, 1), faces))
    center = pooled.mean(0)
    x = pooled - center
    eigvals, eigvecs = torch.linalg.eigh(x.T @ x)
    basis = eigvecs.flip(dims=(1,))
    pivot = basis.abs().argmax(dim=0, keepdim=True)
    basis = basis * basis.gather(0, pivot).sign()
    return center, basis, eigvals.flip(dims=(0,)).clamp_min(0)


def initialize(width, weights, biases, center, basis):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(old.SEED)
        model = WidthGate(width, weights, biases)
    model.pca_center.copy_(center)
    model.pca_basis.copy_(basis[:, :width])
    return model


def train_gate(model, prepared, stage, task, steps):
    x = model._input(prepared)
    y = stage.targets.double()
    n = len(prepared.image_means)
    counts = torch.bincount(prepared.score_inverse, minlength=n)
    person_weights = (counts[prepared.score_inverse].double() * n).reciprocal()
    with torch.no_grad():
        gates, _ = model._gate(x, n)
        torch.testing.assert_close(model._readout(prepared, gates), prepared.reference, rtol=0, atol=1e-9)
    opt = torch.optim.AdamW(model.parameters(), lr=old.LEARNING_RATE, weight_decay=old.WEIGHT_DECAY)
    trace = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        gates, offsets = model._gate(x, n)
        logits = model._readout(prepared, gates)
        per_class = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        bce = (per_class.mean(dim=1) * person_weights).sum()
        loss = bce + old.PENALTY * (offsets / old.OFFSET_CAP).square().mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite gate loss in task {task} step {step}')
        loss.backward()
        opt.step()
        trace.append(float(bce.detach()))
    model.eval()
    with torch.no_grad():
        scores, _ = model.forward_prepared(prepared)
        metrics = task_metrics(stage, scores.float().numpy(), task)
    return dict(bce_trace=trace, train_metrics=metrics,
                trainable_parameters=sum(p.numel() for p in model.parameters()))


def fit_paths(directory, task):
    path = Path(directory) / 'fit' / f'task{task}.pt'
    return path, path.with_suffix('.json')


def load_models(out, task):
    path, metadata = fit_paths(out, task)
    report = read(metadata)
    if report['identity']['task'] != task or report['identity']['fit_code_sha256'] != sha256_file(Path(__file__)):
        raise ValueError(f'Fit identity mismatch for task {task}')
    require_digest(path, report['weights_sha256'])
    states = torch.load(path, map_location='cpu', weights_only=True)
    if set(states) != set(WIDTHS):
        raise ValueError(f'Missing width for task {task}')
    models = {}
    for width, state in states.items():
        model = WidthGate(width, state['head_weights'], state['head_biases'])
        model.load_state_dict(state)
        models[width] = model.eval()
    return models


def fit(args):
    task = args.task
    path, meta = fit_paths(args.out, task)
    archive_path, archive_info = fit_paths(args.source, task)
    source_seal = args.source / 'validation_seal.json'
    signed = read(source_seal)['files']
    for prior in (archive_path, archive_info):
        require_digest(prior, signed[str(prior.relative_to(args.source))])
    historic = read(archive_info)
    steps = historic['history']['selected_steps']
    if args.mode == 'formal' and steps != 100:
        raise ValueError('The archived formal fit did not use 100 steps')
    train_dir = args.task0_source if task == 0 else args.source
    train_name = 'train.npz' if task == 0 else f'train/task{task}.npz'
    train_sha = read(train_dir / 'validation_seal.json')['files'][train_name]
    require_digest(train_dir / train_name, train_sha)
    identity = dict(task=task, mode=args.mode, fit_code_sha256=sha256_file(Path(__file__)),
                    seed=old.SEED, widths=list(WIDTHS), source_seal=sha256_file(source_seal),
                    source_weights_sha256=signed[str(archive_path.relative_to(args.source))],
                    train_sha256=train_sha)
    if meta.is_file():
        if read(meta)['identity'] != identity:
            raise ValueError(f'Existing fit has a different identity: {meta}')
        load_models(args.out, task)
        return
    if (args.out / 'validation_seal.json').exists():
        raise ValueError('Cannot modify a sealed study')
    path.parent.mkdir(parents=True, exist_ok=True)
    smoke = args.mode == 'smoke'
    if task == 0:
        stage = task0.read_stage(train_dir, 'train', smoke)
    else:
        _, stage = eight.read_capture(train_dir, 'train', task, smoke)
    archived = torch.load(archive_path, map_location='cpu', weights_only=True)
    heads = archived['head_weights'], archived['head_biases']
    prepared = old.AnchorGate('fixed', *heads).prepare(stage)
    center, basis, eigvals = shared_pca(prepared)
    histories, states, parity = {}, {}, {}
    for width in WIDTHS:
        model = initialize(width, *heads, center, basis)
        history = train_gate(model, prepared, stage, task, steps)
        states[width] = model.state_dict()
        if width == old.PCA_DIM:
            for key, value in archived.items():
                current = states[width][key]
                parity[key] = float((current - value).abs().max())
                torch.testing.assert_close(current, value, rtol=0, atol=1e-9, msg=f'Task {task}: old 32D {key}')
        history['retained_train_variance'] = float(eigvals[:width].sum() / eigvals.sum())
        histories[str(width)] = history
        print(f'task {task}, PCA {width}: train mAP {history["train_metrics"]["mAP"]:.4f}', flush=True)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(states, temporary)
    temporary.replace(path)
    write_json(meta, dict(identity=identity, steps=steps, images=len(stage.image_ids), people=len(stage.targets),
                          weights_sha256=sha256_file(path), histories=histories, parity32=parity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('smoke', 'formal'))
    parser.add_argument('--task', type=int, required=True, choices=range(8))
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--task0-source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fit(parser.parse_args())
