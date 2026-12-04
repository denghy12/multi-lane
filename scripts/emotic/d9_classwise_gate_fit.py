"""Fit matched full-TRAIN CLS gates with and without a class-wise ranking loss."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_cls_anchored_gate_eval as task0
from scripts.emotic import d9_cls_anchored_gate_model as gate
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_pca_width_fit as legacy
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_gate_eight_model import task_metrics
from scripts.emotic.d9_pca_width_fit import fit_paths
from scripts.emotic.evaluate_d9_relation import write_json


TEMPERATURE = 2.0
RANK_WEIGHT = 0.10
METHODS = ('bce', 'rank')
STEPS = {'smoke': 5, 'formal': 100}


def classwise_loss(logits, positive, eligible, temperature=TEMPERATURE):
    """Kobayashi et al. Eq. 16, averaged over classes with both valid outcomes."""
    scores, positives = logits[:, eligible], positive[:, eligible]
    if scores.shape[1] == 0:
        return logits.sum() * 0.0
    negative_tail = scores.masked_fill(positives, -torch.inf).logsumexp(dim=0)
    positive_tail = (-scores / temperature).masked_fill(~positives, -torch.inf).logsumexp(dim=0)
    return F.softplus(negative_tail + temperature * positive_tail).mean()


def train_gate(model, prepared, stage, task, steps, rank_weight):
    """Use the existing gate optimizer, adding the rank loss on each full TRAIN cohort."""
    features = model._input(prepared)
    targets = stage.targets.double()
    positive = targets.bool()
    eligible = positive.any(dim=0) & (~positive).any(dim=0)
    images = len(prepared.image_means)
    counts = torch.bincount(prepared.score_inverse, minlength=images)
    person_weights = (counts[prepared.score_inverse].double() * images).reciprocal()
    with torch.no_grad():
        mix, _ = model._gate(features, images)
        torch.testing.assert_close(model._readout(prepared, mix), prepared.reference, rtol=0, atol=1e-9)

    optimizer = torch.optim.AdamW(model.parameters(), lr=gate.LEARNING_RATE, weight_decay=gate.WEIGHT_DECAY)
    trace = dict(bce=[], classwise=[], regularization=[], total=[])
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        mix, offsets = model._gate(features, images)
        logits = model._readout(prepared, mix)
        losses = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        bce = (losses.mean(dim=1) * person_weights).sum()
        regularization = gate.PENALTY * (offsets / gate.OFFSET_CAP).square().mean()
        loss = bce + regularization
        if rank_weight:
            ranking = classwise_loss(logits, positive, eligible)
            loss = loss + rank_weight * ranking
        else:
            ranking = classwise_loss(logits.detach(), positive, eligible)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite objective on task {task} step {step}')
        loss.backward()
        optimizer.step()
        for name, value in (('bce', bce), ('classwise', ranking), ('regularization', regularization), ('total', loss)):
            trace[name].append(float(value.detach()))

    model.eval()
    with torch.no_grad():
        scores, _ = model.forward_prepared(prepared)
        metrics = task_metrics(stage, scores.float().numpy(), task)
        final_ranking = classwise_loss(scores, positive, eligible)
    return dict(loss=trace, train_metrics=metrics, train_classwise=float(final_ranking),
                eligible_class_indices=eligible.nonzero().flatten().tolist(),
                positive_counts=positive.sum(dim=0).tolist(), train_people=len(targets),
                trainable_parameters=sum(p.numel() for p in model.parameters()))


def load_models(out, task):
    path, sidecar = fit_paths(out, task)
    metadata = read(sidecar)
    identity = metadata['identity']
    if identity['task'] != task or identity['fit_code_sha256'] != sha256_file(Path(__file__)):
        raise ValueError(f'Fit identity mismatch for task {task}')
    require_digest(path, metadata['weights_sha256'])
    states = torch.load(path, map_location='cpu', weights_only=True)
    if set(states) != set(METHODS):
        raise ValueError(f'Expected two paired gate states for task {task}')
    models = {}
    for name, state in states.items():
        model = legacy.WidthGate(gate.PCA_DIM, state['head_weights'], state['head_biases'])
        model.load_state_dict(state)
        models[name] = model.eval()
    return models


def fit(args):
    task, mode = args.task, args.mode
    smoke, steps = mode == 'smoke', STEPS[mode]
    path, sidecar = fit_paths(args.out, task)
    archive_path, archive_info = fit_paths(args.source, task)
    source_seal = args.source / 'validation_seal.json'
    signed = read(source_seal)['files']
    for prior in (archive_path, archive_info):
        require_digest(prior, signed[str(prior.relative_to(args.source))])

    train_dir = args.task0_source if task == 0 else args.source
    train_name = 'train.npz' if task == 0 else f'train/task{task}.npz'
    train_seal = train_dir / 'validation_seal.json'
    train_sha = read(train_seal)['files'][train_name]
    require_digest(train_dir / train_name, train_sha)
    history = read(archive_info)['history']
    if not smoke and history['selected_steps'] != steps:
        raise ValueError('The previous formal fit used a different step budget')

    code = (Path(__file__), Path(legacy.__file__), Path(gate.__file__))
    identity = dict(task=task, mode=mode, fit_code_sha256=sha256_file(code[0]),
                    shared_code_sha256={p.name: sha256_file(p) for p in code[1:]},
                    seed=gate.SEED, width=gate.PCA_DIM, steps=steps, temperature=TEMPERATURE,
                    rank_weight=RANK_WEIGHT, lr=gate.LEARNING_RATE, weight_decay=gate.WEIGHT_DECAY,
                    offset_penalty=gate.PENALTY, offset_cap=gate.OFFSET_CAP,
                    source_seal_sha256=sha256_file(source_seal),
                    train_seal_sha256=sha256_file(train_seal), train_sha256=train_sha,
                    historic_model_sha256=signed[str(archive_path.relative_to(args.source))])
    if sidecar.is_file():
        if read(sidecar)['identity'] != identity:
            raise ValueError(f'Existing fit has a different identity: {sidecar}')
        load_models(args.out, task)
        return
    if (args.out / 'validation_seal.json').exists():
        raise ValueError('Cannot fit any more models after Validation is locked')

    if task == 0:
        stage = task0.read_stage(train_dir, 'train', smoke)
        capture_identity = stage.identity
        heads = task0.load_heads(stage)
    else:
        capture, stage = eight.read_capture(train_dir, 'train', task, smoke)
        capture_identity = capture.identity
        heads = eight.head_rows(eight.checkpoint_state(capture_identity), task)
    prepared = gate.AnchorGate('fixed', *heads).prepare(stage)
    center, basis, _ = legacy.shared_pca(prepared)
    models = {name: legacy.initialize(gate.PCA_DIM, *heads, center, basis) for name in METHODS}
    for key, initial in models['bce'].state_dict().items():
        torch.testing.assert_close(models['rank'].state_dict()[key], initial, rtol=0, atol=0)

    histories = {}
    for name, model in models.items():
        histories[name] = train_gate(model, prepared, stage, task, steps, RANK_WEIGHT if name == 'rank' else 0.0)
        print(f'Task {task} {name}: TRAIN {histories[name]["train_metrics"]}', flush=True)
    if not smoke and len(histories['rank']['eligible_class_indices']) != stage.targets.shape[1]:
        raise ValueError(f'Task {task} is missing a class outcome from the formal TRAIN cohort')

    states = {name: model.state_dict() for name, model in models.items()}
    for key, buffer in models['bce'].named_buffers():
        torch.testing.assert_close(states['rank'][key], buffer, rtol=0, atol=0)
    if smoke:
        archived = legacy.initialize(gate.PCA_DIM, *heads, center, basis)
        legacy.train_gate(archived, prepared, stage, task, steps)
        reference = archived.state_dict()
    else:
        reference = torch.load(archive_path, map_location='cpu', weights_only=True)
    parity = {}
    for key, state in reference.items():
        torch.testing.assert_close(states['bce'][key], state, rtol=0, atol=1e-9,
                                   msg=f'Task {task} archived BCE {key}')
        parity[key] = float((states['bce'][key] - state).abs().max())
    if not any(not torch.equal(states['bce'][name], states['rank'][name])
               for name, _ in models['bce'].named_parameters()) and histories['rank']['eligible_class_indices']:
        raise ValueError('The ranking term did not change any fitted gate parameters')

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(states, temporary)
    temporary.replace(path)
    write_json(sidecar, dict(identity=identity, train_capture_identity=capture_identity,
                             steps=steps, images=len(stage.image_ids), people=len(stage.targets),
                             weights_sha256=sha256_file(path), histories=histories, baseline_parity=parity,
                             parity_reference='same_steps_legacy_smoke' if smoke else 'archived_bce'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=tuple(STEPS), required=True)
    parser.add_argument('--task', choices=range(len(TASK_SIZES)), type=int, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--task0-source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fit(parser.parse_args())
