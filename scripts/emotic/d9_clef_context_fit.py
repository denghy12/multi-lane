"""Fit Task 0 channel gates with a matched target or background masking probe."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as task0
from scripts.emotic import d9_cls_anchored_gate_model as gate
from scripts.emotic import d9_pca_width_fit as legacy
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_gate_eight_model import task_metrics
from scripts.emotic.d9_pca_width_fit import fit_paths
from scripts.emotic.evaluate_d9_relation import write_json


TASK = 0
MODES = ('bce', 'target', 'background')
PROBES = dict(target='target_masked', background='background_masked')
STEPS = dict(smoke=5, formal=100)


def contexts(stage, capture):
    """Pool each probe on identical eligible people within an original image.

    The final column is only an eligibility mask. The gate receives the five
    standardized differences or five zeros for an original lacking a paired probe.
    """
    for key, expected in (('sample_ids', stage.roster_ids), ('image_ids', stage.image_ids),
                          ('counts', stage.counts), ('reliable', stage.roster_reliable.numpy())):
        np.testing.assert_array_equal(capture[key], expected)

    people, images, n_labels = len(stage.roster_ids), len(stage.image_ids), stage.targets.shape[1]
    owners = torch.as_tensor(stage.roster_inverse, dtype=torch.long)
    target_ok, control_ok = (torch.as_tensor(capture[key]) for key in ('target_valid', 'control_valid'))
    if any(x.shape != (people,) or x.dtype != torch.bool for x in (target_ok, control_ok)):
        raise ValueError('Expected one boolean pair of mask eligibility flags per roster member')
    eligible = target_ok & control_ok
    counts = torch.bincount(owners[eligible], minlength=images)
    valid = counts > 0
    clean = torch.as_tensor(capture['clean'], dtype=torch.float64)
    pooled = {}
    for method, field in PROBES.items():
        altered = torch.as_tensor(capture[field], dtype=torch.float64)
        if any(x.shape != (people, n_labels) or not torch.isfinite(x).all() for x in (clean, altered)):
            raise ValueError('Expected native Full logits for each roster member and Task 0 label')
        deltas = (clean - altered)[eligible]
        sums = clean.new_zeros((images, n_labels)).index_add_(0, owners[eligible], deltas)
        pooled[method] = torch.cat((sums / counts.clamp_min(1)[:, None], valid[:, None]), dim=1)
    return pooled


class MaskGate(legacy.WidthGate):
    """Use the original gate with five additional inputs and the same frozen readout."""

    def __init__(self, heads, biases):
        super().__init__(gate.PCA_DIM, heads, biases)
        n_labels = len(biases[0])
        original = self.network[0]
        expanded = nn.Linear(original.in_features + n_labels, original.out_features, dtype=torch.float64)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :original.in_features].copy_(original.weight)
            expanded.bias.copy_(original.bias)
        self.network[0] = expanded
        self.register_buffer('probe_center', torch.zeros(n_labels, dtype=torch.float64))
        self.register_buffer('probe_scale', torch.ones(n_labels, dtype=torch.float64))

    @torch.no_grad()
    def fit_context(self, features):
        reliable = features[:, -1].bool()
        if reliable.any():
            values = features[reliable, :-1]
            scale = values.std(dim=0, unbiased=False)
            self.probe_center.copy_(values.mean(dim=0))
            self.probe_scale.copy_(torch.where(scale > 1e-8, scale, 1.0))

    def context_input(self, prepared, features):
        base = super()._input(prepared)
        if features.shape != (len(base), len(self.probe_center) + 1):
            raise ValueError('Expected per-original mask differences and their eligibility')
        if not torch.isfinite(features).all() or not ((features[:, -1] == 0) | (features[:, -1] == 1)).all():
            raise ValueError('Mask differences must be finite with a binary eligibility flag')
        normalized = (features[:, :-1] - self.probe_center) / self.probe_scale
        normalized = normalized.masked_fill(~features[:, -1:].bool(), 0.0)
        return torch.cat((base, normalized), dim=1)


def predict(model, prepared, features=None, gate_override=None):
    if gate_override is not None or not isinstance(model, MaskGate):
        return model.forward_prepared(prepared, gate_override)
    if features is None:
        raise ValueError('The mask gate needs its own per-original differences')
    weights, _ = model._gate(model.context_input(prepared, features), len(prepared.image_means))
    return model._readout(prepared, weights), weights


def initialize_augmented(base, features):
    model = MaskGate(base.head_weights, base.head_biases)
    with torch.no_grad():
        model.pca_center.copy_(base.pca_center)
        model.pca_basis.copy_(base.pca_basis)
        model.channel_basis.copy_(base.channel_basis)
        model.network[0].weight[:, :base.network[0].in_features].copy_(base.network[0].weight)
        model.network[0].bias.copy_(base.network[0].bias)
        model.network[-1].load_state_dict(base.network[-1].state_dict())
        model.fit_context(features)
    return model


def train_augmented(model, prepared, stage, features, steps):
    inputs = model.context_input(prepared, features)
    targets = stage.targets.double()
    n_images = len(prepared.image_means)
    counts = torch.bincount(prepared.score_inverse, minlength=n_images)
    importances = (counts[prepared.score_inverse].double() * n_images).reciprocal()

    optimizer = torch.optim.AdamW(model.parameters(), lr=gate.LEARNING_RATE, weight_decay=gate.WEIGHT_DECAY)
    trace = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        weights, offsets = model._gate(inputs, n_images)
        logits = model._readout(prepared, weights)
        losses = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        bce = (losses.mean(dim=1) * importances).sum()
        loss = bce + gate.PENALTY * (offsets / gate.OFFSET_CAP).square().mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite masked-context objective at step {step}')
        loss.backward()
        optimizer.step()
        trace.append(float(bce.detach()))
    model.eval()
    with torch.no_grad():
        predictions, _ = predict(model, prepared, features)
    return dict(bce_trace=trace, train_metrics=task_metrics(stage, predictions.float().numpy(), TASK),
                trainable_parameters=sum(p.numel() for p in model.parameters()),
                context_center=model.probe_center.tolist(), context_scale=model.probe_scale.tolist())


def load_models(out):
    checkpoint, summary = fit_paths(out, TASK)
    metadata = read(summary)
    if metadata['identity']['task'] != TASK or metadata['identity']['fit_code_sha256'] != sha256_file(Path(__file__)):
        raise ValueError('Fitted gate implementation or task differs from the saved identity')
    require_digest(checkpoint, metadata['weights_sha256'])
    states = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if set(states) != set(MODES):
        raise ValueError('Expected original, target-mask, and background-mask gates')
    models = {}
    for name, state in states.items():
        head_weights, head_biases = state['head_weights'], state['head_biases']
        model = (legacy.WidthGate(gate.PCA_DIM, head_weights, head_biases) if name == 'bce'
                 else MaskGate(head_weights, head_biases))
        model.load_state_dict(state)
        models[name] = model.eval()
    return models


def fit(args):
    from scripts.emotic.d9_clef_context_capture import load_capture, load_stage

    smoke, steps = args.mode == 'smoke', STEPS[args.mode]
    checkpoint, summary = fit_paths(args.out, TASK)
    historical, historical_meta = fit_paths(args.source, TASK)
    source_seal = args.source / 'validation_seal.json'
    signatures = read(source_seal)['files']
    for path in (historical, historical_meta):
        require_digest(path, signatures[str(path.relative_to(args.source))])
    if not smoke and read(historical_meta)['history']['selected_steps'] != steps:
        raise ValueError('Archived Task 0 BCE budget differs from the configured parity target')

    train_dir = args.task0_source
    train_seal = train_dir / 'validation_seal.json'
    train_sha = read(train_seal)['files']['train.npz']
    require_digest(train_dir / 'train.npz', train_sha)
    capture_root = args.capture_dir or args.out
    capture_path = capture_root / 'capture/train.npz'
    meta_path = capture_path.with_suffix('.json')
    code = (Path(__file__), Path(legacy.__file__), Path(gate.__file__))
    identity = dict(task=TASK, mode=args.mode, seed=gate.SEED, steps=steps, width=gate.PCA_DIM,
                    lr=gate.LEARNING_RATE, weight_decay=gate.WEIGHT_DECAY, offset_cap=gate.OFFSET_CAP,
                    offset_penalty=gate.PENALTY, fit_code_sha256=sha256_file(code[0]),
                    shared_code_sha256={p.name: sha256_file(p) for p in code[1:]},
                    historical_model_sha256=signatures[str(historical.relative_to(args.source))],
                    source_seal_sha256=sha256_file(source_seal), train_seal_sha256=sha256_file(train_seal),
                    train_sha256=train_sha, capture_sha256=sha256_file(capture_path),
                    capture_metadata_sha256=sha256_file(meta_path))
    if summary.is_file():
        if read(summary)['identity'] != identity:
            raise ValueError('Existing fit differs from current inputs')
        load_models(args.out)
        return
    if (args.out / 'validation_seal.json').exists():
        raise ValueError('Cannot fit any more gates after Validation is locked')

    stage = load_stage(args.source, train_dir, 'train', smoke)
    capture = load_capture(capture_root, stage, 'train', smoke)
    heads = task0.load_heads(stage)
    prepared = gate.AnchorGate('fixed', *heads).prepare(stage)
    features = contexts(stage, capture)
    valid_people = capture['target_valid'] & capture['control_valid']
    valid_images = int(features['target'][:, -1].sum())
    if not valid_images:
        raise ValueError('No original has a matched target/background comparison')
    center, basis, _ = legacy.shared_pca(prepared)
    base = legacy.initialize(gate.PCA_DIM, *heads, center, basis)
    models = {'bce': base, **{name: initialize_augmented(base, values) for name, values in features.items()}}
    with torch.no_grad():
        scores, ratios = predict(base, prepared)
        torch.testing.assert_close(scores, prepared.reference, rtol=0, atol=1e-9)
        for name, values in features.items():
            alt_scores, alt_ratios = predict(models[name], prepared, values)
            torch.testing.assert_close(alt_scores, scores, rtol=0, atol=1e-9)
            torch.testing.assert_close(alt_ratios, ratios, rtol=0, atol=1e-12)

    histories = {'bce': legacy.train_gate(base, prepared, stage, TASK, steps)}
    for name, values in features.items():
        histories[name] = train_augmented(models[name], prepared, stage, values, steps)
        if not torch.count_nonzero(models[name].network[0].weight[:, base.network[0].in_features:]):
            raise ValueError(f'The gate did not learn to use the {name} probe')
    if smoke:
        reference = legacy.initialize(gate.PCA_DIM, *heads, center, basis)
        legacy.train_gate(reference, prepared, stage, TASK, steps)
        archived = reference.state_dict()
    else:
        archived = torch.load(historical, map_location='cpu', weights_only=True)
    states = {name: model.state_dict() for name, model in models.items()}
    parity = {}
    for key, expected in archived.items():
        current = states['bce'][key]
        torch.testing.assert_close(current, expected, rtol=0, atol=1e-9, msg=f'Original BCE parity {key}')
        parity[key] = float((current - expected).abs().max())

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(states, temporary)
    temporary.replace(checkpoint)
    write_json(summary, dict(identity=identity, weights_sha256=sha256_file(checkpoint),
                             images=len(stage.image_ids), people=len(stage.targets),
                             roster_people=len(stage.roster_ids), matched_images=valid_images,
                             matched_roster_people=int(valid_people.sum()),
                             matched_scored_people=int(valid_people[stage.score_rows.numpy()].sum()),
                             histories=histories, baseline_parity=parity,
                             baseline_reference='same_steps_legacy_smoke' if smoke else 'archived_bce'))
    for name, history in histories.items():
        print(f'Task 0 {name}: TRAIN {history["train_metrics"]}', flush=True)
    print(f'Matched target/background probes for {valid_images}/{len(stage.image_ids)} TRAIN originals.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=tuple(STEPS), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--task0-source', type=Path, required=True)
    parser.add_argument('--capture-dir', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fit(parser.parse_args())
