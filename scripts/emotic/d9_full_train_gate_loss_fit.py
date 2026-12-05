"""Train the same Task 0 CLS gate with ASL, balanced BCE, or a fixed-order guard."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as task0
from scripts.emotic import d9_cls_anchored_gate_model as gate
from scripts.emotic import d9_pca_width_fit as legacy
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_gate_eight_model import task_metrics
from scripts.emotic.evaluate_d9_relation import write_json


TASK = 0
STEPS = {'smoke': 5, 'formal': 100}
GAMMA_NEG = {'asl2': 2.0, 'asl4': 4.0}
GUARD_WEIGHTS = {'guard01': .1, 'guard03': .3}
METHODS = ('bce', *GAMMA_NEG, 'balanced_bce', *GUARD_WEIGHTS)
ASL_CLIP = .05
ASL_EPS = 1e-8
GUARD_MAX_NEIGHBORS = 8
REFERENCE_MARGIN_FRACTION = .5
BALANCE_FACTOR_LIMITS = (.5, 3.)


def asymmetric_elements(logits, targets, gamma_neg, clip=ASL_CLIP, eps=ASL_EPS):
    """ASL with a BCE positive term and detached negative focal weight."""
    probabilities = logits.sigmoid()
    if clip:
        negative_prob = (1. - probabilities + clip).clamp(max=1.)
        negative_loss = -negative_prob.clamp_min(eps).log()
        negative_weight = (1. - negative_prob).pow(gamma_neg)
    else:
        negative_loss = F.softplus(logits)
        negative_weight = probabilities.pow(gamma_neg)
    positive_loss = F.softplus(-logits)
    return torch.where(targets.bool(), positive_loss, negative_loss * negative_weight.detach())


def balanced_factors(targets, person_weights):
    """Normalize the clipped inverse-square-root factors per class on TRAIN."""
    prevalence = (targets * person_weights[:, None]).sum(0).clamp(0., 1.)
    label_frequency = torch.stack((1. - prevalence, prevalence))
    factors = (2. * label_frequency).rsqrt().clamp(*BALANCE_FACTOR_LIMITS)
    return factors / (factors * label_frequency).sum(0)


def guard_pairs(reference, targets, image_index, sample_ids, max_neighbors=GUARD_MAX_NEIGHBORS):
    """Find nearby, correctly ordered same-label positive/negative TRAIN pairs."""
    scores = reference.detach().numpy()
    positives = targets.numpy().astype(bool)
    owners = np.asarray(image_index)
    ids = np.asarray(sample_ids)
    id_rank = np.argsort(np.argsort(ids, kind='stable'), kind='stable')
    pairs = []
    for col, (values, positive) in enumerate(zip(scores.T, positives.T)):
        neg = np.flatnonzero(~positive)
        sorted_neg = neg[np.lexsort((-id_rank[neg], values[neg]))]
        candidates = values[sorted_neg]
        pos = np.flatnonzero(positive)
        # Use a strict lower bound. Scanning backwards visits closer scores first
        # and breaks score ties by ascending participant identifier.
        ends = candidates.searchsorted(values[pos], side='left')
        for i, end in zip(pos, ends):
            kept = 0
            for j in sorted_neg[:end][::-1]:
                if owners[i] == owners[j]:
                    continue
                pairs.append((i, j, col))
                kept += 1
                if kept == max_neighbors:
                    break
    index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 3)
    i, j, col = index.T
    margin = (reference[i, col] - reference[j, col]).detach() * REFERENCE_MARGIN_FRACTION
    counts = torch.bincount(col, minlength=targets.shape[1])
    return index, margin, counts


def fixed_order_guard(logits, pairs):
    """Penalize moves below half the baseline margin, with equal class weight."""
    index, margin, counts = pairs
    if not len(index):
        return logits.sum() * 0., logits.new_zeros(())
    i, j, col = index.T
    violation = (margin - (logits[i, col] - logits[j, col])).relu()
    pair_weight = (counts[col] * (counts > 0).sum()).double().reciprocal()
    return (violation * pair_weight).sum(), (violation > 0).double().mean()


def tensor_digest(tensors):
    h = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        value = value.detach().cpu().contiguous().numpy()
        h.update(repr((name, value.shape, str(value.dtype))).encode())
        h.update(value.tobytes())
    return h.hexdigest()


def train_gate(model, prepared, stage, steps, method):
    features = model._input(prepared)
    targets = stage.targets.double()
    n_images = len(prepared.image_means)
    counts = torch.bincount(prepared.score_inverse, minlength=n_images)
    person_weights = (counts[prepared.score_inverse].double() * n_images).reciprocal()
    with torch.no_grad():
        initial_weights, _ = model._gate(features, n_images)
        fixed_logits = model._readout(prepared, initial_weights)
        torch.testing.assert_close(fixed_logits, prepared.reference, atol=1e-9, rtol=0.)
        pairs = guard_pairs(fixed_logits, targets, prepared.score_inverse, stage.sample_ids)
        factors = balanced_factors(targets, person_weights)
        per_label_factors = torch.where(targets.bool(), factors[1], factors[0])
        guard, active = fixed_order_guard(fixed_logits, pairs)
        if float(guard) != 0. or float(active) != 0.:
            raise ValueError('The fixed ordering must have zero guard loss')
        fixed_digest = tensor_digest({'fixed_logits': fixed_logits})
        pair_digest = tensor_digest({'indices': pairs[0], 'margins': pairs[1]})

    optimizer = torch.optim.AdamW(model.parameters(), lr=gate.LEARNING_RATE, weight_decay=gate.WEIGHT_DECAY)
    trace = []
    guard_lambda = GUARD_WEIGHTS.get(method, 0.)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        weights, offsets = model._gate(features, n_images)
        logits = model._readout(prepared, weights)
        bce_elements = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        weighted_elements = bce_elements
        if method in GAMMA_NEG:
            weighted_elements = asymmetric_elements(logits, targets, GAMMA_NEG[method])
        elif method == 'balanced_bce':
            weighted_elements = bce_elements * per_label_factors
        objective = (weighted_elements.mean(dim=1) * person_weights).sum()
        offset_penalty = gate.PENALTY * (offsets / gate.OFFSET_CAP).square().mean()
        ref_guard, fraction = fixed_order_guard(logits if guard_lambda else logits.detach(), pairs)
        loss = objective + offset_penalty
        if guard_lambda:
            loss = loss + guard_lambda * ref_guard
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite {method} gate loss at step {step}')
        loss.backward()
        with torch.no_grad():
            grad_norm = torch.stack([p.grad.norm() for p in model.parameters()]).norm()
            if not torch.isfinite(grad_norm):
                raise ValueError(f'Nonfinite {method} gate gradient at step {step}')
            trace.append(dict(step=step + 1, total=float(loss), classification=float(objective),
                              bce=float((bce_elements.mean(1) * person_weights).sum()),
                              guard=float(ref_guard), guard_active_fraction=float(fraction),
                              offset_penalty=float(offset_penalty), gate_gradient_l2=float(grad_norm)))
        optimizer.step()
    model.eval()
    with torch.no_grad():
        scores, final_weights = model.forward_prepared(prepared)
        metrics = task_metrics(stage, scores.float().numpy(), TASK)
        weights = final_weights.mean(dim=2)
        final_guard, final_fraction = fixed_order_guard(scores, pairs)
        drift = (final_weights - initial_weights).abs().mean((0, 2)).tolist()
    return dict(train_metrics=metrics, trace=trace, train_people=len(targets),
                positives=targets.sum(0).long().tolist(), trainable_parameters=sum(p.numel() for p in model.parameters()),
                guard_pairs_per_class=pairs[2].tolist(), guard_pairs_sha256=pair_digest,
                fixed_logits_sha256=fixed_digest, final_guard_loss=float(final_guard),
                final_guard_active_fraction=float(final_fraction), balance_factors_neg_pos=factors.tolist(),
                mean_weight=weights.mean(0).tolist(), image_weight_sd=weights.std(0, unbiased=False).tolist(),
                mean_weight_change_abs=drift)


def fit_paths(out, name):
    path = Path(out) / 'fit' / f'{name}.pt'
    return path, path.with_suffix('.json')


def load_models(out, names=None):
    models = {}
    for name in METHODS if names is None else names:
        if name not in METHODS:
            raise ValueError(f'Unknown loss gate {name}')
        path, sidecar = fit_paths(out, name)
        report = read(sidecar)
        identity = report['identity']
        expected = (name, TASK, sha256_file(Path(__file__)))
        actual = (identity['method'], identity['task'], identity['fit_code_sha256'])
        if actual != expected:
            raise ValueError(f'Fit identity mismatch for {name}')
        require_digest(path, report['weights_sha256'])
        state = torch.load(path, map_location='cpu', weights_only=True)
        model = legacy.WidthGate(gate.PCA_DIM, state['head_weights'], state['head_biases'])
        model.load_state_dict(state)
        models[name] = model.eval()
    return models


def fit(args):
    name, mode = args.method, args.mode
    smoke, steps = mode == 'smoke', STEPS[mode]
    path, sidecar = fit_paths(args.out, name)
    archive_path, archive_info = legacy.fit_paths(args.source, TASK)
    source_seal = args.source / 'validation_seal.json'
    source_files = read(source_seal)['files']
    for prior in (archive_path, archive_info):
        require_digest(prior, source_files[str(prior.relative_to(args.source))])
    if not smoke and read(archive_info)['history']['selected_steps'] != steps:
        raise ValueError('The archived formal fit uses a different step budget')

    train_dir = args.task0_source
    train_seal = train_dir / 'validation_seal.json'
    train_files = read(train_seal)['files']
    for filename in ('train.npz', 'train.json'):
        require_digest(train_dir / filename, train_files[filename])
    shared = (legacy.__file__, gate.__file__, task0.__file__)
    identity = dict(method=name, task=TASK, mode=mode, steps=steps, seed=gate.SEED, width=gate.PCA_DIM,
                    gt_neighbors=GUARD_MAX_NEIGHBORS, reference_margin_fraction=REFERENCE_MARGIN_FRACTION,
                    guard_lambda=GUARD_WEIGHTS.get(name), gamma_neg=GAMMA_NEG.get(name),
                    asl_clip=ASL_CLIP, asl_eps=ASL_EPS, balance_limits=list(BALANCE_FACTOR_LIMITS),
                    lr=gate.LEARNING_RATE, weight_decay=gate.WEIGHT_DECAY, offset_penalty=gate.PENALTY,
                    offset_cap=gate.OFFSET_CAP, fit_code_sha256=sha256_file(Path(__file__)),
                    source_seal_sha256=sha256_file(source_seal), train_seal_sha256=sha256_file(train_seal),
                    train_sha256=train_files['train.npz'], archived_bce_sha256=sha256_file(archive_path),
                    shared_code_sha256={Path(p).name: sha256_file(Path(p)) for p in shared})
    if sidecar.is_file():
        if read(sidecar)['identity'] != identity:
            raise ValueError(f'Existing fit has a different identity: {sidecar}')
        load_models(args.out, names=(name,))
        return
    if (args.out / 'validation_seal.json').exists():
        raise ValueError('Cannot write a new fit after the Validation seal is created')

    stage = task0.read_stage(train_dir, 'train', smoke)
    heads = task0.load_heads(stage)
    prepared = gate.AnchorGate('fixed', *heads).prepare(stage)
    center, basis, _ = legacy.shared_pca(prepared)
    model = legacy.initialize(gate.PCA_DIM, *heads, center, basis)
    initial_gate_sha256 = tensor_digest(model.state_dict())
    history = train_gate(model, prepared, stage, steps, name)
    trained = model.state_dict()
    parity = None
    if name == 'bce':
        if smoke:
            baseline = legacy.initialize(gate.PCA_DIM, *heads, center, basis)
            legacy.train_gate(baseline, prepared, stage, TASK, steps)
            reference = baseline.state_dict()
        else:
            reference = torch.load(archive_path, map_location='cpu', weights_only=True)
        parity = {}
        for key, state in reference.items():
            torch.testing.assert_close(trained[key], state, atol=1e-9, rtol=0., msg=f'Original BCE: {key}')
            parity[key] = float((trained[key] - state).abs().max())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(trained, temporary)
    temporary.replace(path)
    write_json(sidecar, dict(identity=identity, weights_sha256=sha256_file(path), images=len(stage.image_ids),
                             people=len(stage.targets), full_roster_people=len(stage.cls),
                             train_capture_identity=stage.identity, initial_gate_sha256=initial_gate_sha256,
                             history=history, baseline_parity=parity))
    print(f'{name}: TRAIN {history["train_metrics"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--mode', choices=tuple(STEPS), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--task0-source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fit(parser.parse_args())
