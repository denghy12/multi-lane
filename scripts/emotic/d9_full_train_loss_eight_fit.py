"""Fit each frozen per-image, per-dimension CLS gate on its full TRAIN stage."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as task0
from scripts.emotic import d9_cls_anchored_gate_model as gate
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_full_train_gate_loss_fit as prior
from scripts.emotic import d9_literature_fusion_losses as literature
from scripts.emotic import d9_pca_width_fit as legacy
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_gate_eight_model import task_metrics
from scripts.emotic.evaluate_d9_relation import write_json


METHODS = ('bce', 'asl4', 'balanced_bce', 'guard01', 'db', 'hill')
LITERATURE_METHODS = ('db', 'hill')


def fit_paths(out, task, method):
    path = Path(out) / 'fit' / f'task{task}_{method}.pt'
    return path, path.with_suffix('.json')


def load_models(out, task, names=None):
    models = {}
    fit_digest = sha256_file(Path(__file__))
    for name in METHODS if names is None else names:
        if name not in METHODS:
            raise ValueError(f'Unknown loss gate {name}')
        path, sidecar = fit_paths(out, task, name)
        report = read(sidecar)
        identity = report['identity']
        expected = (name, task, fit_digest)
        actual = (identity['method'], identity['task'], identity['fit_code_sha256'])
        if actual != expected:
            raise ValueError(f'Fit identity mismatch for Task {task}, {name}')
        require_digest(path, report['weights_sha256'])
        state = torch.load(path, map_location='cpu', weights_only=True)
        model = legacy.WidthGate(gate.PCA_DIM, state['head_weights'], state['head_biases'])
        model.load_state_dict(state)
        models[name] = model.eval()
    return models


def classification_elements(method, targets, person_weights):
    if method in LITERATURE_METHODS:
        return literature.literature_objective(method, targets)
    if method in prior.GAMMA_NEG:
        gamma = prior.GAMMA_NEG[method]

        def elements(logits, _bce):
            return prior.asymmetric_elements(logits, targets, gamma)

        return elements, dict(gamma_pos=0., gamma_neg=gamma, clip=prior.ASL_CLIP, eps=prior.ASL_EPS)
    if method == 'balanced_bce':
        with torch.no_grad():
            factors = prior.balanced_factors(targets, person_weights)
            per_label_factors = torch.where(targets.bool(), factors[1], factors[0])

        def elements(_logits, bce):
            return bce * per_label_factors

        return elements, dict(factor_limits=list(prior.BALANCE_FACTOR_LIMITS), factors_neg_pos=factors.tolist())

    def bce_elements(_logits, bce):
        return bce

    return bce_elements, {}


def train_gate(model, prepared, stage, task, steps, method):
    features = model._input(prepared)
    targets = stage.targets.double()
    n_images = len(prepared.image_means)
    counts = torch.bincount(prepared.score_inverse, minlength=n_images)
    person_weights = (counts[prepared.score_inverse].double() * n_images).reciprocal()
    elements, objective_config = classification_elements(method, targets, person_weights)
    with torch.no_grad():
        initial_weights, _ = model._gate(features, n_images)
        fixed_logits = model._readout(prepared, initial_weights)
        torch.testing.assert_close(fixed_logits, prepared.reference, atol=1e-9, rtol=0.)
        pairs = prior.guard_pairs(fixed_logits, targets, prepared.score_inverse, stage.sample_ids)
        guard, active = prior.fixed_order_guard(fixed_logits, pairs)
        if float(guard) != 0. or float(active) != 0.:
            raise ValueError('The fixed ordering must have zero guard loss')
        fixed_digest = prior.tensor_digest({'fixed_logits': fixed_logits})
        pair_digest = prior.tensor_digest({'indices': pairs[0], 'margins': pairs[1]})
        initial_metrics = task_metrics(stage, fixed_logits.float().numpy(), task)

    optimizer = torch.optim.AdamW(model.parameters(), lr=gate.LEARNING_RATE, weight_decay=gate.WEIGHT_DECAY)
    trace = []
    guard_lambda = prior.GUARD_WEIGHTS.get(method, 0.)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        weights, offsets = model._gate(features, n_images)
        logits = model._readout(prepared, weights)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        weighted_elements = elements(logits) if method in LITERATURE_METHODS else elements(logits, bce)
        objective = (weighted_elements.mean(dim=1) * person_weights).sum()
        offset_penalty = gate.PENALTY * (offsets / gate.OFFSET_CAP).square().mean()
        loss = objective + offset_penalty
        if guard_lambda:
            ref_guard, fraction = prior.fixed_order_guard(logits, pairs)
            loss = loss + guard_lambda * ref_guard
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite gate loss for Task {task}, {method} at step {step + 1}')
        loss.backward()
        with torch.no_grad():
            grad_norm = torch.stack([p.grad.norm() for p in model.parameters()]).norm()
            if not torch.isfinite(grad_norm):
                raise ValueError(f'Nonfinite gate gradient for Task {task}, {method} at step {step + 1}')
            row = dict(step=step + 1, total=float(loss), classification=float(objective),
                       bce=float((bce.mean(1) * person_weights).sum()), offset_penalty=float(offset_penalty),
                       gate_gradient_l2=float(grad_norm))
            if guard_lambda:
                row.update(guard=float(ref_guard), guard_active_fraction=float(fraction))
            trace.append(row)
        optimizer.step()
    model.eval()
    with torch.no_grad():
        scores, final_weights = model.forward_prepared(prepared)
        metrics = task_metrics(stage, scores.float().numpy(), task)
        weights = final_weights.mean(dim=2)
        final_guard, final_fraction = prior.fixed_order_guard(scores, pairs)
        drift = (final_weights - initial_weights).abs().mean((0, 2)).tolist()
    return dict(initial_metrics=initial_metrics, train_metrics=metrics, trace=trace, train_people=len(targets),
                positives=targets.sum(0).long().tolist(), objective=objective_config,
                trainable_parameters=sum(p.numel() for p in model.parameters()),
                guard_pairs_per_class=pairs[2].tolist(), guard_pairs_sha256=pair_digest,
                fixed_logits_sha256=fixed_digest, final_guard_loss=float(final_guard),
                final_guard_active_fraction=float(final_fraction), mean_weight=weights.mean(0).tolist(),
                image_weight_sd=weights.std(0, unbiased=False).tolist(), mean_weight_change_abs=drift)


def signed_files(directory, filenames):
    seal = directory / 'validation_seal.json'
    files = read(seal)['files']
    for filename in filenames:
        require_digest(directory / filename, files[filename])
    return sha256_file(seal), files


def prior_task0_archive(directory, mode, method, train_sha):
    if directory is None or mode != 'formal' or method not in prior.METHODS:
        return None, None
    path, info = prior.fit_paths(directory, method)
    _, files = signed_files(directory, [str(p.relative_to(directory)) for p in (path, info)])
    identity = read(info)['identity']
    if (identity['mode'], identity['method'], identity['task'], identity['train_sha256'],
            identity['fit_code_sha256']) != (mode, method, 0, train_sha, sha256_file(Path(prior.__file__))):
        raise ValueError(f'Unexpected archived Task 0 identity: {info}')
    return path, files[str(path.relative_to(directory))]


def state_parity(trained, reference, description):
    if trained.keys() != reference.keys():
        raise ValueError(f'{description}: gate state keys differ')
    differences = {}
    for key, state in reference.items():
        torch.testing.assert_close(trained[key], state, atol=1e-9, rtol=0., msg=f'{description}: {key}')
        differences[key] = float((trained[key] - state).abs().max())
    return differences


def fit(args):
    task, method, mode = args.task, args.method, args.mode
    smoke, steps = mode == 'smoke', prior.STEPS[mode]
    path, sidecar = fit_paths(args.out, task, method)
    archive_path, archive_info = legacy.fit_paths(args.source, task)
    archive_name = str(archive_path.relative_to(args.source))
    source_seal, source_files = signed_files(args.source, [archive_name, str(archive_info.relative_to(args.source))])
    if not smoke and read(archive_info)['history']['selected_steps'] != steps:
        raise ValueError('The archived formal fit uses a different step budget')

    train_dir = args.task0_source if task == 0 else args.source
    train_name = 'train.npz' if task == 0 else f'train/task{task}.npz'
    train_seal, train_files = signed_files(train_dir, [train_name, str(Path(train_name).with_suffix('.json'))])
    old_task0_path, old_task0_sha = (prior_task0_archive(args.previous_task0, mode, method, train_files[train_name])
                                    if task == 0 else (None, None))
    shared = (legacy.__file__, gate.__file__, task0.__file__, eight.__file__, prior.__file__, literature.__file__)
    identity = dict(method=method, task=task, mode=mode, steps=steps, seed=gate.SEED, width=gate.PCA_DIM,
                    gt_neighbors=prior.GUARD_MAX_NEIGHBORS,
                    reference_margin_fraction=prior.REFERENCE_MARGIN_FRACTION,
                    guard_lambda=prior.GUARD_WEIGHTS.get(method, 0.), lr=gate.LEARNING_RATE,
                    weight_decay=gate.WEIGHT_DECAY, offset_penalty=gate.PENALTY, offset_cap=gate.OFFSET_CAP,
                    fit_code_sha256=sha256_file(Path(__file__)), source_seal_sha256=source_seal,
                    train_seal_sha256=train_seal, train_sha256=train_files[train_name],
                    archived_bce_sha256=source_files[archive_name], archived_task0_loss_sha256=old_task0_sha,
                    shared_code_sha256={Path(p).name: sha256_file(Path(p)) for p in shared})
    if sidecar.is_file():
        if read(sidecar)['identity'] != identity:
            raise ValueError(f'Existing fit has a different identity: {sidecar}')
        load_models(args.out, task, names=(method,))
        return
    if (args.out / 'validation_seal.json').exists():
        raise ValueError('Cannot write a new fit after the Validation seal is created')

    if task == 0:
        stage = task0.read_stage(train_dir, 'train', smoke)
        capture_identity = stage.identity
        heads = task0.load_heads(stage)
    else:
        capture, stage = eight.read_capture(train_dir, 'train', task, smoke)
        capture_identity = capture.identity
        heads = eight.head_rows(eight.checkpoint_state(capture_identity), task)
    prepared = gate.AnchorGate('fixed', *heads).prepare(stage)
    center, basis, eigvals = legacy.shared_pca(prepared)
    model = legacy.initialize(gate.PCA_DIM, *heads, center, basis)
    initial_gate_sha256 = prior.tensor_digest(model.state_dict())
    history = train_gate(model, prepared, stage, task, steps, method)
    history['retained_train_variance'] = float(eigvals[:gate.PCA_DIM].sum() / eigvals.sum())
    trained = model.state_dict()
    parity, old_task0_parity = None, None
    if method == 'bce':
        if smoke:
            baseline = legacy.initialize(gate.PCA_DIM, *heads, center, basis)
            legacy.train_gate(baseline, prepared, stage, task, steps)
            reference = baseline.state_dict()
        else:
            reference = torch.load(archive_path, map_location='cpu', weights_only=True)
        parity = state_parity(trained, reference, f'Original Task {task} BCE')
    if old_task0_path is not None:
        reference = torch.load(old_task0_path, map_location='cpu', weights_only=True)
        old_task0_parity = state_parity(trained, reference, f'Prior Task 0 {method}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(trained, temporary)
    temporary.replace(path)
    write_json(sidecar, dict(identity=identity, weights_sha256=sha256_file(path), images=len(stage.image_ids),
                             people=len(stage.targets), full_roster_people=len(stage.cls),
                             train_capture_identity=capture_identity, initial_gate_sha256=initial_gate_sha256,
                             history=history, baseline_parity=parity, previous_task0_parity=old_task0_parity))
    print(f'Task {task}, {method}: TRAIN {history["train_metrics"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--mode', choices=tuple(prior.STEPS), required=True)
    parser.add_argument('--task', type=int, choices=eight.TASKS, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--task0-source', type=Path, required=True)
    parser.add_argument('--previous-task0', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fit(parser.parse_args())
