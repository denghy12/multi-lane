"""Compare zero-start readout adaptation, with and without joint gate updates."""

import argparse
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as anchored
from scripts.emotic import d9_cls_anchored_gate_model as gate_model
from scripts.emotic import d9_cls_joint_readout_model as model
from scripts.emotic import d9_cls_readout_factorial_eval as factorial
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_box_attention_fit import assert_same_source
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_cls_linear_fit import score_delta
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits


OUT = Path('output/d9_cls_joint_readout/seed1')
STARTING_GATES = {'fixed_new': 'fixed', 'learned_new': 'learned', 'joint_new': 'learned'}
DYNAMIC_ARMS = ('learned_new', 'joint_new')
CONTRASTS = {
    'fixed_head_vs_old': ('fixed_new', 'fixed_old'),
    'learned_head_vs_old': ('learned_new', 'learned_old'),
    'learned_vs_fixed_new': ('learned_new', 'fixed_new'),
    'joint_vs_learned_new': ('joint_new', 'learned_new'),
    'joint_vs_fixed_new': ('joint_new', 'fixed_new'),
}
SEALED_FILES = ('fit.pt', 'fit.json', 'val_metrics.json', 'val_predictions.npz')
TEST_FILES = ('test.npz', 'test.json', 'test_predictions.npz', 'test_metrics.json')


def check_gate_update(incumbent, fitted, joint):
    original = incumbent.state_dict()
    actual = fitted.state_dict()
    parameters = set(dict(incumbent.named_parameters())) if joint else set()
    if original.keys() != actual.keys():
        raise ValueError('Gate state no longer matches its incumbent structure')
    maxima = {}
    for key, value in actual.items():
        if key in parameters:
            if not torch.isfinite(value).all():
                raise ValueError(f'Invalid jointly adapted gate parameter: {key}')
            maxima[key] = float((value - original[key]).abs().max())
        elif not torch.equal(original[key], value):
            raise ValueError(f'Original gate or frozen parameter changed: {key}')
    return maxima


@torch.no_grad()
def readout_input(stage, gate):
    prepared = gate.prepare(stage)
    native, weights = gate.forward_prepared(prepared)
    cls = gate.fused_features(prepared, weights).detach()
    if cls.requires_grad or cls.is_inference():
        raise ValueError('Fused CLS must be detached from the gate when scoring the readout')
    return prepared, weights, cls, native


@torch.no_grad()
def label_invariance(stage, gate, head, outputs):
    changed = readout_input(replace(stage, targets=1 - stage.targets), gate)
    for original, recreated in zip(outputs[1:], changed[1:]):
        torch.testing.assert_close(original, recreated, rtol=0, atol=0)
    torch.testing.assert_close(head(outputs[2]), head(changed[2]), rtol=0, atol=0)


def fit_arms(directory, stage, heads, startup, smoke):
    fitted, histories, means = {}, {}, {}
    patterns = anchored.face_patterns(stage)
    full_kernel, full_bias = heads[0][0], heads[1][0]
    original_features = factorial.detached_features(stage, startup, heads)
    for arm, source in STARTING_GATES.items():
        joint = arm == 'joint_new'
        with torch.no_grad():
            prior_scores = original_features[source][3]
            zero = model.ResidualMLP(full_kernel, full_bias).eval()
            zero_scores = zero(original_features[source][2])
            torch.testing.assert_close(zero_scores, prior_scores, rtol=0, atol=factorial.PARITY_ATOL)
        fitted_gate, fitted_head, details = model.fit_readout(stage, startup[source], joint=joint, smoke=smoke)
        fitted_gate.eval()
        fitted_head.eval()
        updates = check_gate_update(startup[source], fitted_gate, joint)
        fitted[arm] = (fitted_gate, fitted_head)
        with torch.no_grad():
            _, weights, cls, _ = readout_input(stage, fitted_gate)
            histories[arm] = dict(fit=details, max_abs_gate_parameter_delta=updates,
                                  zero_start_max_abs_difference=float((zero_scores - prior_scores).abs().max()),
                                  original_training_metrics=factorial.score(stage, prior_scores),
                                  adapted_training_metrics=factorial.score(stage, fitted_head(cls)),
                                  train_base_weight_stats=anchored.variation(
                                      anchored.checked_gates(weights, len(stage.image_ids))))
            if arm in DYNAMIC_ARMS:
                means[arm] = anchored.training_mean_gates(patterns, weights)
    path = directory / 'fit.pt'
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(arms={name: {'gate': gate.state_dict(), 'head': head.state_dict()}
                          for name, (gate, head) in fitted.items()}, train_means=means), temporary)
    temporary.replace(path)
    write_json(directory / 'fit.json', dict(task=0, smoke=smoke, train_identity=stage.identity,
               images=len(stage.image_ids), people=len(stage.sample_ids), histories=histories))
    return fitted, means


@torch.no_grad()
def report(directory, prior, split, stage, heads, startup, fitted, means):
    incumbent = factorial.detached_features(stage, startup, heads)
    archived = fuse_logits(*stage.branch_logits.unbind(dim=2), stage.reliable)
    parity = factorial.verify_incumbent(prior, split, stage, archived, incumbent)
    arrays = dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids, inverse=stage.inverse.numpy(),
                  targets=stage.targets.numpy(), reliable=stage.reliable.numpy())
    rows = {}

    def record(name, logits):
        arrays[f'{name}_logits'] = logits.numpy()
        arrays[f'{name}_image_bce'] = per_image_bce(stage, logits)
        rows[name] = factorial.score(stage, logits)

    record('archived_fixed', archived)
    for name, (_, _, _, scores) in incumbent.items():
        record(f'{name}_old', scores)
    patterns = anchored.face_patterns(stage)
    groups = anchored.gate_groups(patterns)
    for name, (gate, head) in fitted.items():
        outputs = readout_input(stage, gate)
        prepared, weights, cls, _ = outputs
        label_invariance(stage, gate, head, outputs)
        if name != 'joint_new':
            torch.testing.assert_close(weights, incumbent[STARTING_GATES[name]][1], rtol=0, atol=factorial.PARITY_ATOL)
            torch.testing.assert_close(cls, incumbent[STARTING_GATES[name]][2], rtol=0, atol=factorial.PARITY_ATOL)
        residual = head.residual_logits(cls)
        record(name, head.old_logits(cls) + residual)
        rows[name]['residual_logit_stats'] = dict(rms=float(residual.square().mean().sqrt()),
                                                max_abs=float(residual.abs().max()))
        rows[name]['base_weight_stats'] = anchored.variation(anchored.checked_gates(weights, len(stage.image_ids)))
        if name in DYNAMIC_ARMS:
            pooled, fallback = anchored.pooled_train_gates(patterns, means[name])
            mean_name = f'{name}_train_mean'
            record(mean_name, head(gate.fused_features(prepared, pooled)))
            rows[mean_name]['fallback_images'] = fallback
            rows[f'{name}_shuffled'] = factorial.shuffle_adapted(stage, gate, prepared, weights, head, groups)

    contrasts = {key: score_delta(rows[new], rows[old]) for key, (new, old) in CONTRASTS.items()}
    save_npz(directory / f'{split}_predictions.npz', **arrays)
    write_json(directory / f'{split}_metrics.json', dict(images=len(stage.image_ids), people=len(stage.sample_ids),
               roster_people=len(stage.cls), incumbent_parity=parity, label_invariance=True,
               metrics=rows, contrasts=contrasts))
    return {key: row['mAP'] for key, row in contrasts.items()}


def load_arms(directory, heads, startup):
    state = torch.load(directory / 'fit.pt', map_location='cpu', weights_only=True)
    if set(state['arms']) != set(STARTING_GATES) or set(state['train_means']) != set(DYNAMIC_ARMS):
        raise ValueError('Incomplete fitted gate, head, or TRAIN gate mean state')
    fitted = {}
    full_kernel, full_bias = heads[0][0], heads[1][0]
    for name, source in STARTING_GATES.items():
        gate = deepcopy(startup[source])
        head = model.ResidualMLP(full_kernel, full_bias)
        gate.load_state_dict(state['arms'][name]['gate'])
        head.load_state_dict(state['arms'][name]['head'])
        check_gate_update(startup[source], gate, name == 'joint_new')
        fitted[name] = (gate.eval(), head.eval())
    return fitted, state['train_means']


def code_digests():
    modules = dict(eval=__file__, fit_model=model.__file__, gates=gate_model.__file__,
                   prior_eval=anchored.__file__, parity_eval=factorial.__file__)
    return {name: sha256_file(Path(path)) for name, path in modules.items()}


def verify_seal(directory, prior):
    seal = read(directory / 'validation_seal.json')
    if seal['code_sha256'] != code_digests() or set(seal['files']) != set(SEALED_FILES):
        raise ValueError('Validation seal does not bind this exact joint readout code and evaluation files')
    if seal['prior_provenance'] != factorial.prior_provenance(prior):
        raise ValueError('The incumbent gate, TRAIN or Validation artifacts changed')
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)
    return seal


def run(split, smoke):
    phase = factorial.phase(smoke)
    directory, prior = OUT / phase, factorial.PRIOR_OUT / phase
    lock = directory / 'validation_seal.json'
    if split == 'val':
        if lock.is_file():
            verify_seal(directory, prior)
            print('Validation already sealed', flush=True)
            return
        provenance = factorial.prior_provenance(prior)
        directory.mkdir(parents=True, exist_ok=True)
        train, validation = (anchored.read_stage(prior, name, smoke) for name in ('train', 'val'))
        assert_same_source(train.identity, validation.identity)
        heads = anchored.load_heads(train)
        startup, _ = factorial.gates_and_means(prior, heads)
        fitted, means = fit_arms(directory, train, heads, startup, smoke)
        summary = report(directory, prior, split, validation, heads, startup, fitted, means)
        if factorial.prior_provenance(prior) != provenance:
            raise ValueError('The incumbent inputs changed during fitting')
        write_json(lock, dict(code_sha256=code_digests(), prior_provenance=provenance,
                              files={name: sha256_file(directory / name) for name in SEALED_FILES}))
    else:
        seal = verify_seal(directory, prior)
        fit = read(directory / 'fit.json')
        if fit['smoke'] != smoke:
            raise ValueError('Requested Test phase differs from the sealed Validation fit')
        test = anchored.read_stage(prior, 'test', smoke, seal['prior_provenance']['validation_seal_sha256'])
        assert_same_source(fit['train_identity'], test.identity)
        heads = anchored.load_heads(test)
        startup, _ = factorial.gates_and_means(prior, heads)
        fitted, means = load_arms(directory, heads, startup)
        summary = report(directory, prior, split, test, heads, startup, fitted, means)
        write_json(directory / 'test_manifest.json', dict(validation_seal_sha256=sha256_file(lock),
                   previous_test_files={name: sha256_file(prior / name) for name in TEST_FILES},
                   files={name: sha256_file(directory / name) for name in TEST_FILES[2:]}))
    print(split, {'contrasts_mAP': summary}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split, args.smoke)
