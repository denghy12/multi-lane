"""Fit independent fusion readouts on matched seen and unseen original images."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as anchored
from scripts.emotic import d9_cls_exposure_capture as capture
from scripts.emotic import d9_cls_exposure_gate as gate_model
from scripts.emotic import d9_cls_exposure_match as match
from scripts.emotic import d9_cls_joint_readout_eval as joint_eval
from scripts.emotic import d9_cls_joint_readout_model as readout
from scripts.emotic import d9_cls_readout_factorial_eval as factorial
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_box_attention_fit import assert_same_source
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_cls_linear_fit import score_delta
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits


GROUPS = ('seen', 'unseen')
ARMS = {'fixed_new': 'fixed', 'full_new': 'full', 'visible_new': 'visible'}
DYNAMIC = ('full_new', 'visible_new')
SEALED_FILES = ('train.npz', 'train.json', 'val.npz', 'val.json', 'match.json', 'match.npz', 'fit.pt',
                'fit.json', 'val_metrics.json', 'val_predictions.npz')


def read_exposure(directory, stage):
    with np.load(directory / 'train.npz', allow_pickle=False) as saved:
        exposure = saved['exposure']
        if (exposure.shape != (len(stage.sample_ids),) or exposure.dtype != np.bool_
                or not np.array_equal(saved['sample_ids'], stage.sample_ids)):
            raise ValueError('Branch exposure does not align with the frozen scoring order')
    roles = read(Path(stage.identity['source_path']) / 'train_image_roles.json')
    image_roles = [roles[image] for image in stage.image_ids]
    if any(role not in ('branch', 'fusion') for role in image_roles):
        raise ValueError('Unexpected original-image role in the equal90 TRAIN cohort')
    expected = np.array([role == 'branch' for role in image_roles])
    if not np.array_equal(exposure, expected[stage.inverse.numpy()]):
        raise ValueError('Branch exposure differs from the original-image roles')
    return exposure


def matching(directory, stage):
    exposure = read_exposure(directory, stage)
    groups, summary = match.match_roles(stage, exposure)
    if set(groups) != set(GROUPS):
        raise ValueError('Expected both matched exposure groups')
    seen, unseen = (groups[name].image_ids for name in GROUPS)
    if not len(seen) or len(seen) != len(unseen) or set(seen).intersection(unseen):
        raise ValueError('Matched groups must have equal numbers of disjoint original images')
    role = dict(zip(stage.image_ids[stage.inverse.numpy()], exposure.tolist()))
    for cohort, expected in (('seen', True), ('unseen', False)):
        if any(role[image] != expected for image in groups[cohort].image_ids):
            raise ValueError('Matched originals do not all have their declared frozen-branch exposure')
    save_npz(directory / 'match.npz', **{
        f'{name}_{key}': getattr(part, key) for name, part in groups.items() for key in ('image_ids', 'sample_ids')
    })
    write_json(directory / 'match.json', summary)
    return groups


def new_gate(mode, heads, stage=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(readout.SEED)
        return gate_model.make_gate(mode, heads, stage=stage).eval()


def require_fixed_prior(gate, stage, expected, fixed_cls):
    _, weights, cls, logits = joint_eval.readout_input(stage, gate)
    prior = weights.new_tensor([.64, .16, .20]).view(1, 3, 1).expand_as(weights)
    torch.testing.assert_close(weights, prior, rtol=0, atol=anchored.PARITY_ATOL)
    torch.testing.assert_close(cls, fixed_cls, rtol=0, atol=anchored.PARITY_ATOL)
    torch.testing.assert_close(logits, expected, rtol=0, atol=anchored.PARITY_ATOL)
    zero = readout.ResidualMLP(gate.head_weights[0], gate.head_biases[0]).eval()
    with torch.no_grad():
        zero_logits = zero(cls)
    torch.testing.assert_close(zero_logits, expected, rtol=0, atol=anchored.PARITY_ATOL)
    return dict(max_abs_logit_difference=float((zero_logits - expected).abs().max()),
                max_abs_feature_difference=float((cls - fixed_cls).abs().max()))


def require_old_head(head, heads):
    torch.testing.assert_close(head.base_weight, heads[0][0].double(), rtol=0, atol=0)
    torch.testing.assert_close(head.base_bias, heads[1][0].double(), rtol=0, atol=0)


def fit_groups(directory, training, matched, heads, smoke):
    fitted, histories, means = {}, {}, {}
    for group in GROUPS:
        stage = matched[group]
        reference = anchored.native_reference(stage, heads)
        _, _, fixed_cls, _ = joint_eval.readout_input(stage, new_gate('fixed', heads))
        patterns = anchored.face_patterns(stage)
        fitted[group], histories[group], means[group] = {}, {}, {}
        for arm, mode in ARMS.items():
            moving = arm in DYNAMIC
            gate = new_gate(mode, heads, stage if moving else None)
            startup = require_fixed_prior(gate, stage, reference, fixed_cls)
            trained_gate, trained_head, details = readout.fit_readout(stage, gate, joint=moving, smoke=smoke)
            changes = joint_eval.check_gate_update(gate, trained_gate, moving)
            require_old_head(trained_head, heads)
            fitted[group][arm] = (trained_gate.eval(), trained_head.eval())
            _, weights, cls, _ = joint_eval.readout_input(stage, trained_gate)
            with torch.no_grad():
                histories[group][arm] = dict(
                    train=details, original_images=len(stage.image_ids), scored_people=len(stage.sample_ids),
                    startup=startup, max_abs_gate_parameter_delta=changes,
                    training_metrics=factorial.score(stage, trained_head(cls)),
                    training_gate_stats=anchored.variation(anchored.checked_gates(weights, len(stage.image_ids))),
                )
            if moving:
                means[group][arm] = anchored.training_mean_gates(patterns, weights)
    path = directory / 'fit.pt'
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    states = {group: {name: {'gate': gate.state_dict(), 'head': head.state_dict()}
                      for name, (gate, head) in arms.items()} for group, arms in fitted.items()}
    torch.save(dict(arms=states, train_means=means), temporary)
    temporary.replace(path)
    write_json(directory / 'fit.json', dict(task=0, smoke=smoke, train_identity=training.identity,
               train_full_images=len(training.image_ids), seed=readout.SEED,
               steps=readout.SMOKE_STEPS if smoke else readout.STEPS,
               head_learning_rate=readout.HEAD_LEARNING_RATE, gate_learning_rate=readout.GATE_LEARNING_RATE,
               weight_decay=readout.WEIGHT_DECAY, head_penalty=readout.HEAD_PENALTY, treatments=histories))
    return fitted, means


def load_groups(directory, heads):
    saved = torch.load(directory / 'fit.pt', map_location='cpu', weights_only=True)
    if set(saved['arms']) != set(GROUPS) or set(saved['train_means']) != set(GROUPS):
        raise ValueError('Incomplete set of matched fitted arms or TRAIN mean gates')
    fitted = {}
    for group in GROUPS:
        fitted[group] = {}
        if set(saved['arms'][group]) != set(ARMS) or set(saved['train_means'][group]) != set(DYNAMIC):
            raise ValueError(f'Incomplete treatments for {group}')
        for arm, mode in ARMS.items():
            gate = new_gate(mode, heads)
            head = readout.ResidualMLP(heads[0][0], heads[1][0])
            gate.load_state_dict(saved['arms'][group][arm]['gate'])
            head.load_state_dict(saved['arms'][group][arm]['head'])
            require_old_head(head, heads)
            fitted[group][arm] = (gate.eval(), head.eval())
    return fitted, saved['train_means']


@torch.no_grad()
def report(directory, split, stage, heads, fitted, means):
    arrays = dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids, inverse=stage.inverse.numpy(),
                  targets=stage.targets.numpy(), reliable=stage.reliable.numpy())
    rows = {}

    def record(name, logits):
        arrays[f'{name}_logits'] = logits.numpy()
        arrays[f'{name}_image_bce'] = per_image_bce(stage, logits)
        rows[name] = factorial.score(stage, logits)

    archived = fuse_logits(*stage.branch_logits.unbind(dim=2), stage.reliable)
    record('archived_fixed', archived)
    fixed = new_gate('fixed', heads)
    _, shared_gate, shared_cls, logits = joint_eval.readout_input(stage, fixed)
    reference = anchored.native_reference(stage, heads)
    parity = anchored.require_anchor(stage, reference, logits)
    record('fixed_old', logits)
    patterns = anchored.face_patterns(stage)
    same_patterns = anchored.gate_groups(patterns)
    contrasts = {}

    for group, arms in fitted.items():
        for arm, (gate, head) in arms.items():
            key = f'{group}_{arm}'
            outputs = joint_eval.readout_input(stage, gate)
            prepared, weights, cls, _ = outputs
            joint_eval.label_invariance(stage, gate, head, outputs)
            if arm == 'fixed_new':
                torch.testing.assert_close(weights, shared_gate, rtol=0, atol=anchored.PARITY_ATOL)
                torch.testing.assert_close(cls, shared_cls, rtol=0, atol=anchored.PARITY_ATOL)
            record(key, head(cls))
            rows[key]['gate_stats'] = anchored.variation(anchored.checked_gates(weights, len(stage.image_ids)))
            if arm in DYNAMIC:
                arrays[f'{key}_base_weights'] = weights.numpy()
                mean, matches = anchored.pooled_train_gates(patterns, means[group][arm])
                mean_key = f'{key}_train_mean'
                record(mean_key, head(gate.fused_features(prepared, mean)))
                rows[mean_key]['fallback_images'] = matches
                rows[f'{key}_shuffled'] = factorial.shuffle_adapted(
                    stage, gate, prepared, weights, head, same_patterns)
        within = (('fixed_new', 'fixed_old'), ('full_new', 'fixed_new'), ('visible_new', 'fixed_new'),
                  ('visible_new', 'full_new'))
        contrasts[group] = {
            f'{a}_minus_{b}': score_delta(rows[f'{group}_{a}'], rows['fixed_old' if b == 'fixed_old' else f'{group}_{b}'])
            for a, b in within
        }
    contrasts['unseen_minus_seen'] = {
        arm: score_delta(rows[f'unseen_{arm}'], rows[f'seen_{arm}']) for arm in ARMS
    }
    contrasts['unseen_minus_seen_gate_effect'] = {
        arm: score_delta(contrasts['unseen'][f'{arm}_minus_fixed_new'], contrasts['seen'][f'{arm}_minus_fixed_new'])
        for arm in DYNAMIC
    }

    save_npz(directory / f'{split}_predictions.npz', **arrays)
    write_json(directory / f'{split}_metrics.json', dict(images=len(stage.image_ids), people=len(stage.sample_ids),
               roster_people=len(stage.cls), fixed_anchor_parity=parity, label_invariance=True,
               metrics=rows, contrasts=contrasts))
    return {key: row['mAP'] for key, row in rows.items() if 'mAP' in row}


def code_digests():
    modules = dict(eval=__file__, capture=capture.__file__, match=match.__file__, gate=gate_model.__file__,
                   readout=readout.__file__, anchored=anchored.__file__, joint_eval=joint_eval.__file__,
                   prior_eval=factorial.__file__)
    return {key: sha256_file(Path(path)) for key, path in modules.items()}


def verify_seal(directory):
    seal = read(directory / 'validation_seal.json')
    if seal['code_sha256'] != code_digests() or set(seal['files']) != set(SEALED_FILES):
        raise ValueError('Validation seal does not bind the exact matching, capture, model and scoring code')
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)


def run(split, smoke):
    directory = capture.OUT / ('smoke' if smoke else 'formal')
    lock = directory / 'validation_seal.json'
    if split == 'val':
        if lock.is_file():
            verify_seal(directory)
            print('Validation already sealed', flush=True)
            return
        training = capture.read_stage(directory, 'train', smoke)
        matched = matching(directory, training)
        heads = anchored.load_heads(training)
        fitted, means = fit_groups(directory, training, matched, heads, smoke)
        validation = capture.read_stage(directory, 'val', smoke)
        assert_same_source(training.identity, validation.identity)
        result = report(directory, split, validation, heads, fitted, means)
        write_json(lock, dict(code_sha256=code_digests(),
                              files={name: sha256_file(directory / name) for name in SEALED_FILES}))
    else:
        verify_seal(directory)
        fit = read(directory / 'fit.json')
        if fit['smoke'] != smoke:
            raise ValueError('Requested Test phase differs from the sealed fit')
        test = capture.read_stage(directory, 'test', smoke, seal_sha=sha256_file(lock))
        assert_same_source(fit['train_identity'], test.identity)
        heads = anchored.load_heads(test)
        fitted, means = load_groups(directory, heads)
        result = report(directory, split, test, heads, fitted, means)
        test_files = ('test.npz', 'test.json', 'test_metrics.json', 'test_predictions.npz')
        write_json(directory / 'test_manifest.json', dict(validation_seal_sha256=sha256_file(lock),
                   files={name: sha256_file(directory / name) for name in test_files}))
    print(split, result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split, args.smoke)
