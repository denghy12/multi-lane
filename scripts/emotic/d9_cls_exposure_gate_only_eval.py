"""Train per-original per-channel gates on the sealed matched cohorts with fixed native heads."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as anchored
from scripts.emotic import d9_cls_anchored_gate_model as model
from scripts.emotic import d9_cls_exposure_eval as previous
from scripts.emotic import d9_cls_exposure_capture as capture
from scripts.emotic import d9_cls_exposure_match as matching
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_box_attention_fit import assert_same_source
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_cls_exposure_gate import make_gate
from scripts.emotic.d9_cls_joint_readout_eval import check_gate_update
from scripts.emotic.d9_cls_joint_readout_model import STEPS, SMOKE_STEPS
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


PRIOR = Path('../multi-lane-main-d9-cls-exposure') / capture.OUT
OUT = Path('output/d9_cls_exposure_gate_only/seed1')
ROLES = ('seen', 'unseen')
SEALED_FILES = ('fit.pt', 'fit.json', 'val_metrics.json', 'val_predictions.npz')


def matched_stages(prior_dir, training):
    exposure = previous.read_exposure(prior_dir, training)
    groups, report = matching.match_roles(training, exposure)
    if read(prior_dir / 'match.json') != report:
        raise ValueError('Current TRAIN matched pairs differ from the sealed original-image assignment')
    with np.load(prior_dir / 'match.npz', allow_pickle=False) as original:
        for role in ROLES:
            for field in ('image_ids', 'sample_ids'):
                np.testing.assert_array_equal(getattr(groups[role], field), original[f'{role}_{field}'])
    return groups


def fit_one(stage, heads, steps):
    startup = make_gate('full', heads, stage)
    fixed = make_gate('fixed', heads)
    data = startup.prepare(stage)
    with torch.no_grad():
        baseline, fixed_gate = fixed.forward_prepared(data)
        start, start_gate = startup.forward_prepared(data)
        torch.testing.assert_close(start_gate, fixed_gate, atol=0, rtol=0)
        torch.testing.assert_close(start, baseline, atol=0, rtol=0)
        torch.testing.assert_close(baseline, data.reference, atol=anchored.PARITY_ATOL, rtol=0)
    trained, history, _ = model._fit_path('image_channel', *heads, data, stage.targets.double(), (steps,))
    changes = check_gate_update(startup, trained, joint=True)
    with torch.no_grad():
        scores, weights = trained.forward_prepared(data)
        means = anchored.training_mean_gates(anchored.face_patterns(stage), weights)
        summary = dict(original_images=len(stage.image_ids), scored_people=len(stage.targets),
                       startup=anchored.score(stage, baseline), startup_max_abs_logit_difference=float(
                           (baseline - data.reference).abs().max()),
                       training_metrics=anchored.score(stage, scores), train_bce=history,
                       trainable_gate_parameters=sum(parameter.numel() for parameter in trained.parameters()),
                       max_abs_gate_parameter_delta=changes,
                       gate_stats=anchored.variation(anchored.checked_gates(weights, len(stage.image_ids))))
    return trained, summary, means


def fit(directory, training, groups, heads, smoke):
    models, histories, means = {}, {}, {}
    steps = SMOKE_STEPS if smoke else STEPS
    for role in ROLES:
        models[role], histories[role], means[role] = fit_one(groups[role], heads, steps)
    path = directory / 'fit.pt'
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(models={name: gate.state_dict() for name, gate in models.items()}, train_means=means), temp)
    temp.replace(path)
    write_json(directory / 'fit.json', dict(smoke=smoke, task=0, seed=model.SEED, steps=steps,
               learning_rate=model.LEARNING_RATE, weight_decay=model.WEIGHT_DECAY, offset_cap=model.OFFSET_CAP,
               gate_penalty=model.PENALTY, train_identity=training.identity, treatments=histories))
    return models, means


def shuffle_orders(patterns, repeats=anchored.SHUFFLES):
    groups = anchored.gate_groups(patterns)
    rng = np.random.default_rng(model.SEED)
    donors = np.tile(np.arange(len(patterns)), (repeats, 1))
    for order in donors:
        for group in groups:
            recipients = rng.permutation(group)
            order[recipients] = np.roll(recipients, 1)
    return donors


@torch.no_grad()
def report(directory, prior_dir, split, stage, heads, models, means):
    arrays = dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids,
                  inverse=stage.inverse.numpy(), reliable=stage.reliable.numpy(), targets=stage.targets.numpy())
    fixed_logits, _ = make_gate('fixed', heads)(stage)
    with np.load(prior_dir / f'{split}_predictions.npz', allow_pickle=False) as saved:
        for key, value in arrays.items():
            np.testing.assert_array_equal(saved[key], value)
        np.testing.assert_array_equal(saved['fixed_old_logits'], fixed_logits.numpy())
    rows = {}

    def record(name, logits):
        arrays[f'{name}_logits'] = logits.numpy()
        arrays[f'{name}_image_bce'] = per_image_bce(stage, logits)
        rows[name] = anchored.score(stage, logits)

    record('fixed_old', fixed_logits)
    patterns = anchored.face_patterns(stage)
    donors = shuffle_orders(patterns)
    arrays['shuffle_donors'] = donors
    for name in ROLES:
        gate = models[name]
        data = gate.prepare(stage)
        scores, weights = gate.forward_prepared(data)
        anchored.label_invariance(gate, stage, scores, weights)
        record(name, scores)
        rows[name]['gate_stats'] = anchored.variation(anchored.checked_gates(weights, len(stage.image_ids)))
        arrays[f'{name}_base_weights'] = weights.numpy()
        average, usage = anchored.pooled_train_gates(patterns, means[name])
        mean_logits, _ = gate.forward_prepared(data, gate_override=average)
        record(f'{name}_mean', mean_logits)
        rows[f'{name}_mean']['pattern_usage'] = usage
        shuffle_scores, shuffle_metrics = [], []
        for order in donors:
            borrowed_scores, _ = gate.forward_prepared(data, gate_override=weights[order])
            shuffle_scores.append(borrowed_scores.numpy())
            shuffle_metrics.append(anchored.score(stage, borrowed_scores))
        arrays[f'{name}_shuffle_logits'] = np.stack(shuffle_scores)
        rows[f'{name}_shuffle'] = dict(
            mean={key: float(np.mean([s[key] for s in shuffle_metrics])) for key in ('mAP', 'image_bce')},
            repeats=len(donors), movable_images=int(np.count_nonzero(donors[0] != np.arange(len(patterns)))),
            rows=shuffle_metrics)
    save_npz(directory / f'{split}_predictions.npz', **arrays)
    write_json(directory / f'{split}_metrics.json', dict(images=len(stage.image_ids), people=len(stage.sample_ids),
               roster_people=len(stage.cls), exact_prior_fixed_replay=True, label_invariance=True, metrics=rows))
    return {name: data.get('mAP', data.get('mean')) for name, data in rows.items()}


def code_digests():
    return {key: sha256_file(Path(path)) for key, path in
            dict(driver=__file__, gate_model=model.__file__, capture=capture.__file__,
                 matching=matching.__file__, scoring=anchored.__file__, previous=previous.__file__).items()}


def verify_seal(directory, parent_sha):
    seal = read(directory / 'validation_seal.json')
    if (seal['previous_validation_sha256'] != parent_sha or seal['code_sha256'] != code_digests()
            or set(seal['files']) != set(SEALED_FILES)):
        raise ValueError('Gate-only Validation seal disagrees with prior inputs, driver or expected files')
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)


def run(split, smoke):
    phase = 'smoke' if smoke else 'formal'
    directory, prior_dir = OUT / phase, PRIOR / phase
    directory.mkdir(parents=True, exist_ok=True)
    previous.verify_seal(prior_dir)
    prior_sha = sha256_file(prior_dir / 'validation_seal.json')
    lock = directory / 'validation_seal.json'
    if split == 'val':
        if lock.exists():
            verify_seal(directory, prior_sha)
            print('Validation previously sealed', flush=True)
            return
        train = capture.read_stage(prior_dir, 'train', smoke)
        groups = matched_stages(prior_dir, train)
        validation = capture.read_stage(prior_dir, 'val', smoke)
        assert_same_source(train.identity, validation.identity)
        heads = anchored.load_heads(train)
        models, means = fit(directory, train, groups, heads, smoke)
        summary = report(directory, prior_dir, split, validation, heads, models, means)
        write_json(lock, dict(previous_validation_sha256=prior_sha, code_sha256=code_digests(),
                              files={name: sha256_file(directory / name) for name in SEALED_FILES}))
    else:
        verify_seal(directory, prior_sha)
        manifest_path = prior_dir / 'test_manifest.json'
        prior_test = read(manifest_path)
        if (prior_test['validation_seal_sha256'] != prior_sha or
                set(prior_test['files']) != {'test.npz', 'test.json', 'test_predictions.npz', 'test_metrics.json'}):
            raise ValueError('Prior Test is not bound to the same matched original-image study')
        for name, digest in prior_test['files'].items():
            require_digest(prior_dir / name, digest)
        test = capture.read_stage(prior_dir, split, smoke, seal_sha=prior_sha)
        assert_same_source(read(directory / 'fit.json')['train_identity'], test.identity)
        heads = anchored.load_heads(test)
        state = torch.load(directory / 'fit.pt', map_location='cpu', weights_only=True)
        if set(state['models']) != set(ROLES) or set(state['train_means']) != set(ROLES):
            raise ValueError('Missing matched-cohort gate state')
        models = {}
        for role in ROLES:
            gate = make_gate('full', heads)
            for key in ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights', 'log_prior'):
                torch.testing.assert_close(state['models'][role][key], gate.state_dict()[key], atol=0, rtol=0)
            gate.load_state_dict(state['models'][role])
            models[role] = gate.eval()
        summary = report(directory, prior_dir, split, test, heads, models, state['train_means'])
        write_json(directory / 'test_manifest.json', dict(validation_seal_sha256=sha256_file(lock),
                   previous_test_manifest_sha256=sha256_file(manifest_path),
                   files={name: sha256_file(directory / name) for name in ('test_metrics.json', 'test_predictions.npz')}))
    print(split, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split, args.smoke)
