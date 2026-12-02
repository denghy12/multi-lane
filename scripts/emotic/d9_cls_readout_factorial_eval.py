"""Hold the incumbent gate fixed while comparing two independently adapted readouts."""

import argparse
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_capture as prior_capture
from scripts.emotic import d9_cls_anchored_gate_eval as prior_eval
from scripts.emotic import d9_cls_anchored_gate_model as gate_model
from scripts.emotic import d9_cls_readout_factorial_model as head_model
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_box_attention_fit import assert_same_source
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_cls_linear_fit import score_delta
from scripts.emotic.d9_cls_linear_probe import SEED, metrics
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits


OUT = Path('output/d9_cls_readout_factorial/seed1')
PRIOR_ROOT = Path('../multi-lane-main-d9-cls-anchored-gate')
PRIOR_OUT = PRIOR_ROOT / 'output/d9_cls_anchored_gate/seed1'
GATES = ('fixed', 'learned')
SEALED_FILES = ('fit.pt', 'fit.json', 'val_metrics.json', 'val_predictions.npz')
PARITY_ATOL = 1e-12


def phase(smoke):
    return 'smoke' if smoke else 'formal'


def prior_provenance(directory):
    lock = directory / 'validation_seal.json'
    seal = read(lock)
    scripts = {key: PRIOR_ROOT / f'scripts/emotic/d9_cls_anchored_gate_{key}.py'
               for key in ('eval', 'capture', 'model')}
    if (set(seal['files']) != set(prior_eval.SEALED_FILES)
            or set(seal['code_sha256']) != set(scripts)):
        raise ValueError('The incumbent Validation lock has an unexpected file contract')
    for key, path in scripts.items():
        require_digest(path, seal['code_sha256'][key])
    require_digest(Path(prior_eval.__file__), seal['code_sha256']['eval'])
    require_digest(Path(prior_capture.__file__), seal['code_sha256']['capture'])
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)
    return dict(validation_seal_sha256=sha256_file(lock), code_sha256=seal['code_sha256'], files=seal['files'])


def gates_and_means(directory, heads):
    recorded = torch.load(directory / 'fit.pt', map_location='cpu', weights_only=True)
    fixed = gate_model.AnchorGate('fixed', *heads).eval().requires_grad_(False)
    learned = gate_model.AnchorGate('image_channel', *heads).eval()
    learned.load_state_dict(recorded['models']['image_channel'])
    learned.requires_grad_(False)
    for field in ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights', 'log_prior'):
        torch.testing.assert_close(getattr(fixed, field), getattr(learned, field), rtol=0, atol=PARITY_ATOL)
    return {'fixed': fixed, 'learned': learned}, recorded['train_mean_gates']['image_channel']


def original_logits(features, heads):
    return linear(features, heads[0][0].double(), heads[1][0].double())


@torch.no_grad()
def detached_features(stage, gates, heads):
    outputs = {}
    for name, gate_model in gates.items():
        prepared = gate_model.prepare(stage)
        old_logits, gate = gate_model.forward_prepared(prepared)
        features = gate_model.fused_features(prepared, gate).detach()
        old_full_logits = original_logits(features, heads)
        torch.testing.assert_close(old_full_logits, old_logits, rtol=0, atol=PARITY_ATOL)
        if features.requires_grad or features.is_inference():
            raise ValueError('Fused CLS must be detached and compatible with readout backpropagation')
        outputs[name] = (prepared, gate, features, old_full_logits)
    return outputs


def score(stage, logits):
    return metrics(stage, logits.numpy())


def verify_incumbent(directory, split, stage, archived, features):
    name = directory / f'{split}_predictions.npz'
    with np.load(name, allow_pickle=False) as file:
        fields = dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids, roster_ids=stage.roster_ids,
                      counts=stage.counts, roster_reliable=stage.roster_reliable.numpy(),
                      score_rows=stage.score_rows.numpy(), inverse=stage.inverse.numpy(),
                      targets=stage.targets.numpy(), reliable=stage.reliable.numpy())
        for field, value in fields.items():
            if not np.array_equal(file[field], value):
                raise ValueError(f'Incumbent score axis changed for {split}/{field}')
        reference = {'archived_fixed': archived,
                     'fixed_anchor': features['fixed'][3], 'image_channel': features['learned'][3]}
        old_metrics = read(directory / f'{split}_metrics.json')['metrics']
        for arm, value in reference.items():
            np.testing.assert_allclose(value.numpy(), file[f'{arm}_logits'], rtol=0, atol=PARITY_ATOL)
            row = score(stage, value)
            difference = score_delta(row, old_metrics[arm])
            np.testing.assert_allclose(
                [difference['mAP'], difference['image_bce'], *difference['class_AP'].values()],
                0., rtol=0, atol=PARITY_ATOL)
        for arm, prior_name in (('fixed', 'fixed_anchor'), ('learned', 'image_channel')):
            np.testing.assert_allclose(features[arm][1].numpy(), file[f'{prior_name}_base_weights'],
                                       rtol=0, atol=PARITY_ATOL)
    return dict(predictions_sha256=sha256_file(name),
                metrics_sha256=sha256_file(directory / f'{split}_metrics.json'))


@torch.no_grad()
def shuffle_adapted(stage, learned, prepared, base, head, groups):
    generator = np.random.default_rng(SEED)
    borrowed = base.clone()
    rows = []
    for _ in range(prior_eval.SHUFFLES):
        for group in groups:
            receiver = generator.permutation(group)
            borrowed[receiver] = base[np.roll(receiver, 1)]
        logits = head(learned.fused_features(prepared, borrowed))
        rows.append(score(stage, logits))
    return dict(repeats=len(rows), movable_images=sum(len(group) for group in groups),
                mean={name: float(np.mean([row[name] for row in rows])) for name in ('mAP', 'image_bce')},
                rows=rows)


def contrasts(rows):
    gate_with_frozen = score_delta(rows['learned_frozen'], rows['fixed_frozen'])
    gate_with_adapted = score_delta(rows['learned_adapted'], rows['fixed_adapted'])
    return dict(gate_with_frozen_head=gate_with_frozen, gate_with_adapted_head=gate_with_adapted,
                head_with_fixed_gate=score_delta(rows['fixed_adapted'], rows['fixed_frozen']),
                head_with_learned_gate=score_delta(rows['learned_adapted'], rows['learned_frozen']),
                gate_head_interaction=score_delta(gate_with_adapted, gate_with_frozen))


@torch.no_grad()
def report(directory, prior, split, stage, original_heads, gates, mean, tuned):
    features = detached_features(stage, gates, original_heads)
    archived = fuse_logits(*stage.branch_logits.unbind(dim=2), stage.reliable)
    incumbent = verify_incumbent(prior, split, stage, archived, features)
    # No labels or scores enter either frozen gate or a fitted readout at inference.
    changed = detached_features(replace(stage, targets=1 - stage.targets), gates, original_heads)
    for arm, (_, gate, cls, logits) in features.items():
        for values, alternate in zip((gate, cls, logits), changed[arm][1:]):
            torch.testing.assert_close(values, alternate, rtol=0, atol=0)

    arrays = dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids, inverse=stage.inverse.numpy(),
                  targets=stage.targets.numpy(), reliable=stage.reliable.numpy())
    rows = {}

    def record(name, logits):
        arrays[f'{name}_logits'] = logits.numpy()
        arrays[f'{name}_image_bce'] = per_image_bce(stage, logits)
        rows[name] = score(stage, logits)

    record('archived_fixed', archived)
    for arm in GATES:
        _, gate, cls, logits = features[arm]
        record(f'{arm}_frozen', logits)
        record(f'{arm}_adapted', tuned[arm](cls))
        torch.testing.assert_close(tuned[arm](cls), tuned[arm](changed[arm][2]), rtol=0, atol=0)

    patterns = prior_eval.face_patterns(stage)
    prepared, base, _, _ = features['learned']
    mean_weights, fallback = prior_eval.pooled_train_gates(patterns, mean)
    mean_cls = gates['learned'].fused_features(prepared, mean_weights)
    record('learned_adapted_train_mean', tuned['learned'](mean_cls))
    rows['learned_adapted_train_mean']['fallback_images'] = fallback
    rows['learned_adapted_shuffled'] = shuffle_adapted(
        stage, gates['learned'], prepared, base, tuned['learned'], prior_eval.gate_groups(patterns))

    summary = contrasts(rows)
    save_npz(directory / f'{split}_predictions.npz', **arrays)
    write_json(directory / f'{split}_metrics.json', dict(images=len(stage.image_ids), people=len(stage.sample_ids),
               roster_people=len(stage.cls), prior_frozen_parity=incumbent, label_invariance=True,
               metrics=rows, contrasts=summary))
    return {key: value['mAP'] for key, value in summary.items()}


def fit_readouts(directory, stage, heads, gates, smoke):
    features = detached_features(stage, gates, heads)
    tuned, histories = {}, {}
    full_kernel, full_bias = heads[0][0], heads[1][0]
    for arm, (_, _, cls, original) in features.items():
        with torch.no_grad():
            zero = head_model.ResidualHead(full_kernel, full_bias).eval()
            torch.testing.assert_close(zero(cls), original, rtol=0, atol=PARITY_ATOL)
        tuned[arm], histories[arm] = head_model.fit_head(cls, stage, full_kernel, full_bias, smoke=smoke)
        with torch.no_grad():
            histories[arm]['original_training_metrics'] = score(stage, original)
            histories[arm]['adapted_training_metrics'] = score(stage, tuned[arm](cls))

    path = directory / 'fit.pt'
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save({key: fitted.state_dict() for key, fitted in tuned.items()}, temporary)
    temporary.replace(path)
    write_json(directory / 'fit.json', dict(task=0, smoke=smoke, train_identity=stage.identity,
               images=len(stage.image_ids), people=len(stage.sample_ids), histories=histories))
    return tuned


def code_digests():
    paths = dict(eval=__file__, head=head_model.__file__, feature_gate=gate_model.__file__,
                 prior_eval=prior_eval.__file__, prior_capture=prior_capture.__file__)
    return {key: sha256_file(Path(name)) for key, name in paths.items()}


def verify_seal(directory, prior):
    seal = read(directory / 'validation_seal.json')
    if seal['code_sha256'] != code_digests() or set(seal['files']) != set(SEALED_FILES):
        raise ValueError('Validation seal does not bind this exact readout fitting and scoring code')
    if seal['prior_provenance'] != prior_provenance(prior):
        raise ValueError('The incumbent gate, cached TRAIN or Validation changed')
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)
    return seal


def run(split, smoke):
    directory, prior = OUT / phase(smoke), PRIOR_OUT / phase(smoke)
    lock = directory / 'validation_seal.json'
    if split == 'val':
        if lock.is_file():
            verify_seal(directory, prior)
            print('Validation already sealed', flush=True)
            return
        provenance = prior_provenance(prior)
        directory.mkdir(parents=True, exist_ok=True)
        train, validation = (prior_eval.read_stage(prior, name, smoke) for name in ('train', 'val'))
        assert_same_source(train.identity, validation.identity)
        heads = prior_eval.load_heads(train)
        gates, mean = gates_and_means(prior, heads)
        tuned = fit_readouts(directory, train, heads, gates, smoke)
        summary = report(directory, prior, split, validation, heads, gates, mean, tuned)
        write_json(lock, dict(code_sha256=code_digests(), prior_provenance=provenance,
                              files={name: sha256_file(directory / name) for name in SEALED_FILES}))
    else:
        seal = verify_seal(directory, prior)
        fit = read(directory / 'fit.json')
        if fit['smoke'] != smoke:
            raise ValueError('Requested Test phase differs from the sealed Validation fit')
        test = prior_eval.read_stage(prior, 'test', smoke, seal['prior_provenance']['validation_seal_sha256'])
        assert_same_source(fit['train_identity'], test.identity)
        heads = prior_eval.load_heads(test)
        gates, mean = gates_and_means(prior, heads)
        states = torch.load(directory / 'fit.pt', map_location='cpu', weights_only=True)
        if set(states) != set(GATES):
            raise ValueError('Incomplete adapted-head checkpoint')
        tuned = {}
        for name, parameters in states.items():
            trained = head_model.ResidualHead(heads[0][0], heads[1][0])
            trained.load_state_dict(parameters)
            tuned[name] = trained.eval()
        summary = report(directory, prior, split, test, heads, gates, mean, tuned)
    print(split, {'contrasts_mAP': summary}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split, args.smoke)
