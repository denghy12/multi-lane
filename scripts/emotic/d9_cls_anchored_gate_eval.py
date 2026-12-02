"""Fit and seal grouped predictions for the frozen Task 0 anchored channel gate."""

import argparse
from dataclasses import dataclass, replace
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, task_indices
from scripts.emotic import d9_cls_anchored_gate_capture as capture
from scripts.emotic import d9_cls_anchored_gate_model as model
from scripts.emotic import d9_cls_linear_probe as probe
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_box_attention_fit import assert_same_source
from scripts.emotic.d9_cls_anchor_eval import per_image_bce, score_native_cls
from scripts.emotic.d9_cls_linear_fit import score_delta
from scripts.emotic.d9_fill_image_source import assert_train_roles
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits
from scripts.emotic.run_d9_relation_training import read_state


DYNAMIC = ('image_scalar', 'image_channel')
TASK = 0
SHUFFLES = 20
PARITY_ATOL = 1e-9
SEALED_FILES = ('train.npz', 'train.json', 'val.npz', 'val.json', 'fit.pt', 'fit.json',
                'train_oof.npz', 'val_metrics.json', 'val_predictions.npz')
FORMAL_COUNTS = {'train': (4817, 5353), 'val': (1642, 2285), 'test': (2446, 3142)}


@dataclass
class Stage:
    cls: torch.Tensor
    roster_reliable: torch.Tensor
    roster_inverse: torch.Tensor
    score_rows: torch.Tensor
    targets: torch.Tensor
    reliable: torch.Tensor
    inverse: torch.Tensor
    branch_logits: torch.Tensor
    image_ids: np.ndarray
    sample_ids: np.ndarray
    roster_ids: np.ndarray
    counts: np.ndarray
    identity: dict


def read_stage(directory, split, smoke, seal_sha=None):
    path = directory / f'{split}.npz'
    meta = read(path.with_suffix('.json'))
    identity = meta['identity']
    expected = dict(source='full', split=split, task=TASK, smoke=smoke,
                    probe=capture.PROBE, batch=capture.BATCH, code_sha256=sha256_file(Path(capture.__file__)))
    if split == 'test':
        expected['validation_seal_sha256'] = seal_sha
    if (any(identity.get(key) != value for key, value in expected.items())
            or meta['view_order'] != list(VIEWS) or meta['cls_width'] != 512):
        raise ValueError(f'Unexpected frozen capture identity or class features: {path}')
    require_digest(path, meta['sha256'])
    source = capture.source_path(capture.SOURCE)
    if Path(identity['source_path']) != source:
        raise ValueError(f'Unexpected full-TRAIN checkpoint root: {path}')
    native, native_identity = capture.read_native(capture.SOURCE, split)
    if any(identity[field] != native_identity[field]
           for field in ('native_sha256', 'checkpoint_sha256', 'config_sha256')):
        raise ValueError(f'Frozen score or checkpoint identity changed: {path}')
    require_digest(source / 'train_image_roles.json', identity['roles_sha256'])
    with np.load(path, allow_pickle=False) as block:
        image_ids, counts, roster_ids, roster_face, cls, sample_ids, labels, reliable, scores = (
            block[key] for key in ('image_ids', 'counts', 'roster_ids', 'roster_reliable', 'cls',
                                   'sample_ids', 'targets', 'reliable', 'branch_logits')
        )
    images, people, scored = len(image_ids), len(roster_ids), len(sample_ids)
    if (not images or not scored or image_ids.shape != (images,)
            or image_ids.tolist() != sorted(set(image_ids.tolist()))
            or counts.shape != (images,) or counts.dtype.kind not in 'iu' or np.any(counts < 1)
            or people != counts.sum() or roster_ids.shape != (people,) or len(set(roster_ids.tolist())) != people
            or sample_ids.shape != (scored,) or len(set(sample_ids.tolist())) != scored
            or roster_face.shape != (people,) or roster_face.dtype != np.bool_
            or reliable.shape != (scored,) or reliable.dtype != np.bool_
            or cls.shape != (people, 3, 512) or cls.dtype != np.float32 or not np.isfinite(cls).all()
            or labels.shape != (scored, 5) or not np.isin(labels, (0, 1)).all()
            or scores.shape != (scored, 5, 3) or scores.dtype != np.float32 or not np.isfinite(scores).all()
            or (meta['images'], meta['roster_people'], meta['scored_people']) != (images, people, scored)):
        raise ValueError(f'Invalid complete and scored Task 0 rosters: {path}')
    if not smoke and (images, scored) != FORMAL_COUNTS[split]:
        raise ValueError(f'The official Task 0 cohort changed: {path}')
    np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1, rtol=0, atol=1e-5)
    if split == 'train':
        assert_train_roles(source, image_ids)
    selection = np.isin(native['sample_ids'], sample_ids)
    for field, selected in (('sample_ids', sample_ids), ('targets', labels),
                            ('reliable', reliable), ('branch_logits', scores)):
        if not np.array_equal(native[field][selection], selected):
            raise ValueError(f'Frozen {split} {field} differ from the native score rows')
    roster_inverse = np.repeat(np.arange(images), counts)
    if [group_key(person, split) for person in roster_ids] != image_ids[roster_inverse].tolist():
        raise ValueError('Complete roster order no longer follows the original images')
    positions = {person: row for row, person in enumerate(roster_ids)}
    if not all(person in positions for person in sample_ids):
        raise ValueError('Scored person is missing from the complete roster')
    score_rows = np.asarray([positions[person] for person in sample_ids], dtype=np.int64)
    inverse = roster_inverse[score_rows]
    if len(np.unique(inverse)) != images or not np.array_equal(roster_face[score_rows], reliable):
        raise ValueError('The scoring rows or Face reliability do not align with the complete roster')
    return Stage(torch.from_numpy(cls), torch.from_numpy(roster_face), torch.from_numpy(roster_inverse),
                 torch.from_numpy(score_rows), torch.from_numpy(labels.astype(np.float32, copy=False)),
                 torch.from_numpy(reliable), torch.from_numpy(inverse), torch.from_numpy(scores),
                 image_ids, sample_ids, roster_ids, counts, identity)


def load_heads(stage):
    identity = stage.identity
    source = Path(identity['source_path'])
    checkpoint = source / 'compact_checkpoints/task0.pth'
    config = source / 'config.json'
    require_digest(checkpoint, identity['checkpoint_sha256'])
    require_digest(config, identity['config_sha256'])
    state = read_state(checkpoint, read(config), TASK)
    rows = list(task_indices(TASK))
    kernels, biases = [], []
    for view in VIEWS:
        weights = state['branches'][view]
        kernel, bias = weights['head.weight'], weights['head.bias']
        if kernel.shape == (len(CLASS_ORDER), 512) and bias.shape == (len(CLASS_ORDER),):
            kernel, bias = kernel[rows], bias[rows]
        if kernel.shape != (len(rows), 512) or bias.shape != (len(rows),):
            raise ValueError(f'Invalid Task 0 native head dimensions for {view}')
        kernels.append(kernel)
        biases.append(bias)
    return torch.stack(kernels), torch.stack(biases)


def native_reference(stage, heads):
    scored = SimpleNamespace(cls=stage.cls[stage.score_rows], roster_reliable=stage.reliable)
    return score_native_cls(scored, heads)[0]


def score(stage, logits):
    return probe.metrics(stage, logits.numpy())


def require_anchor(stage, reference, observed):
    torch.testing.assert_close(reference, observed, rtol=0, atol=PARITY_ATOL)
    expected, actual = score(stage, reference), score(stage, observed)
    difference = score_delta(actual, expected)
    np.testing.assert_allclose([difference['mAP'], difference['image_bce'], *difference['class_AP'].values()],
                               0, rtol=0, atol=PARITY_ATOL)
    return dict(max_abs_logit_difference=float((reference - observed).abs().max()), metrics=actual)


def face_patterns(stage):
    starts = np.r_[0, stage.counts.cumsum()]
    reliable = stage.roster_reliable.tolist()
    return [tuple(reliable[begin:end]) for begin, end in zip(starts[:-1], starts[1:])]


def pattern_keys(pattern):
    available = sum(pattern)
    if not available:
        status = 'none'
    elif available == len(pattern):
        status = 'all'
    else:
        status = 'partial'
    return ('pattern:' + ''.join('1' if face else '0' for face in pattern),
            f'count:{len(pattern)}:{available}', f'available:{status}', 'all_train')


def training_mean_gates(patterns, gates):
    groups = {}
    for index, pattern in enumerate(patterns):
        for key in pattern_keys(pattern):
            groups.setdefault(key, []).append(index)
    return {key: gates[rows].mean(dim=0) for key, rows in groups.items()
            if len(rows) >= 2 or key == 'all_train'}


def pooled_train_gates(patterns, means):
    weights, usage = [], {}
    for pattern in patterns:
        key = next(key for key in pattern_keys(pattern) if key in means)
        weights.append(means[key])
        level = key.split(':', 1)[0]
        usage[level] = usage.get(level, 0) + 1
    return torch.stack(weights), usage


def gate_groups(patterns):
    groups = {}
    for index, pattern in enumerate(patterns):
        groups.setdefault(pattern, []).append(index)
    return [np.asarray(group) for group in groups.values() if len(group) >= 2]


def checked_gates(gates, images):
    if (gates.shape != (images, 3, 512) or not torch.isfinite(gates).all()
            or (gates < 0).any() or (gates > 1).any()):
        raise ValueError('Expected normalized pre-mask gates for all original images and channels')
    torch.testing.assert_close(gates.sum(dim=1), torch.ones_like(gates[:, 0]), rtol=0, atol=PARITY_ATOL)
    return gates


def variation(gates):
    picture_mean = gates.mean(dim=2)
    base_odds = gates.new_tensor([.16 / .64, .20 / .64]).log().view(1, 2, 1)
    offsets = (gates[:, 1:] / gates[:, :1]).log() - base_odds
    return dict(base_mean=picture_mean.mean(dim=0).tolist(),
                base_min=gates.amin(dim=(0, 2)).tolist(), base_max=gates.amax(dim=(0, 2)).tolist(),
                between_image_view_mean_std=picture_mean.std(dim=0, unbiased=False).tolist(),
                between_image_std_mean_over_channels=gates.std(dim=0, unbiased=False).mean(dim=1).tolist(),
                within_image_channel_std_mean_over_images=gates.std(dim=2, unbiased=False).mean(dim=0).tolist(),
                maximum_abs_auxiliary_offset=offsets.abs().amax(dim=(0, 2)).tolist(),
                auxiliary_offset_fraction_within_five_percent_of_cap=(
                    offsets.abs() >= .95 * model.OFFSET_CAP).double().mean(dim=(0, 2)).tolist())


def shuffle_scores(stage, fitted, prepared, gates, groups):
    rng = np.random.default_rng(probe.SEED)
    borrowed = gates.clone()
    rows = []
    for _ in range(SHUFFLES):
        for group in groups:
            receiver = rng.permutation(group)
            borrowed[receiver] = gates[np.roll(receiver, 1)]
        logits, _ = fitted.forward_prepared(prepared, gate_override=borrowed)
        rows.append(score(stage, logits))
    means = {key: float(np.mean([row[key] for row in rows])) for key in ('mAP', 'image_bce')}
    return dict(repeats=SHUFFLES, movable_images=sum(len(group) for group in groups), mean=means, rows=rows)


@torch.inference_mode()
def label_invariance(fitted, stage, expected_logits, expected_gates):
    scrambled = replace(stage, targets=1 - stage.targets)
    observed, gates = fitted(scrambled)
    torch.testing.assert_close(observed, expected_logits, rtol=0, atol=0)
    torch.testing.assert_close(gates, expected_gates, rtol=0, atol=0)


@torch.inference_mode()
def report(directory, split, stage, heads, models, train_means):
    arrays = dict(image_ids=stage.image_ids, roster_ids=stage.roster_ids, sample_ids=stage.sample_ids,
                  counts=stage.counts, roster_reliable=stage.roster_reliable.numpy(),
                  score_rows=stage.score_rows.numpy(), inverse=stage.inverse.numpy(),
                  targets=stage.targets.numpy(), reliable=stage.reliable.numpy())
    rows = {}

    def record(name, logits):
        arrays[f'{name}_logits'] = logits.numpy()
        arrays[f'{name}_image_bce'] = per_image_bce(stage, logits)
        rows[name] = score(stage, logits)

    archived = fuse_logits(*stage.branch_logits.unbind(dim=2), stage.reliable)
    fixed_model = model.AnchorGate('fixed', *heads).eval()
    fixed, fixed_gate = fixed_model(stage)
    reference = native_reference(stage, heads)
    parity = require_anchor(stage, reference, fixed)
    record('archived_fixed', archived)
    record('native_on_cached_cls', reference)
    record('fixed_anchor', fixed)
    arrays['fixed_anchor_base_weights'] = fixed_gate.numpy()

    patterns = face_patterns(stage)
    groups = gate_groups(patterns)
    for name, fitted in models.items():
        prepared = fitted.prepare(stage)
        logits, gates = fitted.forward_prepared(prepared)
        label_invariance(fitted, stage, logits, gates)
        record(name, logits)
        checked_gates(gates, len(stage.image_ids))
        rows[name]['base_weight_stats'] = variation(gates)
        rows[name]['delta_vs_fixed_anchor'] = score_delta(rows[name], rows['fixed_anchor'])
        arrays[f'{name}_base_weights'] = gates.numpy()
        if name in DYNAMIC:
            mean, usage = pooled_train_gates(patterns, train_means[name])
            mean_scores, _ = fitted.forward_prepared(prepared, gate_override=mean)
            record(f'{name}_train_mean', mean_scores)
            rows[f'{name}_train_mean']['fallback_images'] = usage
            rows[f'{name}_shuffled'] = shuffle_scores(stage, fitted, prepared, gates, groups)
    save_npz(directory / f'{split}_predictions.npz', **arrays)
    write_json(directory / f'{split}_metrics.json', dict(images=len(stage.image_ids), people=len(stage.sample_ids),
               roster_people=len(stage.cls), fixed_anchor_parity=parity, label_invariance=True, metrics=rows))
    return {key: row.get('mAP', row.get('mean')) for key, row in rows.items()}


def fit_models(directory, stage, heads, smoke):
    folds = probe.make_folds(stage, smoke=smoke)
    models, histories, means = {}, {}, {}
    patterns = face_patterns(stage)
    oof = dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids, inverse=stage.inverse.numpy(), folds=folds)
    reference = native_reference(stage, heads)
    for name in model.MODES:
        with torch.inference_mode():
            startup = model.AnchorGate(name, *heads).eval()
            initial, raw = startup(stage)
            parity = require_anchor(stage, reference, initial)
            prior = raw.new_tensor([.64, .16, .20]).view(1, 3, 1).expand_as(raw)
            torch.testing.assert_close(raw, prior, rtol=0, atol=PARITY_ATOL)
        fitted, history, oof[name] = model.fit(name, stage, *heads, smoke=smoke, folds=folds)
        models[name] = fitted
        histories[name] = dict(startup=parity, **history)
        with torch.inference_mode():
            logits, gates = fitted(stage)
            histories[name]['train_base_weight_stats'] = variation(checked_gates(gates, len(stage.image_ids)))
            if name in DYNAMIC:
                means[name] = training_mean_gates(patterns, gates)
    save_npz(directory / 'train_oof.npz', **oof)
    state = {'models': {key: fitted.state_dict() for key, fitted in models.items()}, 'train_mean_gates': means}
    path = directory / 'fit.pt'
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(state, temporary)
    temporary.replace(path)
    write_json(directory / 'fit.json', dict(task=TASK, smoke=smoke, seed=probe.SEED,
               train_identity=stage.identity, original_images=len(stage.image_ids), scored_people=len(stage.sample_ids),
               roster_people=len(stage.cls), histories=histories))
    return models, means


def code_digests():
    sources = dict(eval=__file__, capture=capture.__file__, model=model.__file__)
    return {key: sha256_file(Path(path)) for key, path in sources.items()}


def verify_seal(directory):
    seal = read(directory / 'validation_seal.json')
    if seal['code_sha256'] != code_digests() or set(seal['files']) != set(SEALED_FILES):
        raise ValueError('The Validation seal does not match capture, model, and evaluation code')
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)


def run(split, smoke):
    directory = capture.OUT / ('smoke' if smoke else 'formal')
    seal = directory / 'validation_seal.json'
    if split == 'val':
        if seal.exists():
            verify_seal(directory)
            print('Validation already sealed', flush=True)
            return
        train, validation = (read_stage(directory, name, smoke) for name in ('train', 'val'))
        assert_same_source(train.identity, validation.identity)
        heads = load_heads(train)
        models, means = fit_models(directory, train, heads, smoke)
        summary = report(directory, split, validation, heads, models, means)
        write_json(seal, dict(code_sha256=code_digests(), files={name: sha256_file(directory / name)
                                                               for name in SEALED_FILES}))
    else:
        verify_seal(directory)
        fit = read(directory / 'fit.json')
        if fit['smoke'] != smoke:
            raise ValueError('Requested Test mode differs from the sealed fit mode')
        test = read_stage(directory, 'test', smoke, sha256_file(seal))
        assert_same_source(fit['train_identity'], test.identity)
        heads = load_heads(test)
        state = torch.load(directory / 'fit.pt', map_location='cpu', weights_only=True)
        if set(state['models']) != set(model.MODES) or set(state['train_mean_gates']) != set(DYNAMIC):
            raise ValueError('Incomplete trained gate or mean gate state')
        models = {}
        for name, weights in state['models'].items():
            fitted = model.AnchorGate(name, *heads)
            fitted.load_state_dict(weights)
            models[name] = fitted.eval()
        summary = report(directory, split, test, heads, models, state['train_mean_gates'])
    print(split, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split, args.smoke)
