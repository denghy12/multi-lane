"""Fit and seal Task 0 feature fusion before evaluating held-out Test images."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_channel_capture as capture
from scripts.emotic import d9_cls_channel_model as model
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_box_attention_fit import assert_same_source, image_mean
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_fill_image_source import assert_train_roles, native_scores
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_signed_flip_fit import compatible_images
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits


SHUFFLES = 20
DYNAMIC_MODES = ('image_scalar', 'image_channel')
SEALED_FILES = ('train.npz', 'train.json', 'val.npz', 'val.json', 'fit.json', 'fit.pt',
                'val_metrics.json', 'val_predictions.npz')
FIXED_REFERENCE = {'val': (61.843418631644816, 0.23911150414095697),
                   'test': (54.14580626989535, 0.2659839673569807)}


@dataclass
class Stage:
    cls: torch.Tensor
    roster_reliable: torch.Tensor
    roster_inverse: torch.Tensor
    targets: torch.Tensor
    inverse: torch.Tensor
    score_rows: torch.Tensor
    image_ids: np.ndarray
    counts: np.ndarray
    sample_ids: np.ndarray
    reliable: torch.Tensor
    branch_logits: torch.Tensor
    identity: dict


def read_stage(directory, split, smoke, seal_sha=None):
    path = directory / f'{split}.npz'
    meta = read(path.with_suffix('.json'))
    identity = meta['identity']
    expected = dict(source=capture.SOURCE, split=split, task=capture.TASK, smoke=smoke,
                    probe=capture.PROBE, batch=capture.BATCH,
                    code_sha256=sha256_file(Path(capture.__file__)))
    if split == 'test':
        expected['validation_seal_sha256'] = seal_sha
    if (any(identity.get(key) != value for key, value in expected.items())
            or meta.get('view_order') != list(VIEWS) or meta.get('cls_width') != model.CLS_DIM):
        raise ValueError(f'Unexpected capture identity or view order: {path}')
    require_digest(path, meta['sha256'])
    source = Path(capture.CFG['sources'][capture.SOURCE]['path'])
    if Path(identity['source_path']) != source:
        raise ValueError(f'Unexpected frozen source: {path}')
    _, native_meta, native_sha, checkpoint_sha = native_scores(
        source, Path(capture.CFG['cache']) / capture.SOURCE / 'features', split, capture.TASK,
    )
    require_digest(source / 'config.json', identity['config_sha256'])
    if (native_sha != identity['native_sha256'] or checkpoint_sha != identity['checkpoint_sha256']
            or native_meta['protocol']['config_sha256'] != identity['config_sha256']):
        raise ValueError(f'Unexpected original score or checkpoint identity: {path}')
    with np.load(path, allow_pickle=False) as data:
        ids, counts, roster_ids, roster_reliable, cls, sample_ids, targets, reliable, logits = (
            data[key] for key in ('image_ids', 'counts', 'roster_ids', 'roster_reliable', 'cls',
                                  'sample_ids', 'targets', 'reliable', 'branch_logits')
        )
    images, people, scored = len(ids), len(roster_ids), len(sample_ids)
    if (not images or not scored or ids.shape != (images,) or ids.tolist() != sorted(set(ids.tolist()))
            or counts.shape != (images,) or counts.dtype.kind not in 'iu' or np.any(counts < 1)
            or counts.sum() != people or roster_ids.shape != (people,) or len(set(roster_ids.tolist())) != people
            or sample_ids.shape != (scored,) or len(set(sample_ids.tolist())) != scored
            or roster_reliable.shape != (people,) or roster_reliable.dtype != np.bool_
            or reliable.shape != (scored,) or reliable.dtype != np.bool_
            or targets.shape != (scored, model.N_LABELS) or not np.isin(targets, (0, 1)).all()
            or cls.shape != (people, model.N_VIEWS, model.CLS_DIM) or cls.dtype != np.float32
            or not np.isfinite(cls).all() or logits.shape != (scored, model.N_LABELS, model.N_VIEWS)
            or logits.dtype != np.float32 or not np.isfinite(logits).all()
            or (meta['images'], meta['roster_people'], meta['scored_people']) != (images, people, scored)):
        raise ValueError(f'Invalid complete or supervised roster: {path}')
    np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1, rtol=0, atol=1e-5)
    if split == 'train':
        for name, relative in (('roles', 'train_image_roles.json'), ('cohort', f'cohorts/task{capture.TASK}.json')):
            require_digest(source / relative, native_meta['protocol'][f'{name}_sha256'])
        assert_train_roles(source, ids)
    roster_inverse = np.repeat(np.arange(images), counts)
    roster_keys = np.asarray([group_key(person, split) for person in roster_ids])
    if not np.array_equal(roster_keys, ids[roster_inverse]):
        raise ValueError('Complete roster does not follow original-image order')
    lookup = {person: row for row, person in enumerate(roster_ids)}
    if not all(person in lookup for person in sample_ids):
        raise ValueError('Scored person is missing from the complete roster')
    score_rows = np.asarray([lookup[person] for person in sample_ids], dtype=np.int64)
    inverse = roster_inverse[score_rows]
    if len(np.unique(inverse)) != images or not np.array_equal(roster_reliable[score_rows], reliable):
        raise ValueError('Scored people and Face masks must match the complete image roster')
    return Stage(torch.from_numpy(cls), torch.from_numpy(roster_reliable), torch.from_numpy(roster_inverse),
                 torch.from_numpy(targets.astype(np.float32, copy=False)), torch.from_numpy(inverse),
                 torch.from_numpy(score_rows), ids, counts, sample_ids, torch.from_numpy(reliable),
                 torch.from_numpy(logits), identity)


def fixed_logits(stage):
    return fuse_logits(*stage.branch_logits.unbind(dim=-1), stage.reliable)


def metrics(stage, logits):
    if logits.shape != stage.targets.shape:
        raise ValueError('Logits and target rows do not align')
    scores = logits.numpy()
    targets = stage.targets.numpy()
    values = scores.astype(np.float64)
    per_person = (np.logaddexp(0, values) - targets * values).mean(axis=1)
    return dict(mAP=float(batch_map(scores[None], targets)[0]),
                image_bce=float(image_mean(per_person, stage.inverse.numpy(), len(stage.image_ids)).mean()))


def forward(fusion, stage, gate_override=None):
    logits, gate = fusion(stage, gate_override=gate_override)
    return logits[stage.score_rows], gate


def gate_stats(gate):
    by_image = gate.mean(dim=2)
    return {key: stat.tolist() for key, stat in {
        'base_mean': by_image.mean(dim=0),
        'between_image_std_of_view_mean': by_image.std(dim=0, unbiased=False),
        'between_image_std_mean_over_channels': gate.std(dim=0, unbiased=False).mean(dim=1),
        'within_image_channel_std_mean_over_images': gate.std(dim=2, unbiased=False).mean(dim=0),
    }.items()}


def shuffle_metrics(stage, trained, base, groups):
    rng = np.random.default_rng(model.SEED)
    permuted = base.clone()
    rows = []
    for _ in range(SHUFFLES):
        for group in groups:
            recipient = rng.permutation(group)
            permuted[recipient] = base[np.roll(recipient, 1)]
        scores, _ = forward(trained, stage, gate_override=permuted)
        rows.append(metrics(stage, scores))
    return dict(repeats=SHUFFLES, movable_images=sum(len(group) for group in groups),
                mean={key: float(np.mean([row[key] for row in rows])) for key in ('mAP', 'image_bce')}, rows=rows)


@torch.inference_mode()
def train_metrics(stage, models):
    return {'fixed': metrics(stage, fixed_logits(stage)),
            **{name: metrics(stage, forward(trained, stage)[0]) for name, trained in models.items()}}


@torch.inference_mode()
def report(directory, split, stage, models, smoke):
    fixed = fixed_logits(stage)
    results = {'fixed': metrics(stage, fixed)}
    if not smoke:
        np.testing.assert_allclose(tuple(results['fixed'].values()), FIXED_REFERENCE[split], rtol=0, atol=1e-12)

    arrays = dict(sample_ids=stage.sample_ids, image_ids=stage.image_ids, inverse=stage.inverse.numpy(),
                  reliable=stage.reliable.numpy(), fixed_logits=fixed.numpy())
    # Length and person-level reliable face pattern both remain fixed within a shuffle.
    group_input = SimpleNamespace(counts=stage.counts, roster_reliable=stage.roster_reliable.numpy())
    _, groups = compatible_images(group_input)
    for name, trained in models.items():
        logits, gate = forward(trained, stage)
        arrays[f'{name}_logits'] = logits.numpy()
        results[name] = metrics(stage, logits)
        if gate is not None:
            torch.testing.assert_close(gate.sum(dim=1), torch.ones_like(gate[:, 0]), rtol=0, atol=1e-6)
            results[name]['base_weight_stats'] = gate_stats(gate)
            arrays[f'{name}_base_weights'] = gate.numpy()
        if name in DYNAMIC_MODES:
            results[f'{name}_shuffled'] = shuffle_metrics(stage, trained, gate, groups)
    save_npz(directory / f'{split}_predictions.npz', **arrays)
    write_json(directory / f'{split}_metrics.json', dict(images=len(stage.image_ids), people=len(stage.sample_ids),
                                                          roster_people=len(stage.cls), metrics=results))
    return {name: row.get('mean', {'mAP': row.get('mAP'), 'image_bce': row.get('image_bce')})
            for name, row in results.items()}


def code_digests():
    return {'fit': sha256_file(Path(__file__)), 'model': sha256_file(Path(model.__file__)),
            'capture': sha256_file(Path(capture.__file__))}


def verify_seal(directory):
    seal = read(directory / 'validation_seal.json')
    if seal['code_sha256'] != code_digests() or set(seal['files']) != set(SEALED_FILES):
        raise ValueError('Validation seal no longer binds the original source and fitting code')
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
        training, validation = (read_stage(directory, name, smoke) for name in ('train', 'val'))
        assert_same_source(training.identity, validation.identity)
        models, histories = {}, {}
        for mode in model.MODES:
            models[mode], histories[mode] = model.fit(mode, training, smoke=smoke)
        fit_path = directory / 'fit.pt'
        temporary = fit_path.with_suffix(f'.{os.getpid()}.tmp')
        torch.save({name: trained.state_dict() for name, trained in models.items()}, temporary)
        temporary.replace(fit_path)
        write_json(directory / 'fit.json', dict(task=capture.TASK, seed=model.SEED, smoke=smoke,
                                               steps=model.SMOKE_STEPS if smoke else model.STEPS,
                                               learning_rate=model.LEARNING_RATE, weight_decay=model.WEIGHT_DECAY,
                                               training_history=histories, train_metrics=train_metrics(training, models),
                                               train_identity=training.identity))
        result = report(directory, split, validation, models, smoke)
        write_json(seal, dict(code_sha256=code_digests(), files={name: sha256_file(directory / name)
                                                               for name in SEALED_FILES}))
    else:
        verify_seal(directory)
        fit = read(directory / 'fit.json')
        if fit['smoke'] is not smoke:
            raise ValueError('Requested mode differs from sealed fitness mode')
        states = torch.load(directory / 'fit.pt', map_location='cpu', weights_only=True)
        if set(states) != set(model.MODES):
            raise ValueError('Unexpected sealed model modes')
        models = {}
        for name, state in states.items():
            trained = model.Fusion(name)
            trained.load_state_dict(state)
            models[name] = trained.eval()
        test = read_stage(directory, 'test', smoke, sha256_file(seal))
        assert_same_source(fit['train_identity'], test.identity)
        result = report(directory, split, test, models, smoke)
    print(split, result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split, args.smoke)
