"""Fit and seal Task 0 linear readouts on three source/exposure combinations."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_linear_capture as capture
from scripts.emotic import d9_cls_linear_probe as probe
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_box_attention_fit import assert_same_source
from scripts.emotic.d9_fill_image_source import native_scores
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits


SOURCES = ('equal90', 'full')
GROUP_SOURCES = {'A': 'equal90', 'B': 'equal90', 'C': 'full'}
FORMAL_COUNTS = {'train': (4817, 5353), 'val': (1642, 2285), 'test': (2446, 3142)}
ARTIFACTS = ('fit.json', 'fit.npz', 'train_oof.npz', 'val_metrics.json', 'val_predictions.npz')
SEALED_FILES = (*ARTIFACTS, *(f'{source}/{split}.{suffix}' for source in SOURCES
                             for split in ('train', 'val') for suffix in ('npz', 'json')))


@dataclass
class Stage:
    cls: torch.Tensor
    targets: torch.Tensor
    roster_reliable: torch.Tensor
    roster_inverse: torch.Tensor
    inverse: torch.Tensor
    score_rows: torch.Tensor
    image_ids: np.ndarray
    sample_ids: np.ndarray
    branch_logits: torch.Tensor
    exposure: np.ndarray
    identity: dict


def build_stage(cls, targets, reliable, ids, sample_ids, logits, exposure, identity):
    index = {image: j for j, image in enumerate(ids)}
    keys = [group_key(person, identity['split']) for person in sample_ids]
    if set(keys) != set(index):
        raise ValueError('Scored people and declared original images differ')
    inverse = torch.tensor([index[image] for image in keys], dtype=torch.long)
    return Stage(torch.from_numpy(cls), torch.from_numpy(targets.astype(np.float32, copy=False)),
                 torch.from_numpy(reliable), inverse, inverse, torch.arange(len(sample_ids)),
                 ids, sample_ids, torch.from_numpy(logits), exposure, identity)


def read_stage(directory, source, split, smoke, seal_sha=None):
    path = directory / source / f'{split}.npz'
    meta = read(path.with_suffix('.json'))
    identity = meta['identity']
    expected = dict(source=source, split=split, smoke=smoke, task=0, probe=capture.PROBE, batch=capture.BATCH,
                    code_sha256=sha256_file(Path(capture.__file__)))
    if split == 'test':
        expected['validation_seal_sha256'] = seal_sha
    if (any(identity.get(key) != value for key, value in expected.items())
            or meta.get('view_order') != list(VIEWS) or meta.get('cls_width') != 512):
        raise ValueError(f'Unexpected capture identity: {path}')
    require_digest(path, meta['sha256'])
    root = Path(identity['source_path'])
    if root != capture.source_path(source):
        raise ValueError(f'Unexpected frozen source: {path}')
    require_digest(root / 'config.json', identity['config_sha256'])
    native_path, native_meta, native_sha, checkpoint_sha = native_scores(
        root, Path(capture.CFG['cache']) / source / 'features', split, 0)
    if (identity['native_sha256'] != native_sha or identity['checkpoint_sha256'] != checkpoint_sha
            or identity['config_sha256'] != native_meta['protocol']['config_sha256']):
        raise ValueError(f'Original score or checkpoint provenance changed: {path}')
    with np.load(path, allow_pickle=False) as data:
        ids, sample_ids, reliable, cls, targets, logits, exposure = (
            data[key] for key in ('image_ids', 'sample_ids', 'reliable', 'cls',
                                  'targets', 'branch_logits', 'exposure')
        )
    count, people = len(ids), len(sample_ids)
    if not smoke and (count, people) != FORMAL_COUNTS[split]:
        raise ValueError(f'The original formal cohort changed: {path}')
    if (not count or not people or ids.shape != (count,) or ids.tolist() != sorted(set(ids.tolist()))
            or sample_ids.shape != (people,) or len(set(sample_ids.tolist())) != people
            or reliable.shape != (people,) or reliable.dtype != np.bool_
            or exposure.shape != (people,) or exposure.dtype != np.bool_
            or targets.shape != (people, 5) or not np.isin(targets, (0, 1)).all()
            or cls.shape != (people, 3, 512) or cls.dtype != np.float32 or not np.isfinite(cls).all()
            or logits.shape != (people, 5, 3) or logits.dtype != np.float32 or not np.isfinite(logits).all()
            or (meta['images'], meta['scored_people'], meta['exposed_people']) != (count, people, int(exposure.sum()))):
        raise ValueError(f'Invalid Task 0 CLS, score rows, labels or exposure: {path}')
    np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1, atol=1e-5, rtol=0)
    stage = build_stage(cls, targets, reliable, ids, sample_ids, logits, exposure, identity)
    if split == 'train':
        roles_path = root / 'train_image_roles.json'
        require_digest(roles_path, native_meta['protocol']['roles_sha256'])
        roles = read(roles_path)
        expected_role = {'branch': True, 'fusion': False} if source == 'equal90' else {'both': True}
        image_exposure = np.asarray([expected_role[roles[image]] for image in ids])
        if not np.array_equal(exposure, image_exposure[stage.inverse.numpy()]):
            raise ValueError('TRAIN exposure does not follow the locked original-image roles')
    else:
        if np.any(exposure):
            raise ValueError('Validation or Test unexpectedly marked branch-exposed')
        with np.load(native_path, allow_pickle=False) as archive:
            selected = np.isin(archive['sample_ids'], sample_ids)
            for field, actual in (('sample_ids', sample_ids), ('targets', targets),
                                  ('reliable', reliable), ('branch_logits', logits)):
                if not np.array_equal(actual, archive[field][selected]):
                    raise ValueError(f'{split} frozen {field} do not match the source score order')
    return stage


def assert_paired(left, right):
    for field in ('image_ids', 'sample_ids'):
        if not np.array_equal(getattr(left, field), getattr(right, field)):
            raise ValueError(f'Source capture rows differ on {field}')
    for field in ('targets', 'roster_reliable', 'inverse'):
        if not torch.equal(getattr(left, field), getattr(right, field)):
            raise ValueError(f'Source capture scoring metadata differs on {field}')


def paired_stage(directory, split, smoke, seal_sha=None):
    stages = {source: read_stage(directory, source, split, smoke, seal_sha) for source in SOURCES}
    assert_paired(*stages.values())
    equal90, full = (stages[source].identity for source in SOURCES)
    if split == 'train':
        if any(info['roster_native_sha256'] != full['native_sha256']
               or info['held_native_sha256'] != equal90['native_sha256'] for info in (equal90, full)):
            raise ValueError('TRAIN source captures disagree on common and held-out roster provenance')
    elif any(info['roster_native_sha256'] != info['native_sha256']
             or info['peer_native_sha256'] != other['native_sha256'] for info, other in ((equal90, full), (full, equal90))):
        raise ValueError('Evaluation source captures disagree on the original score cache provenance')
    return stages


def heldout(stage, smoke):
    rows = ~stage.exposure
    ids = stage.image_ids[np.unique(stage.inverse.numpy()[rows])]
    if not smoke and (len(ids), int(rows.sum())) != (496, 558):
        raise ValueError('The formal held-out TRAIN cohort changed')
    return build_stage(stage.cls.numpy()[rows], stage.targets.numpy()[rows],
                       stage.roster_reliable.numpy()[rows], ids, stage.sample_ids[rows],
                       stage.branch_logits.numpy()[rows], stage.exposure[rows], stage.identity)


def original_scores(stage):
    full, person, face = stage.branch_logits.unbind(dim=-1)
    return {'original_full': full.numpy(),
            'original_fixed': fuse_logits(full, person, face, stage.roster_reliable).numpy()}


def train(directory, sources, smoke):
    groups = dict(A=heldout(sources['equal90'], smoke), B=sources['equal90'], C=sources['full'])
    common = probe.make_folds(groups['B'], smoke=smoke)
    folds = {'A': probe.make_folds(groups['A'], smoke=smoke), 'B': common, 'C': common}
    state, histories, oof = {}, {}, {}
    for group, stage in groups.items():
        histories[group] = dict(source=GROUP_SOURCES[group], images=len(stage.image_ids), people=len(stage.sample_ids),
                                exposed_people=int(stage.exposure.sum()),
                                original={name: probe.metrics(stage, logits)
                                          for name, logits in original_scores(stage).items()},
                                probes={})
        oof.update({f'{group}_sample_ids': stage.sample_ids, f'{group}_image_ids': stage.image_ids,
                    f'{group}_fold': folds[group], f'{group}_inverse': stage.inverse.numpy()})
        for mode in probe.MODES:
            key = f'{group}_{mode}'
            fitted, history, predictions = probe.fit(mode, stage, smoke=smoke, folds=folds[group])
            histories[group]['probes'][mode] = history
            oof[key] = predictions
            state.update({f'{key}_{name}': values for name, values in fitted.items()})
    save_npz(directory / 'fit.npz', **state)
    save_npz(directory / 'train_oof.npz', **oof)
    write_json(directory / 'fit.json', dict(task=0, smoke=smoke, seed=probe.SEED,
                                           fit_groups=histories,
                                           sources={name: stage.identity for name, stage in sources.items()}))
    return state


def score_delta(scores, baseline):
    return dict(mAP=scores['mAP'] - baseline['mAP'], image_bce=scores['image_bce'] - baseline['image_bce'],
                class_AP={name: value - baseline['class_AP'][name] for name, value in scores['class_AP'].items()})


def report(directory, split, sources, state):
    first = sources['equal90']
    out = dict(image_ids=first.image_ids, sample_ids=first.sample_ids,
               inverse=first.inverse.numpy(), targets=first.targets.numpy(),
               reliable=first.roster_reliable.numpy())
    result = dict(images=len(first.image_ids), people=len(first.sample_ids), sources={}, groups={})
    for name, stage in sources.items():
        rows = original_scores(stage)
        out.update({f'{name}_{mode}': logits for mode, logits in rows.items()})
        result['sources'][name] = {mode: probe.metrics(stage, logits) for mode, logits in rows.items()}
    for group, source in GROUP_SOURCES.items():
        stage = sources[source]
        result['groups'][group] = dict(source=source, metrics={})
        for mode in probe.MODES:
            key = f'{group}_{mode}'
            fitted = {name: state[f'{key}_{name}'] for name in ('kernel', 'bias')}
            logits = probe.predict(mode, stage, fitted)
            out[key] = logits
            scores = probe.metrics(stage, logits)
            for baseline, reference in result['sources'][source].items():
                scores[f'delta_vs_{baseline}'] = score_delta(scores, reference)
            result['groups'][group]['metrics'][mode] = scores
    save_npz(directory / f'{split}_predictions.npz', **out)
    write_json(directory / f'{split}_metrics.json', result)
    return {group: {mode: row['mAP'] for mode, row in values['metrics'].items()}
            for group, values in result['groups'].items()}


def code_digests():
    return {'fit': sha256_file(Path(__file__)), 'probe': sha256_file(Path(probe.__file__)),
            'capture': sha256_file(Path(capture.__file__))}


def verify_seal(directory):
    seal = read(directory / 'validation_seal.json')
    if seal['code_sha256'] != code_digests() or set(seal['files']) != set(SEALED_FILES):
        raise ValueError('Global Validation seal no longer binds current code and both source archives')
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)


def run(split, smoke):
    directory = capture.OUT / ('smoke' if smoke else 'formal')
    seal = directory / 'validation_seal.json'
    if split == 'val':
        if seal.exists():
            verify_seal(directory)
            print('Both Validation sources already sealed', flush=True)
            return
        sources = paired_stage(directory, 'train', smoke)
        evaluation = paired_stage(directory, 'val', smoke)
        for source in SOURCES:
            assert_same_source(sources[source].identity, evaluation[source].identity)
        state = train(directory, sources, smoke)
        summary = report(directory, split, evaluation, state)
        write_json(seal, dict(code_sha256=code_digests(), files={name: sha256_file(directory / name)
                                                               for name in SEALED_FILES}))
    else:
        verify_seal(directory)
        fit = read(directory / 'fit.json')
        if fit['smoke'] != smoke:
            raise ValueError('Requested Test mode differs from sealed fit mode')
        evaluation = paired_stage(directory, split, smoke, sha256_file(seal))
        for source in SOURCES:
            assert_same_source(fit['sources'][source], evaluation[source].identity)
        with np.load(directory / 'fit.npz', allow_pickle=False) as state:
            expected = {f'{group}_{mode}_{field}' for group in GROUP_SOURCES
                        for mode in probe.MODES for field in ('kernel', 'bias')}
            if set(state.files) != expected:
                raise ValueError('The sealed fit archive does not contain all nine models')
            summary = report(directory, split, evaluation, state)
    print(split, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split, args.smoke)
