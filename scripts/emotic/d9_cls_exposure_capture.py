"""Capture complete Task 0 original-image CLS under one frozen equal90 model."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import set_seed, task_indices
from scripts.emotic import d9_cls_linear_fit as prior_fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import Stage
from scripts.emotic.d9_cls_channel_capture import BATCH, CLS_WIDTH, TASK
from scripts.emotic.d9_cls_linear_capture import batch_features, read_native, smoke_mask, source_path, train_roles
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key
from scripts.emotic.d9_signed_flip_capture import compare_archive
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


OUT = Path('output/d9_cls_exposure/seed1')
PRIOR_TRAIN = Path('../multi-lane-main-d9-cls-linear-data/output/d9_cls_linear_data/seed1/formal')
SOURCE = 'equal90'
PROBE = 'cls_exposure_raw'
FORMAL_COUNTS = {'train': (4817, 5353), 'val': (1642, 2285), 'test': (2446, 3142)}
HELD_OUT_COUNTS = (496, 558)


def verify_train_alignment(scored, full, equal_exposure):
    for field in ('sample_ids', 'targets', 'reliable'):
        if not np.array_equal(scored[field], full[field]):
            raise ValueError(f'Existing equal90 TRAIN {field} differ from the complete native cohort')
    if not np.array_equal(scored['exposure'], equal_exposure):
        raise ValueError('Existing equal90 TRAIN exposure differs from the original-image roles')


def read_scored(split):
    """Use the prior full equal90 TRAIN score roster and original evaluation scores."""
    native, identity = read_native(SOURCE, split)
    if split != 'train':
        identity['roles_sha256'] = sha256_file(source_path(SOURCE) / 'train_image_roles.json')
        return native, identity

    prior_fit.verify_seal(PRIOR_TRAIN)
    fitted = prior_fit.read_stage(PRIOR_TRAIN, SOURCE, 'train', False)
    for field in ('source', 'source_path', 'native_sha256', 'checkpoint_sha256', 'config_sha256', 'roles_sha256'):
        if fitted.identity[field] != identity[field]:
            raise ValueError(f'Sealed equal90 TRAIN archive differs from its current source in {field}')
    scored = dict(sample_ids=fitted.sample_ids, targets=fitted.targets.numpy(),
                  reliable=fitted.roster_reliable.numpy(), branch_logits=fitted.branch_logits.numpy(),
                  exposure=fitted.exposure)
    full, full_identity = read_native('full', 'train')
    if (fitted.identity['roster_native_sha256'] != full_identity['native_sha256']
            or fitted.identity['held_native_sha256'] != identity['native_sha256']):
        raise ValueError('The previously sealed complete and held-out TRAIN score identities differ')
    verify_train_alignment(scored, full, train_roles(full, native))
    identity.update(roster_native_sha256=full_identity['native_sha256'],
                    prior_validation_seal_sha256=sha256_file(PRIOR_TRAIN / 'validation_seal.json'),
                    prior_train_capture_sha256=sha256_file(PRIOR_TRAIN / SOURCE / 'train.npz'))
    return scored, identity


def check_train_counts(image_keys, exposure, smoke):
    observed = (len(np.unique(image_keys[~exposure])), int((~exposure).sum()))
    if not exposure.any() or exposure.all() or (not smoke and observed != HELD_OUT_COUNTS):
        raise ValueError('Task 0 TRAIN capture must contain original-image exposure and held-out cohorts')
    if set(image_keys[exposure]) & set(image_keys[~exposure]):
        raise ValueError('Original-image role differs between scored people of one image')


def scored_subset(native, split, smoke):
    image_keys = np.asarray([group_key(person, split) for person in native['sample_ids']])
    scored = native
    if smoke:
        roles = native.get('exposure', np.zeros(len(image_keys), dtype=np.bool_))
        take = smoke_mask(native, image_keys, roles)
        scored = {key: rows[take] for key, rows in native.items()}
        image_keys = image_keys[take]
    if split == 'train':
        check_train_counts(image_keys, scored['exposure'], smoke)
    return scored, np.unique(image_keys)


def capture_identity(native_identity, smoke, seal_sha=None):
    identity = dict(native_identity, smoke=smoke, probe=PROBE, batch=BATCH,
                    code_sha256=sha256_file(Path(__file__)))
    if seal_sha is not None:
        identity['validation_seal_sha256'] = seal_sha
    return identity


def read_stage(directory, split, smoke, seal_sha=None):
    if split == 'test':
        if seal_sha is None:
            raise ValueError('Verify the current exposure Validation seal before reading Test')
        require_digest(directory / 'validation_seal.json', seal_sha)
    native, origin = read_scored(split)
    scored, expected_images = scored_subset(native, split, smoke)
    path = directory / f'{split}.npz'
    meta = read(path.with_suffix('.json'))
    identity = capture_identity(origin, smoke, seal_sha if split == 'test' else None)
    if (meta['identity'] != identity or meta['view_order'] != list(VIEWS) or meta['cls_width'] != CLS_WIDTH):
        raise ValueError(f'Unexpected exposure CLS archive identity: {path}')
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as archive:
        images, counts, roster, face, cls = (archive[key] for key in (
            'image_ids', 'counts', 'roster_ids', 'roster_reliable', 'cls'))
        for key, expected in scored.items():
            if not np.array_equal(archive[key], expected):
                raise ValueError(f'Selected scored rows changed in {path}/{key}')
    sample_ids, labels, reliable, logits = (scored[key] for key in ('sample_ids', 'targets', 'reliable', 'branch_logits'))
    people = len(roster)
    if (not np.array_equal(images, expected_images) or counts.shape != (len(images),)
            or counts.dtype.kind not in 'iu' or np.any(counts < 1) or counts.sum() != people
            or roster.shape != (people,) or len(set(roster.tolist())) != people
            or face.shape != (people,) or face.dtype != np.bool_
            or cls.shape != (people, len(VIEWS), CLS_WIDTH) or cls.dtype != np.float32 or not np.isfinite(cls).all()
            or (meta['images'], meta['roster_people'], meta['scored_people']) != (len(images), people, len(sample_ids))):
        raise ValueError(f'Invalid exposure CLS original-image roster: {path}')
    np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1, atol=1e-5, rtol=0)
    owners = np.repeat(np.arange(len(images)), counts)
    if [group_key(person, split) for person in roster] != images[owners].tolist():
        raise ValueError('Complete roster ordering does not follow original images')
    positions = {person: row for row, person in enumerate(roster)}
    if not all(person in positions for person in sample_ids):
        raise ValueError('Scored person missing from the complete roster')
    score_rows = np.asarray([positions[person] for person in sample_ids], dtype=np.int64)
    inverse = owners[score_rows]
    if len(np.unique(inverse)) != len(images) or not np.array_equal(face[score_rows], reliable):
        raise ValueError('Complete roster does not preserve the scored people and their Face masks')
    return Stage(torch.from_numpy(cls), torch.from_numpy(face), torch.from_numpy(owners),
                 torch.from_numpy(score_rows), torch.from_numpy(labels.astype(np.float32, copy=False)),
                 torch.from_numpy(reliable), torch.from_numpy(inverse), torch.from_numpy(logits),
                 images, sample_ids, roster, counts, identity)


@torch.inference_mode()
def capture(split, smoke=False):
    directory = OUT / ('smoke' if smoke else 'formal')
    seal = directory / 'validation_seal.json'
    if split == 'test' and not seal.is_file():
        raise ValueError('Lock exposure-study Validation before extracting Test')
    native, identity = read_scored(split)
    identity = capture_identity(identity, smoke, sha256_file(seal) if split == 'test' else None)
    dest = directory / f'{split}.npz'
    sidecar = dest.with_suffix('.json')
    if sidecar.is_file():
        cached = read(sidecar)
        if cached['identity'] != identity:
            raise ValueError('Existing equal90 exposure capture provenance differs')
        require_digest(dest, cached['sha256'])
        return

    scored, images = scored_subset(native, split, smoke)
    data = OriginalImages(input_paths(), split, scored['sample_ids'], scored['reliable'], False)
    if (data.scored_people != len(scored['sample_ids']) or data.names != images.tolist()
            or not smoke and (len(data.names), data.scored_people) != FORMAL_COUNTS[split]):
        raise ValueError('Equal90 Task 0 scored original-image cohort changed')

    model = load_evaluation_model(source_path(SOURCE), TASK).requires_grad_(False).eval()
    cls, original = batch_features(model, data, split)
    roster_ids = np.asarray(data.sample_ids)
    counts = np.asarray([len(rows) for rows in data.rows], dtype=np.int64)
    reliable = np.asarray(data.face_reliable, dtype=np.bool_)
    rows = len(roster_ids)
    if (len(set(roster_ids)) != rows or rows != counts.sum() or np.any(counts < 1)
            or [group_key(person, split) for person in roster_ids] != np.repeat(data.names, counts).tolist()
            or reliable.shape != (rows,) or cls.shape != (rows, len(VIEWS), CLS_WIDTH)
            or original.shape != (rows, len(task_indices(TASK)), len(VIEWS))
            or cls.dtype != np.float32 or not np.isfinite(cls).all() or not np.isfinite(original).all()):
        raise ValueError('Invalid Task 0 raw CLS or scored-image roster alignment')
    np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1, atol=1e-5, rtol=0)
    matches = compare_archive(roster_ids, reliable, original, scored)
    save_npz(dest, image_ids=np.asarray(data.names), counts=counts, roster_ids=roster_ids,
             roster_reliable=reliable, cls=cls, **scored)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(dest), view_order=list(VIEWS),
                             cls_width=CLS_WIDTH, images=len(data.names), roster_people=rows,
                             scored_people=data.scored_people, first_batch_original_logits_identical=True,
                             original_vs_score_archive=matches))
    print(split, len(data.names), rows, data.scored_people, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('train', 'val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    set_seed(1, True)
    capture(args.split, args.smoke)
