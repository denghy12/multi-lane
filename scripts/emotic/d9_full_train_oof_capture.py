"""Capture Task 0 classifier inputs from each held-out TRAIN encoder."""

import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import CLASS_ORDER, set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import Stage, read_stage
from scripts.emotic.d9_cls_channel_capture import BATCH, CLS_WIDTH, TASK
from scripts.emotic.d9_full_train_oof_partition import FOLDS
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key, keep_images, pack_images
from scripts.emotic.d9_signed_flip_capture import model_inputs
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


WORKERS = 2
CLASSES = tuple(task_indices(TASK))
BRANCH_FILES = ('config.json', 'train_image_roles.json', 'compact_checkpoints/task0.pth',
                'cohorts/task0.json', 'history/task0.json')
ARRAY_NAMES = ('image_ids', 'counts', 'roster_ids', 'roster_reliable', 'cls', 'sample_ids',
               'targets', 'reliable', 'branch_logits', 'head_weight', 'head_bias')


def capture_paths(out, fold, split):
    path = Path(out) / 'capture' / f'fold{fold}' / f'{split}.npz'
    return path, path.with_suffix('.json')


def check_folds(path, mode):
    manifest = read(path)
    if (manifest['task'], manifest['mode'], manifest['n_folds']) != (TASK, mode, FOLDS):
        raise ValueError('Capture has an incompatible Task 0 fold manifest')
    folds = manifest['folds']
    if [row['fold'] for row in folds] != list(range(FOLDS)):
        raise ValueError('Unexpected fold order')
    if any(row['cyclic_seen_fold'] != (row['fold'] + 1) % FOLDS for row in folds):
        raise ValueError('Cyclic TRAIN source mapping changed')
    return manifest


def train_membership(manifest, fold, branches):
    folds = manifest['folds']
    held = folds[fold]
    seen = folds[held['cyclic_seen_fold']]
    own = set(held['holdout_images'])
    all_images = set(manifest['all_image_ids'])
    roles = read(branches / 'train_image_roles.json')
    if ({image for image, role in roles.items() if role == 'fusion'} != own
            or {image for image, role in roles.items() if role == 'branch'} != all_images - own
            or own & set(seen['holdout_images'])):
        raise ValueError(f'Fold {fold} trained-image roles do not match the original-image partition')
    cohort = read(branches / 'cohorts/task0.json')
    score_sha = hashlib.sha256('\n'.join(sorted(held['holdout_score_ids'])).encode()).hexdigest()
    expected_held = dict(images=len(own), people=held['holdout_people'],
                         positives=held['holdout_positives'], sample_id_sha256=score_sha)
    expected_branch = dict(images=held['train_images'], people=held['train_people'],
                           positives=held['train_positives'])
    if (cohort['holdout'] != expected_held
            or any(cohort['branch'][key] != value for key, value in expected_branch.items())):
        raise ValueError(f'Fold {fold} branch-training people or supervision differ from the partition')
    wanted = set(held['holdout_images']) | set(seen['holdout_images'])
    scored = set(held['holdout_score_ids']) | set(seen['holdout_score_ids'])
    if {group_key(person, 'train') for person in scored} != wanted:
        raise ValueError(f'Fold {fold} native TRAIN person IDs do not match held-out and cyclic originals')
    return wanted, scored


def check_validation(out, fold, mode, seal_path):
    if seal_path is None or Path(seal_path).resolve() != (out / 'validation_seal.json').resolve():
        raise ValueError('Test capture requires this run\'s Validation seal')
    seal = read(seal_path)
    if seal['mode'] != mode:
        raise ValueError('Validation mode differs from Test')
    if seal['anchored_seal_sha256'] != read(out / 'folds.json')['source_seal_sha256']:
        raise ValueError('The Test evaluation roster must come from the locked anchored source')
    for required in (out / 'folds.json', *capture_paths(out, fold, 'val'), *capture_paths(out, fold, 'train')):
        require_digest(required, seal['files'][str(required.relative_to(out))])
    return sha256_file(seal_path)


def identity_for(out, branches, anchored, fold, split, mode, seal_path, batch, workers):
    seal = anchored / 'validation_seal.json'
    fold_path = out / 'folds.json'
    manifest = check_folds(fold_path, mode)
    folds_digest = sha256_file(fold_path)
    require_digest(seal, manifest['source_seal_sha256'])
    branch_digests = {name: sha256_file(branches / name) for name in BRANCH_FILES}
    fold_run = read(branches / 'config.json')
    if (fold_run['smoke'] != (mode == 'smoke') or fold_run['mode'] != 'sample_holdout'
            or not fold_run.get('branches_only') or fold_run.get('seed') != manifest['seed']
            or fold_run.get('fold') != fold or fold_run.get('folds_sha256') != folds_digest):
        raise ValueError('The current fold backbone/head training uses a different protocol')
    train_membership(manifest, fold, branches)
    path = anchored / f'{split}.npz'
    anchor_digest = sha256_file(path)
    if split != 'test':
        require_digest(path, read(seal)['files'][path.name])
    elif not seal_path:
        raise ValueError('Test capture requires a Validation seal')
    return dict(task=TASK, mode=mode, split=split, fold=fold, source_path=str(branches),
                anchored_path=str(anchored), anchored_capture_sha256=anchor_digest,
                anchored_sidecar_sha256=sha256_file(path.with_suffix('.json')),
                anchored_seal_sha256=manifest['source_seal_sha256'], checkpoint_sha256=branch_digests['compact_checkpoints/task0.pth'],
                config_sha256=branch_digests['config.json'], roles_sha256=branch_digests['train_image_roles.json'],
                branch_files=branch_digests, folds_sha256=folds_digest,
                code_sha256=sha256_file(Path(__file__)), batch=batch, workers=workers,
                validation_seal_sha256=sha256_file(seal_path) if split == 'test' else None)


def head_parameters(model):
    weights, biases = [], []
    for view in VIEWS:
        head = model.branches[view].head
        weight = head.weight.detach().float().cpu()
        bias = head.bias.detach().float().cpu()
        if weight.shape == (len(CLASS_ORDER), CLS_WIDTH) and bias.shape == (len(CLASS_ORDER),):
            weight, bias = weight[list(CLASSES)], bias[list(CLASSES)]
        if weight.shape != (len(CLASSES), CLS_WIDTH) or bias.shape != (len(CLASSES),):
            raise ValueError(f'Invalid {view} classifier dimensions')
        weights.append(weight)
        biases.append(bias)
    return torch.stack(weights).numpy(), torch.stack(biases).numpy()


def record_head_input(view, recorded, reread):
    def visit(head, args):
        features, = args
        if view in recorded or features.ndim != 3 or features.shape[1:] != (1, CLS_WIDTH):
            raise ValueError(f'Expected a single Task 0 classifier input for {view}')
        values = features[:, 0].detach().float()
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast('cuda', enabled=False):
                logits = F.linear(values, head.weight.float(), head.bias.float())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if logits.shape[1] == len(CLASS_ORDER):
            logits = logits[:, list(CLASSES)]
        recorded[view], reread[view] = values.cpu(), logits.cpu()
    return visit


@torch.inference_mode()
def capture_pixels(model, data, batch_size, workers, independent):
    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), batch_size),
                        num_workers=workers, collate_fn=keep_images, worker_init_fn=single_thread_worker,
                        **({'prefetch_factor': 1} if workers else {}))
    names, collected, native = [], [], []
    for groups in loader:
        ids, full, person, face, masks = zip(*groups)
        sizes = torch.tensor([len(mask) for mask in masks])
        owners = torch.repeat_interleave(torch.arange(len(ids)), sizes)
        full, person, face, masks = torch.stack(full), torch.cat(person), torch.cat(face), torch.cat(masks)
        for begin in range(0, len(masks), batch_size):
            rows = slice(begin, begin + batch_size)
            pixels = dict(full=full[owners[rows]].cuda(), person=person[rows].cuda(), face=face[rows].cuda())
            inputs = model_inputs(pixels, masks[rows].cuda())
            recorded, reread = {}, {}
            with ExitStack() as hooks, torch.autocast('cuda'):
                for view in VIEWS:
                    handle = model.branches[view].head.register_forward_pre_hook(record_head_input(view, recorded, reread))
                    hooks.callback(handle.remove)
                kwargs = {'independent_branches': True} if independent else {}
                model(inputs, sample_branch_only=True, **kwargs)
            if set(recorded) != set(VIEWS):
                raise ValueError('Missing a native stage-one classifier input')
            collected.append(torch.stack([recorded[view] for view in VIEWS], dim=1))
            native.append(torch.stack([reread[view] for view in VIEWS], dim=2))
        names.extend(ids)
    if names != data.names or not names:
        raise ValueError('Lost or reordered whole original-image rosters')
    return torch.cat(collected).numpy(), torch.cat(native).numpy()


def anchored_scored_rows(anchored, split, mode, out, fold, branches):
    old_seal = sha256_file(anchored / 'validation_seal.json') if split == 'test' else None
    stage = read_stage(anchored, split, mode == 'smoke', old_seal)
    if split == 'train':
        manifest = check_folds(out / 'folds.json', mode)
        wanted, scored = train_membership(manifest, fold, branches)
        keep = np.isin(stage.sample_ids, list(scored))
        if set(stage.sample_ids[keep].tolist()) != scored or set(stage.image_ids[stage.inverse.numpy()[keep]]) != wanted:
            raise ValueError(f'Fold {fold} captures a different Task 0 TRAIN cohort')
        np.testing.assert_array_equal(stage.sample_ids, manifest['all_score_ids'])
        np.testing.assert_array_equal(stage.image_ids, manifest['all_image_ids'])
    else:
        keep = np.ones(len(stage.sample_ids), dtype=np.bool_)
        wanted = set(stage.image_ids.tolist())
    roster = np.isin(stage.image_ids[stage.roster_inverse.numpy()], list(wanted))
    return stage, keep, roster, sorted(wanted)


def readout(cls, reliable, weight, bias):
    result = np.einsum('nvd,vcd->ncv', cls.astype(np.float64), weight.astype(np.float64))
    result += bias.T.astype(np.float64)
    result[~reliable, :, 2] = 0.
    return result.astype(np.float32)


@torch.inference_mode()
def capture(out, branches, anchored, fold, split, mode, seal_path, batch, workers):
    # Validate new run's seal before opening the original Test cohort or its pixels.
    if split == 'test':
        check_validation(out, fold, mode, seal_path)
    dest, sidecar = capture_paths(out, fold, split)
    identity = identity_for(out, branches, anchored, fold, split, mode, seal_path, batch, workers)
    if sidecar.is_file():
        previous = read(sidecar)
        if previous['identity'] != identity:
            raise ValueError(f'Existing fold {fold} {split} capture has a different identity')
        require_digest(dest, previous['sha256'])
        return
    if split != 'test' and (out / 'validation_seal.json').is_file():
        raise ValueError(f'Cannot add a new {split} capture after Validation is sealed')
    stage, keep, roster, images = anchored_scored_rows(anchored, split, mode, out, fold, branches)
    samples, reliable = stage.sample_ids[keep], stage.reliable.numpy()[keep]
    data = OriginalImages(input_paths(), split, samples, reliable, smoke=False)
    if data.names != images or data.scored_people != len(samples):
        raise ValueError(f'Fold {fold} {split} original roster and score order disagree')
    np.testing.assert_array_equal(data.sample_ids, stage.roster_ids[roster])
    np.testing.assert_array_equal(data.face_reliable, stage.roster_reliable.numpy()[roster])
    model = load_evaluation_model(branches, TASK).requires_grad_(False).eval()
    weight, bias = head_parameters(model)
    config = read(branches / 'config.json')
    cls, native = capture_pixels(model, data, batch, workers, config.get('branches_only', False))
    counts = np.asarray([len(rows) for rows in data.rows], dtype=np.int64)
    positions = {person: index for index, person in enumerate(data.sample_ids)}
    score_rows = np.asarray([positions[person] for person in samples], dtype=np.int64)
    if cls.shape != (len(data.sample_ids), len(VIEWS), CLS_WIDTH) or not np.isfinite(cls).all():
        raise ValueError('Invalid native CLS shape or values')
    np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1, rtol=0, atol=1e-5)
    branch_logits = readout(cls[score_rows], reliable, weight, bias)
    current = native[score_rows]
    current[~reliable, :, 2] = 0.
    np.testing.assert_allclose(current, branch_logits, rtol=0, atol=1e-5,
                               err_msg=f'Fold {fold} {split} GPU and CPU native head readouts')
    save_npz(dest, image_ids=np.asarray(images), counts=counts, roster_ids=np.asarray(data.sample_ids),
             roster_reliable=np.asarray(data.face_reliable, dtype=np.bool_), cls=cls, sample_ids=samples,
             targets=stage.targets.numpy()[keep], reliable=reliable, branch_logits=branch_logits,
             head_weight=weight, head_bias=bias)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(dest), image_count=len(images),
                             people=len(samples), roster_people=len(cls), view_order=list(VIEWS),
                             classes=list(CLASSES), cls_width=CLS_WIDTH,
                             max_abs_native_readout_error=float(np.abs(current - branch_logits).max())))
    print(f'{split} fold{fold}: {len(images)} originals, {len(samples)} scored, {len(cls)} visible', flush=True)


def load_capture(out, fold, split):
    """Verify provenance and read native CLS, matching heads, labels and original roster."""
    out = Path(out)
    path, sidecar = capture_paths(out, fold, split)
    meta = read(sidecar)
    ident = meta['identity']
    mode = ident['mode']
    branches = Path(ident['source_path'])
    anchored = Path(ident['anchored_path'])
    if split == 'test':
        digest = check_validation(out, fold, mode, out / 'validation_seal.json')
        if ident['validation_seal_sha256'] != digest:
            raise ValueError('Fold Test capture preceded or differs from the Validation seal')
    expected = identity_for(out, branches, anchored, fold, split, mode,
                            out / 'validation_seal.json' if split == 'test' else None,
                            ident['batch'], ident['workers'])
    if ident != expected or meta['classes'] != list(CLASSES) or meta['view_order'] != list(VIEWS):
        raise ValueError(f'Fold {fold} {split} capture identity changed')
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(ARRAY_NAMES):
            raise ValueError('Unexpected fold CLS archive fields')
        (images, counts, roster_ids, roster_face, cls, subjects, labels, flags,
         logits, weight, bias) = (archive[key] for key in ARRAY_NAMES)
    if (images.tolist() != sorted(set(images.tolist()))
            or roster_face.dtype != np.bool_ or flags.dtype != np.bool_
            or cls.shape != (len(roster_ids), len(VIEWS), CLS_WIDTH) or cls.dtype != np.float32
            or labels.shape != (len(subjects), len(CLASSES)) or labels.dtype != np.float32
            or logits.shape != (len(subjects), len(CLASSES), len(VIEWS))
            or weight.shape != (len(VIEWS), len(CLASSES), CLS_WIDTH) or bias.shape != (len(VIEWS), len(CLASSES))
            or any(not np.isfinite(array).all() for array in (cls, logits, weight, bias))
            or len(set(roster_ids.tolist())) != len(roster_ids) or len(set(subjects.tolist())) != len(subjects)
            or counts.shape != (len(images),) or np.any(counts < 1)
            or not np.isin(labels, (0, 1)).all() or roster_face.shape != (len(roster_ids),)
            or flags.shape != (len(subjects),)
            or (meta['image_count'], meta['people'], meta['roster_people']) != (len(images), len(subjects), len(roster_ids))):
        raise ValueError(f'Invalid fold {fold} complete roster for {split}')
    if split == 'train':
        expected_images, expected_subjects = train_membership(check_folds(out / 'folds.json', mode), fold, branches)
        if set(images.tolist()) != expected_images or set(subjects.tolist()) != expected_subjects:
            raise ValueError('Saved TRAIN membership differs from the original folds')
    roster_inverse = np.repeat(np.arange(len(images)), counts)
    np.testing.assert_array_equal([group_key(person, split) for person in roster_ids], images[roster_inverse])
    positions = {person: index for index, person in enumerate(roster_ids)}
    score_rows = np.asarray([positions[person] for person in subjects], dtype=np.int64)
    owners = roster_inverse[score_rows]
    np.testing.assert_array_equal(np.unique(owners), np.arange(len(images)))
    np.testing.assert_array_equal(roster_face[score_rows], flags)
    np.testing.assert_array_equal(readout(cls[score_rows], flags, weight, bias), logits)
    stage = Stage(torch.from_numpy(cls), torch.from_numpy(roster_face), torch.from_numpy(roster_inverse),
                  torch.from_numpy(score_rows), torch.from_numpy(labels), torch.from_numpy(flags),
                  torch.from_numpy(owners), torch.from_numpy(logits), images, subjects, roster_ids, counts,
                  dict(ident, capture_sha256=meta['sha256']))
    return stage, (torch.from_numpy(weight), torch.from_numpy(bias))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    p.add_argument('--fold', type=int, choices=range(FOLDS), required=True)
    p.add_argument('--branches', type=Path, required=True)
    p.add_argument('--anchored', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=('train', 'val', 'test'), required=True)
    p.add_argument('--validation-seal', type=Path)
    p.add_argument('--batch-size', type=int, default=BATCH)
    p.add_argument('--workers', type=int, default=WORKERS)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    set_seed(1, True)
    capture(args.out, args.branches, args.anchored, args.fold, args.split,
            args.mode, args.validation_seal, args.batch_size, args.workers)
