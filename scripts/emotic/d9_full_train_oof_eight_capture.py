"""Read each Task CLS on held-out and cyclically seen TRAIN originals."""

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
from multi_lane.track_a.runner import TASK_SIZES, set_seed, task_indices
from scripts.emotic import d9_cls_gate_eight_eval as signed
from scripts.emotic import d9_full_train_oof_capture as task0
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_channel_capture import BATCH, CLS_WIDTH
from scripts.emotic.d9_full_train_oof_partition import FOLDS
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key, keep_images, pack_images
from scripts.emotic.d9_signed_flip_capture import model_inputs
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model, read_state
from scripts.emotic.run_r1_frozen_cross_view import input_paths


LAST = len(TASK_SIZES) - 1
FILES = ('config.json', 'train_image_roles.json')
SEALS = ('source_seal_sha256', 'anchor_seal_sha256', 'prior_task0_seal_sha256')


def capture_paths(out, fold, split, task=None):
    directory = Path(out) / 'capture' / f'fold{fold}'
    path = directory / 'train' / f'task{task}.npz' if split == 'train' else directory / f'{split}.npz'
    return path, path.with_suffix('.json')


def check_manifest(out, mode):
    manifest = read(Path(out) / 'folds.json')
    if (manifest['mode'] != mode or manifest['n_folds'] != FOLDS
            or manifest['task_sizes'] != list(TASK_SIZES)
            or [row['fold'] for row in manifest['folds']] != list(range(FOLDS))
            or any(row['cyclic_seen_fold'] != (row['fold'] + 1) % FOLDS for row in manifest['folds'])):
        raise ValueError('Incompatible whole-original eight-task partition')
    return manifest


def task_membership(manifest, fold, task):
    owner = manifest['folds'][fold]
    held = owner['task_holdouts'][str(task)]
    seen = manifest['folds'][owner['cyclic_seen_fold']]['task_holdouts'][str(task)]
    images = set(held['holdout_images']) | set(seen['holdout_images'])
    people = set(held['holdout_score_ids']) | set(seen['holdout_score_ids'])
    if ({group_key(person, 'train') for person in people} != images
            or set(held['holdout_images']) & set(seen['holdout_images'])):
        raise ValueError(f'Task {task} fold {fold} lost its original-level exposure assignments')
    return images, people


def check_training_roles(branches, manifest, fold, task):
    owner = manifest['folds'][fold]
    roles = read(branches / 'train_image_roles.json')
    globally_held = set(owner['holdout_images'])
    if ({name for name, role in roles.items() if role == 'fusion'} != globally_held
            or {name for name, role in roles.items() if role == 'branch'} != set(manifest['all_image_ids']) - globally_held):
        raise ValueError(f'Fold {fold} branch/fusion roles changed between tasks')
    held = owner['task_holdouts'][str(task)]
    old = read(branches / 'cohorts' / f'task{task}.json')
    held_sha = hashlib.sha256('\n'.join(sorted(held['holdout_score_ids'])).encode()).hexdigest()
    expected = dict(images=len(held['holdout_images']), people=held['holdout_people'],
                    positives=held['holdout_positives'], sample_id_sha256=held_sha)
    train = dict(images=held['train_images'], people=held['train_people'], positives=held['train_positives'])
    if (old['holdout'] != expected or any(old['branch'][key] != value for key, value in train.items())
            or set(held['holdout_images']) != globally_held & set(manifest['tasks'][str(task)]['all_image_ids'])):
        raise ValueError(f'Task {task} fold {fold} training cohort no longer matches the partition')


def check_validation(out, fold, manifest, seal_path):
    path = Path(out) / 'validation_seal.json'
    if seal_path is None or Path(seal_path).resolve() != path.resolve():
        raise ValueError('Test capture requires this run\'s Validation seal')
    lock = read(path)
    if lock['mode'] != manifest['mode'] or any(lock[key] != manifest[key] for key in SEALS):
        raise ValueError('Validation lock is for a different dataset, partition, or mode')
    paths = [out / 'folds.json', *capture_paths(out, fold, 'val')]
    for task in range(1, LAST + 1):
        paths.extend(capture_paths(out, fold, 'train', task))
    for file in paths:
        require_digest(file, lock['files'][str(file.relative_to(out))])
    return sha256_file(path)


def source_paths(source, split, task):
    path = source / 'train' / f'task{task}.npz' if split == 'train' else source / f'{split}.npz'
    return path, path.with_suffix('.json')


def capture_identity(out, branches, source, fold, split, task, mode, seal_path, batch, workers):
    manifest = check_manifest(out, mode)
    validation_sha = check_validation(out, fold, manifest, seal_path) if split == 'test' else None
    fold_sha = sha256_file(out / 'folds.json')
    full_seal = source / 'validation_seal.json'
    require_digest(full_seal, manifest['source_seal_sha256'])
    config = read(branches / 'config.json')
    if (config['fold'] != fold or config['folds_sha256'] != fold_sha
            or config['mode'] != 'sample_holdout' or not config.get('branches_only')
            or config['tasks'] != len(TASK_SIZES) or config['seed'] != manifest['seed']
            or config['smoke'] != (mode == 'smoke')):
        raise ValueError(f'Unexpected stage-one fold settings for fold {fold}')
    check_training_roles(branches, manifest, fold, task)
    checkpoints = (task,) if split == 'train' else tuple(range(task + 1))
    branch_paths = (*FILES, f'cohorts/task{task}.json', f'history/task{task}.json',
                    *(f'compact_checkpoints/task{lane}.pth' for lane in checkpoints))
    full_paths = source_paths(source, split, task)
    entries = {name: sha256_file(branches / name) for name in branch_paths}
    full_files = {str(file.relative_to(source)): sha256_file(file) for file in full_paths}
    if split != 'test':
        lock = read(full_seal)['files']
        if any(lock[key] != value for key, value in full_files.items()):
            raise ValueError('Source capture differs from its seal')
    return dict(task=task, mode=mode, split=split, fold=fold, source_path=str(source),
                branch_path=str(branches), branch_files=entries, source_files=full_files,
                source_seal_sha256=manifest['source_seal_sha256'], folds_sha256=fold_sha,
                validation_seal_sha256=validation_sha, code_sha256=sha256_file(Path(__file__)),
                batch=batch, workers=workers)


def source_stage(source, split, task, mode):
    seal = sha256_file(source / 'validation_seal.json') if split == 'test' else None
    return signed.read_capture(source, split, task, mode == 'smoke', seal)[1]


def capture_scope(full, manifest, fold, split, task):
    if split == 'train':
        scope = manifest['tasks'][str(task)]
        np.testing.assert_array_equal(full.image_ids, scope['all_image_ids'])
        np.testing.assert_array_equal(full.sample_ids, scope['all_score_ids'])
        wanted, subjects = task_membership(manifest, fold, task)
        keep = np.isin(full.sample_ids, list(subjects))
        if set(full.sample_ids[keep].tolist()) != subjects:
            raise ValueError('Fold TRAIN membership differs from the signed official roster')
    else:
        wanted = set(full.image_ids.tolist())
        keep = np.ones(len(full.sample_ids), dtype=np.bool_)
    images = sorted(wanted)
    roster = np.isin(full.image_ids[full.roster_inverse.numpy()], images)
    return keep, roster, images


def lane_columns(lanes):
    return tuple(tuple(task_indices(lane)) for lane in lanes)


def fold_heads(model, columns):
    weights = [model.branches[v].head.weight.detach().float().cpu() for v in VIEWS]
    biases = [model.branches[v].head.bias.detach().float().cpu() for v in VIEWS]
    active = [index for col in columns for index in col]
    return torch.stack([x[active] for x in weights]), torch.stack([x[active] for x in biases])


def check_frozen_heads(branches, weight, bias):
    config = read(branches / 'config.json')
    offset = 0
    for task, size in enumerate(TASK_SIZES):
        path = branches / 'compact_checkpoints' / f'task{task}.pth'
        added = signed.head_rows(read_state(path, config, task), task)
        for final, earlier in zip((weight, bias), added):
            np.testing.assert_array_equal(final[:, offset:offset + size], earlier.numpy(),
                                          err_msg=f'Fold Task {task} head changed after introduction')
        offset += size


def tap_input(view, columns, recorded, reread):
    def hook(head, args):
        features, = args
        if view in recorded or features.ndim != 3 or features.shape[1:] != (len(columns), CLS_WIDTH):
            raise ValueError(f'Unexpected native classifier CLS at {view}')
        z = features.detach().float()
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast('cuda', enabled=False):
                logits = [F.linear(z[:, lane], head.weight[list(col)].float(), head.bias[list(col)].float())
                          for lane, col in enumerate(columns)]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        recorded[view], reread[view] = z.cpu(), torch.cat(logits, dim=1).cpu()
    return hook


@torch.inference_mode()
def capture_pixels(model, data, cols, all_lanes, batch_size, workers):
    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), batch_size),
                        num_workers=workers, collate_fn=keep_images, worker_init_fn=single_thread_worker,
                        **({'prefetch_factor': 1} if workers else {}))
    names, collected, native = [], [], []
    for groups in loader:
        ids, full, person, face, masks = zip(*groups)
        owners = torch.repeat_interleave(torch.arange(len(ids)), torch.tensor([len(mask) for mask in masks]))
        full, person, face, masks = torch.stack(full), torch.cat(person), torch.cat(face), torch.cat(masks)
        for start in range(0, len(masks), batch_size):
            rows = slice(start, start + batch_size)
            pixels = dict(full=full[owners[rows]].cuda(), person=person[rows].cuda(), face=face[rows].cuda())
            inputs = model_inputs(pixels, masks[rows].cuda())
            recorded, reread = {}, {}
            with ExitStack() as hooks, torch.autocast('cuda'):
                for view in VIEWS:
                    handle = model.branches[view].head.register_forward_pre_hook(tap_input(view, cols, recorded, reread))
                    hooks.callback(handle.remove)
                model(inputs, all_seen=all_lanes, sample_branch_only=True, independent_branches=True)
            if set(recorded) != set(VIEWS):
                raise ValueError('Missing native branch classifier inputs')
            z = torch.stack([recorded[view] for view in VIEWS], dim=2)
            collected.append(z if all_lanes else z[:, 0])
            native.append(torch.stack([reread[view] for view in VIEWS], dim=2))
        names.extend(ids)
    if not names or names != data.names:
        raise ValueError('Whole-original roster order changed during fold capture')
    return torch.cat(collected).numpy(), torch.cat(native).numpy()


def cpu_readout(cls, reliable, weight, bias, cols):
    if cls.ndim == 3:
        cls = cls[:, None]
    offsets = np.r_[0, np.cumsum([len(c) for c in cols])]
    result = []
    for lane, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        projected = np.einsum('nvd,vcd->ncv', cls[:, lane].astype(np.float64),
                              weight[:, start:end].astype(np.float64))
        result.append(projected + bias[:, start:end].T.astype(np.float64))
    logits = np.concatenate(result, axis=1)
    logits[~reliable, :, 2] = 0.
    return logits.astype(np.float32)


@torch.inference_mode()
def capture(out, branches, source, fold, split, task, mode, seal_path, batch_size, workers):
    if (split == 'train' and not 1 <= task <= LAST) or (split != 'train' and task != LAST):
        raise ValueError('Task 0 TRAIN is reused; Validation and Test use the final checkpoint')
    identity = capture_identity(out, branches, source, fold, split, task, mode, seal_path, batch_size, workers)
    dest, sidecar = capture_paths(out, fold, split, task)
    if sidecar.is_file():
        saved = read(sidecar)
        if saved['identity'] != identity:
            raise ValueError(f'Existing {split} fold {fold} task {task} capture identity differs')
        require_digest(dest, saved['sha256'])
        return
    if split != 'test' and (out / 'validation_seal.json').exists():
        raise ValueError('New captures are forbidden after Validation is sealed')
    manifest = check_manifest(out, mode)
    full = source_stage(source, split, task, mode)
    keep, roster, images = capture_scope(full, manifest, fold, split, task)
    ids, reliable = full.sample_ids[keep], full.reliable.numpy()[keep]
    targets = full.targets.numpy()[keep]
    data = OriginalImages(input_paths(), split, ids, reliable, False)
    if data.names != images or data.scored_people != len(ids):
        raise ValueError('Fold extraction changed the signed original or scored people')
    np.testing.assert_array_equal(data.sample_ids, full.roster_ids[roster])
    np.testing.assert_array_equal(data.face_reliable, full.roster_reliable.numpy()[roster])
    model = load_evaluation_model(branches, task).requires_grad_(False).eval()
    all_lanes = split != 'train'
    cols = lane_columns(range(task + 1) if all_lanes else (task,))
    head_weight, head_bias = (x.numpy() for x in fold_heads(model, cols))
    if all_lanes:
        check_frozen_heads(branches, head_weight, head_bias)
    cls, native = capture_pixels(model, data, cols, all_lanes, batch_size, workers)
    counts = np.asarray([len(rows) for rows in data.rows], dtype=np.int64)
    positions = {person: i for i, person in enumerate(data.sample_ids)}
    score_rows = np.asarray([positions[person] for person in ids], dtype=np.int64)
    lane_shape = (len(cols),) if all_lanes else ()
    if cls.shape != (len(data.sample_ids), *lane_shape, len(VIEWS), CLS_WIDTH) or not np.isfinite(cls).all():
        raise ValueError('Unexpected CLS shape or values')
    np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1., rtol=0, atol=1e-5)
    branch_logits = cpu_readout(cls[score_rows], reliable, head_weight, head_bias, cols)
    current = native[score_rows]
    current[~reliable, :, 2] = 0.
    np.testing.assert_allclose(current, branch_logits, atol=1e-5, rtol=0)
    save_npz(dest, image_ids=np.asarray(images), counts=counts, roster_ids=np.asarray(data.sample_ids),
             roster_reliable=np.asarray(data.face_reliable, dtype=np.bool_), cls=cls, sample_ids=ids,
             targets=targets, reliable=reliable, branch_logits=branch_logits,
             head_weight=head_weight, head_bias=head_bias)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(dest),
                             classes=[list(c) for c in cols], view_order=list(VIEWS), cls_width=CLS_WIDTH,
                             images=len(images), scored_people=len(ids), roster_people=len(cls),
                             max_abs_native_readout_error=float(np.abs(current - branch_logits).max())))
    print(f'{split} fold {fold} task {task}: {len(images)} originals, {len(ids)} scored, {len(cls)} visible',
          flush=True)


def prior_train_capture(out, fold, previous_task0):
    if previous_task0 is None:
        raise ValueError('Task 0 TRAIN requires the sealed prior Task 0 capture root')
    out, prior = Path(out), Path(previous_task0)
    manifest = read(out / 'folds.json')
    seal = prior / 'validation_seal.json'
    require_digest(seal, manifest['prior_task0_seal_sha256'])
    digests = read(seal)['files']
    for path in task0.capture_paths(prior, fold, 'train'):
        require_digest(path, digests[str(path.relative_to(prior))])
    require_digest(prior / 'folds.json', manifest['prior_task0_folds_sha256'])
    stage, heads = task0.load_capture(prior, fold, 'train')
    images, people = task_membership(manifest, fold, 0)
    if set(stage.image_ids.tolist()) != images or set(stage.sample_ids.tolist()) != people:
        raise ValueError('Previous Task 0 capture does not match the eight-task exposure assignments')
    return stage, heads


def load_capture(out, fold, split, task=None, *, previous_task0=None):
    """Return stage and heads for TRAIN, or block, final stage, and all heads for evaluation."""
    out = Path(out)
    if split == 'train' and task == 0:
        return prior_train_capture(out, fold, previous_task0)
    if split == 'train' and not (task is not None and 1 <= task <= LAST):
        raise ValueError('Specify task for a TRAIN capture')
    if split != 'train':
        task = LAST
    path, sidecar = capture_paths(out, fold, split, task)
    meta = read(sidecar)
    identity = meta['identity']
    mode = identity['mode']
    branches, source = Path(identity['branch_path']), Path(identity['source_path'])
    seal = out / 'validation_seal.json' if split == 'test' else None
    current = capture_identity(out, branches, source, fold, split, task, mode,
                               seal, identity['batch'], identity['workers'])
    cols = lane_columns((task,) if split == 'train' else range(task + 1))
    if (identity != current or meta['classes'] != [list(c) for c in cols]
            or meta['view_order'] != list(VIEWS) or meta['cls_width'] != CLS_WIDTH):
        raise ValueError(f'Fold {fold} capture provenance differs from the locked protocol')
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as readout:
        names = ('image_ids', 'counts', 'roster_ids', 'roster_reliable', 'cls',
                 'sample_ids', 'targets', 'reliable', 'branch_logits', 'head_weight', 'head_bias')
        if set(readout.files) != set(names):
            raise ValueError('Unexpected frozen fold capture fields')
        images, counts, roster, masks, cls, ids, targets, reliable, logits, weight, bias = (
            readout[name] for name in names)
    n, m, width = len(roster), len(ids), sum(map(len, cols))
    lane_shape = () if split == 'train' else (len(cols),)
    if (images.tolist() != sorted(set(images.tolist())) or not len(images)
            or cls.shape != (n, *lane_shape, len(VIEWS), CLS_WIDTH) or cls.dtype != np.float32
            or counts.shape != (len(images),) or counts.dtype.kind not in 'iu' or (counts < 1).any()
            or counts.sum() != n or len(set(roster.tolist())) != n or len(set(ids.tolist())) != m
            or masks.shape != (n,) or masks.dtype != np.bool_ or reliable.shape != (m,) or reliable.dtype != np.bool_
            or targets.shape != (m, width) or targets.dtype != np.float32 or not np.isin(targets, [0, 1]).all()
            or logits.shape != (m, width, len(VIEWS)) or weight.shape != (len(VIEWS), width, CLS_WIDTH)
            or bias.shape != (len(VIEWS), width) or any(not np.isfinite(a).all() for a in (cls, logits, weight, bias))
            or (meta['images'], meta['scored_people'], meta['roster_people']) != (len(images), m, n)):
        raise ValueError('Invalid saved fold CLS or complete roster')
    np.testing.assert_array_equal([group_key(person, split) for person in roster], np.repeat(images, counts))
    if split == 'train':
        expected_images, expected_ids = task_membership(check_manifest(out, mode), fold, task)
        if set(images.tolist()) != expected_images or set(ids.tolist()) != expected_ids:
            raise ValueError('TRAIN saved capture changed the original fold')
    block = signed.Capture(cls, masks, images, roster, counts, dict(identity, capture_sha256=meta['sha256']))
    selected, stage = signed.select_stage(block, dict(sample_ids=ids, targets=targets, reliable=reliable,
                                                      branch_logits=logits), split, smoke=False)
    if not selected.all() or not np.array_equal(stage.image_ids, images):
        raise ValueError('Fold capture contains unscored originals or incomplete people')
    np.testing.assert_array_equal(cpu_readout(cls[stage.score_rows.numpy()], reliable, weight, bias, cols), logits)
    heads = torch.from_numpy(weight), torch.from_numpy(bias)
    if split == 'train':
        return stage, heads
    offsets = np.r_[0, np.cumsum([len(c) for c in cols])]
    native = tuple((heads[0][:, a:b], heads[1][:, a:b]) for a, b in zip(offsets[:-1], offsets[1:]))
    return block, stage, native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--fold', type=int, choices=range(FOLDS), required=True)
    parser.add_argument('--branches', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), required=True)
    parser.add_argument('--task', type=int, choices=range(1, LAST + 1))
    parser.add_argument('--validation-seal', type=Path)
    parser.add_argument('--batch-size', type=int, default=BATCH)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.task is not None and args.split != 'train':
        parser.error('--task is a TRAIN option; all evaluation lanes use the last checkpoint')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    set_seed(1, True)
    tasks = (LAST,) if args.split != 'train' else (
        range(1, LAST + 1) if args.task is None else (args.task,))
    for task in tasks:
        capture(args.out, args.branches, args.source, args.fold, args.split, task,
                args.mode, args.validation_seal, args.batch_size, args.workers)


if __name__ == '__main__':
    main()
