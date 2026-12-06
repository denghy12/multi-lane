"""Capture native CLS rosters and fit the per-emotion TRAIN-only text teacher."""
import argparse
from functools import lru_cache
import os
from pathlib import Path
import hashlib

import numpy as np
import torch
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import Stage
from scripts.emotic.d9_cocoer_eight import BRANCHES as ROLE_SOURCE, CLIP
from scripts.emotic.d9_cocoer_targets import _cosines, _features
from scripts.emotic.d9_full_train_oof_eight_capture import capture_pixels, cpu_readout, fold_heads
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key
from scripts.emotic.d9_prob_channel_capture import read_label_rows
from scripts.emotic.d9_prob_channel_policy import _calibrate, _label_logits
from scripts.emotic.d9_stack_protocol import SCHEDULES
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


def arm(fold):
    return 'full' if fold is None else f'fold{fold}'


def capture_path(out, split, task, fold=None):
    return Path(out) / 'capture' / arm(fold) / split / f'task{task}.npz'


def teacher_path(out, task):
    return Path(out) / 'teacher' / f'task{task}.json'


def checked_manifest(out, protocol):
    manifest = read(Path(out) / 'folds.json')
    if (tuple(TASK_SIZES) != SCHEDULES[protocol] or tuple(manifest['task_sizes']) != tuple(TASK_SIZES)
            or manifest['seed'] != 1 or manifest['mode'] not in ('smoke', 'formal')):
        raise ValueError(f'Mismatched partition or process schedule for {protocol}')
    return manifest


def named_hash(names):
    return hashlib.sha256('\n'.join(map(str, names)).encode()).hexdigest()


@lru_cache(maxsize=2)
def label_lookup(split, columns):
    return read_label_rows(split, columns)


def cohort(manifest, split, task, fold):
    columns = task_indices(task) if split == 'train' else tuple(range(len(CLASS_ORDER)))
    lookup = label_lookup(split, columns)
    if split == 'train':
        spec = (manifest['tasks'][str(task)] if fold is None
                else manifest['folds'][fold]['task_holdouts'][str(task)])
        expected = set(spec['all_score_ids' if fold is None else 'holdout_score_ids'])
        image_keys = set(spec['all_image_ids' if fold is None else 'holdout_images'])
        if not expected or not expected <= lookup.keys():
            raise ValueError('Unknown or empty TRAIN person cohort')
        ids = [person for person in lookup if person in expected]
    else:
        if fold is not None:
            raise ValueError('Evaluation uses the full-TRAIN endpoint')
        ids = list(lookup)
        image_keys = {group_key(person, split) for person in ids}
        if manifest['mode'] == 'smoke':
            # Preserve complete image rosters and the same selection across all heads.
            keys = sorted(image_keys)
            image_keys = {keys[i] for i in np.linspace(0, len(keys)-1, min(100, len(keys)), dtype=int)}
            ids = [person for person in ids if group_key(person, split) in image_keys]
    if {group_key(person, split) for person in ids} != image_keys:
        raise ValueError('Original-image roles differ from actual scoring IDs')
    labels = np.stack([lookup[p][1] for p in ids])
    if not labels.any(axis=1).all():
        raise ValueError('Current scoring people must have an eligible annotation')
    return np.asarray(ids), labels, sorted(image_keys)


def load_capture(out, protocol, split, task, fold=None):
    path = capture_path(out, split, task, fold)
    meta = read(path.with_suffix('.json'))
    identity = meta['identity']
    if (identity['protocol'] != protocol or identity['split'] != split or identity['fold'] != fold
            or meta['task'] != task or meta['class_indices'] != list(task_indices(task))
            or meta['view_order'] != list(VIEWS)):
        raise ValueError(f'Mismatched CLS capture: {path}')
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    images, counts = data['image_ids'], data['counts']
    roster, scored = data['roster_ids'], data['sample_ids']
    positions = {p: i for i, p in enumerate(roster)}
    owners = torch.from_numpy(np.repeat(np.arange(len(images)), counts))
    rows = torch.tensor([positions[p] for p in scored], dtype=torch.long)
    face = torch.from_numpy(data['roster_reliable'])
    if (len(positions) != len(roster) or len(np.unique(scored)) != len(scored)
            or len(owners) != len(roster) or not len(rows) or len(rows) != len(data['targets'])):
        raise ValueError('Invalid captured roster')
    stage = Stage(torch.from_numpy(data['cls']), face, owners, rows, torch.from_numpy(data['targets']),
                  face[rows], owners[rows], torch.from_numpy(data['branch_logits']), images, scored,
                  roster, counts, dict(identity, task=task, capture_sha256=meta['sha256']))
    return stage, (torch.from_numpy(data['head_weight']), torch.from_numpy(data['head_bias']))


@torch.inference_mode()
def capture(args, manifest, task):
    out, split, fold = args.out, args.phase, args.fold
    root = out / 'branches' / arm(fold)
    cfg = read(root / 'config.json')
    if (not cfg.get('branches_only') or cfg['tasks'] != len(TASK_SIZES) or cfg['seed'] != 1
            or cfg['smoke'] != (manifest['mode'] == 'smoke')):
        raise ValueError('Incompatible branch configuration')
    seal = out / 'validation_seal.json'
    lanes = (task,) if split == 'train' else tuple(range(len(TASK_SIZES)))
    paths = [capture_path(out, split, lane, fold) for lane in lanes]
    identity = dict(protocol=args.protocol, split=split, fold=fold, checkpoint_task=task,
                    checkpoint_sha256=sha256_file(root/'compact_checkpoints'/f'task{task}.pth'),
                    config_sha256=sha256_file(root/'config.json'), folds_sha256=sha256_file(out/'folds.json'),
                    roles_sha256=sha256_file(root/'train_image_roles.json'), smoke=cfg['smoke'],
                    file_sha256=sha256_file(Path(__file__)), batch_size=args.batch_size,
                    val_seal_sha256=sha256_file(seal) if split == 'test' else None)
    complete = []
    for lane, path in zip(lanes, paths):
        if path.with_suffix('.json').exists():
            saved = read(path.with_suffix('.json'))
            if saved['identity'] != identity or saved['task'] != lane:
                raise ValueError(f'Capture inputs changed: {path}')
            require_digest(path, saved['sha256'])
            complete.append(lane)
    if len(complete) == len(lanes):
        return
    if split != 'test' and seal.exists():
        raise ValueError('Cannot modify TRAIN or Validation after the Validation lock')
    ids, targets, images = cohort(manifest, split, task, fold)
    if split == 'train':
        roles = read(root/'train_image_roles.json')
        expected_role = 'branch' if fold is None else 'fusion'
        if fold is not None and {im for im, role in roles.items() if role == 'fusion'} != set(
                manifest['folds'][fold]['holdout_images']):
            raise ValueError('Branch image roles do not reproduce the locked fold')
        if any(roles[im] != expected_role for im in images):
            raise ValueError('Capture would violate branch exposure condition')
    empty = np.empty(0, dtype=str)
    data = OriginalImages(input_paths(), split, empty, empty.astype(bool), False, original_ids=images)
    np.testing.assert_array_equal(images, data.names)
    model = load_evaluation_model(root, task).requires_grad_(False).eval()
    cols = tuple(task_indices(lane) for lane in lanes)
    weight, bias = (v.numpy() for v in fold_heads(model, cols))
    features, logits = capture_pixels(model, data, cols, split != 'train', args.batch_size, args.workers)
    if split == 'train':
        features = features[:, None]
    owners = {p: i for i,p in enumerate(data.sample_ids)}
    score_rows = np.asarray([owners[p] for p in ids])
    reliable = np.asarray(data.face_reliable, dtype=np.bool_)
    counts = np.asarray([len(rows) for rows in data.rows], dtype=np.int64)
    np.testing.assert_allclose(np.linalg.norm(features, axis=-1), 1., rtol=0, atol=1e-5)
    offsets = np.r_[0, np.cumsum([len(c) for c in cols])]
    for i, (lane, path) in enumerate(zip(lanes, paths)):
        if lane in complete:
            continue
        col = slice(offsets[i], offsets[i+1])
        cls = features[:, i]
        w,b = weight[:, col], bias[:, col]
        z = cpu_readout(cls[score_rows], reliable[score_rows], w, b, (cols[i],))
        native = logits[score_rows, col, :].copy()
        native[~reliable[score_rows], :, 2] = 0.
        np.testing.assert_allclose(native, z, atol=1e-5, rtol=0)
        save_npz(path, cls=cls, head_weight=w, head_bias=b, branch_logits=z,
                 sample_ids=ids, targets=targets, counts=counts, roster_ids=np.asarray(data.sample_ids),
                 image_ids=np.asarray(images), roster_reliable=reliable)
        write_json(path.with_suffix('.json'), dict(identity=identity, task=lane, view_order=list(VIEWS),
                   class_indices=list(cols[i]), images=len(images), people=len(ids), visible=len(owners),
                   native_max_abs=float(np.max(np.abs(native-z))), sha256=sha256_file(path)))
        print('capture', arm(fold), split, lane, len(images), len(ids), flush=True)


def fit_teacher(out, protocol, task):
    stage, _ = load_capture(out, protocol, 'train', task)
    rolefile = ROLE_SOURCE / 'train_image_roles.json'
    require_digest(rolefile, read(ROLE_SOURCE/'config.json')['equal_updates']['roles_sha256'])
    roles = read(rolefile)
    held_images = np.array([roles[im] == 'fusion' for im in stage.image_ids])
    source = 'archived_10pct_train_roles'
    if stage.identity['smoke'] and not held_images.any():
        # A tiny smoke sample can miss the independent 10% calibration cohort.
        fold = read(out/'folds.json')['folds'][0]['holdout_images']
        held_images = np.isin(stage.image_ids, fold)
        source = 'smoke_fold0'
    if not held_images.any() or (not stage.identity['smoke'] and held_images.sum() > (~held_images).sum()):
        raise ValueError('Invalid native task teacher calibration cohort')
    # Formal one-to-one matching retains all images in the smaller (held) role.
    # The assignment of partners on the other side has no input to the calibrator.
    rows = held_images[stage.inverse.numpy()]
    people = stage.sample_ids[rows]
    reliable = stage.reliable.numpy()[rows]
    labels = stage.targets.numpy()[rows]
    path = teacher_path(out, task)
    identity = dict(protocol=protocol, task=task, columns=list(task_indices(task)), source=source,
                    capture_sha256=stage.identity['capture_sha256'], roles_sha256=sha256_file(rolefile),
                    train_clip_sha256=read(CLIP/'train_clip.json')['sha256'], images=int(held_images.sum()),
                    people=len(people), sample_id_sha256=named_hash(people))
    if path.exists():
        if read(path)['identity'] != identity:
            raise ValueError('Existing text teacher fit changed')
        return
    if (out/'validation_seal.json').exists():
        raise ValueError('Cannot fit teachers after the Validation lock')
    cos, _ = _cosines(CLIP, 'train', people, reliable, task)
    fill = cos[reliable,:,2].mean(axis=0) if reliable.any() else np.zeros(labels.shape[1])
    models = _calibrate(_features(cos, reliable, fill), labels)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(identity=identity, models=models, face_fill=fill.tolist(),
                          labels=[CLASS_ORDER[k] for k in task_indices(task)]))
    print('teacher', task, len(people), int(held_images.sum()), flush=True)


def teacher_probabilities(out, protocol, split, task, ids, reliable):
    if split not in ('val','test'):
        raise ValueError('Expected Val or Test inference')
    info = read(teacher_path(out, task))
    if (info['identity']['protocol'] != protocol or info['identity']['task'] != task
            or info['labels'] != [CLASS_ORDER[k] for k in task_indices(task)]
            or info['identity']['columns'] != list(task_indices(task))):
        raise ValueError('Wrong text teacher for current task')
    reliable = np.asarray(reliable, dtype=bool)
    cos, _ = _cosines(CLIP, split, ids, reliable, task)
    return expit(_label_logits(info['models'], _features(cos, reliable, info['face_fill'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('train', 'teacher', 'val', 'test'))
    parser.add_argument('--protocol', required=True, choices=SCHEDULES)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fold', type=int, choices=range(5))
    parser.add_argument('--task', type=int)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    if args.fold is not None and args.phase != 'train':
        parser.error('Only TRAIN captures support fold models')
    if args.task is not None and (args.phase not in ('teacher', 'train') or not 0 <= args.task < len(TASK_SIZES)):
        parser.error('Expected a current task for TRAIN captures or teacher fitting')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    set_seed(1, True)
    manifest = checked_manifest(args.out, args.protocol)
    if args.phase in ('val', 'test'):
        capture(args, manifest, len(TASK_SIZES) - 1)
    else:
        tasks = range(len(TASK_SIZES)) if args.task is None else (args.task,)
        for task in tasks:
            if args.phase == 'teacher':
                fit_teacher(args.out, args.protocol, task)
            else:
                capture(args, manifest, task)


if __name__ == '__main__':
    main()
