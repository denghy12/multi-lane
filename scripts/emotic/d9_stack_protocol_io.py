"""Capture native CLS rosters for sevenfold fusion."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import Stage
from scripts.emotic.d9_full_train_oof_eight_capture import capture_pixels, cpu_readout, fold_heads
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key
from scripts.emotic.d9_stack_protocol import SCHEDULES
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


def arm(fold):
    return 'full' if fold is None else f'fold{fold}'


def capture_path(out, split, task, fold=None):
    return Path(out) / 'capture' / arm(fold) / split / f'task{task}.npz'


def checked_manifest(out, protocol):
    manifest = read(Path(out) / 'folds.json')
    if (tuple(TASK_SIZES) != SCHEDULES[protocol] or tuple(manifest['task_sizes']) != tuple(TASK_SIZES)
            or manifest['n_folds'] != 7 or manifest['protocol'] != protocol or manifest['seed'] != 1 or manifest['mode'] not in ('smoke', 'formal')):
        raise ValueError(f'Mismatched partition or process schedule for {protocol}')
    return manifest


@lru_cache(maxsize=2)
def label_lookup(split, columns):
    from scipy.io import loadmat
    from multi_lane.continual_datasets.continual_datasets import EMOTIC
    # Only use the stateless annotation helpers. Do not open unrelated splits.
    reader = EMOTIC.__new__(EMOTIC)
    mat = loadmat(input_paths().data_root / 'CVPR17_Annotations.mat', squeeze_me=True,
                  struct_as_record=False, variable_names=[split])
    task_names = [CLASS_ORDER[c] for c in columns]
    vocabulary = set(CLASS_ORDER)
    rows = {}
    for item in reader._as_list(mat[split]):
        for i, person in enumerate(reader._as_list(item.person)):
            cats = set(reader._categories_from_person(person))
            if not cats:
                continue
            if not cats <= vocabulary:
                raise ValueError(f'Unknown EMOTIC annotation in {split}: {cats - vocabulary}')
            name = reader._sample_id(split, item.folder, item.filename, i)
            if name in rows:
                raise ValueError(f'Duplicate annotated person: {name}')
            rows[name] = (len(rows), np.asarray([c in cats for c in task_names], dtype=np.float32))
    return rows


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
    if args.protocol == 'b5legacy':
        from scripts.emotic.d9_k7_legacy_train import use_legacy_pixels
        assert cfg['input_normalization'] == 'none' and cfg['precision']=='fp16'
        use_legacy_pixels(data, input_paths(), False)
    np.testing.assert_array_equal(images, data.names)
    model = load_evaluation_model(root, task).requires_grad_(False).eval()
    if args.protocol == 'b5nocvc':
        from scripts.emotic.d9_k7_nocvc import check_native
        check_native(model)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--protocol', choices=SCHEDULES, required=True)
    parser.add_argument('--phase', choices=['train','val','test'], required=True)
    parser.add_argument('--fold', type=int, choices=range(7))
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    manifest = checked_manifest(args.out, args.protocol)
    set_seed(1, tf32=True)
    tasks = range(len(TASK_SIZES)) if args.phase == 'train' else [len(TASK_SIZES)-1]
    for task in tasks:
        capture(args, manifest, task)


if __name__ == '__main__':
    main()
