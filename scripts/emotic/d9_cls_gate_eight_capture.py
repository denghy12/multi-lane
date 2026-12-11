"""Capture frozen C-source Task CLS rosters for all eight EMOTIC stages."""

import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import TASK_SIZES, set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_attention_capture import CFG
from scripts.emotic.d9_cls_channel_capture import BATCH, CLS_WIDTH
from scripts.emotic.d9_cls_linear_capture import FIELDS, smoke_mask, source_path
from scripts.emotic.d9_fill_image_source import assert_train_roles, native_scores
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key, keep_images, pack_images
from scripts.emotic.d9_signed_flip_capture import compare_archive, model_inputs, stack_branches
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


OUT = Path('output/d9_cls_gate_eight/seed1')
SOURCE = 'full'
PROBE = 'anchored_gate_eight_cls'
LAST_TASK = len(TASK_SIZES) - 1
FORMAL_COUNTS = {('train', 0): (4817, 5353), ('val', LAST_TASK): (1705, 2397), ('test', LAST_TASK): (3682, 5368)}


def read_native(split, task):
    """Verify the original checkpoint and load signed class-ordered score rows."""
    source = source_path(SOURCE)
    path, metadata, native_sha, checkpoint_sha = native_scores(
        source, Path(CFG['cache']) / SOURCE / 'features', split, task)
    protocol = metadata['protocol']
    config_sha = sha256_file(source / 'config.json')
    roles_sha = sha256_file(source / 'train_image_roles.json')
    if (protocol['task'] != task or protocol['split'] != split or protocol['smoke']
            or protocol['config_sha256'] != config_sha):
        raise ValueError(f'Invalid frozen C-source native identity for {split}/{task}')
    latest_sizes = TASK_SIZES[:task + 1]
    if split == 'train':
        if protocol['roles_sha256'] != roles_sha or protocol['classes'] != list(task_indices(task)):
            raise ValueError(f'Original TRAIN roles or class order differ for task {task}')
        cohort_path = source / 'cohorts' / f'task{task}.json'
        require_digest(cohort_path, protocol['cohort_sha256'])
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in FIELDS}
        if split != 'train' and (tuple(archive['task_sizes']) != latest_sizes or tuple(archive['view_order']) != VIEWS):
            raise ValueError(f'Invalid evaluation task or view order for {split}/{task}')
    ids, targets, reliable, logits = (arrays[key] for key in FIELDS)
    people = len(ids)
    classes = TASK_SIZES[task] if split == 'train' else sum(latest_sizes)
    if (not people or ids.shape != (people,) or len(set(ids.tolist())) != people
            or reliable.shape != (people,) or reliable.dtype != np.bool_
            or targets.shape != (people, classes) or not np.isin(targets, (0, 1)).all()
            or logits.shape != (people, classes, len(VIEWS)) or logits.dtype != np.float32
            or not np.isfinite(logits).all()):
        raise ValueError(f'Invalid native score rows for {split}/{task}')
    if split == 'train':
        cohort = read(cohort_path)['fusion']
        people_sha = hashlib.sha256('\n'.join(ids.tolist()).encode()).hexdigest()
        if (people != cohort['people'] or people_sha != cohort['sample_id_sha256']
                or targets.sum(0).astype(int).tolist() != cohort['positives']
                or int(reliable.sum()) != cohort['reliable_face']):
            raise ValueError(f'Original TRAIN person cohort differs for task {task}')
    identity = dict(source=SOURCE, source_path=str(source), split=split, task=task,
                    checkpoint_sha256=checkpoint_sha, config_sha256=config_sha,
                    roles_sha256=roles_sha, native_sha256=native_sha)
    if split == 'train':
        identity['cohort_sha256'] = protocol['cohort_sha256']
    return arrays, identity


def tap_head_input(view, lane_count, recorded):
    def capture_input(module, args):
        if view in recorded or len(args) != 1:
            raise ValueError(f'Expected one input to the {view} classifier')
        (values,) = args
        if values.ndim != 3 or values.shape[1:] != (lane_count, CLS_WIDTH):
            raise ValueError(f'Unexpected {view} classifier input dimensions: {tuple(values.shape)}')
        recorded[view] = values.detach().float()
    return capture_input


def capture_batch(model, inputs, all_seen, lane_count, check_parity, branches_only=False):
    recorded = {}
    with torch.autocast('cuda'):
        if check_parity and not branches_only:
            reference = stack_branches(model(inputs, all_seen=all_seen))
        with ExitStack() as hooks:
            for view in VIEWS:
                head = model.branches[view].head
                handle = head.register_forward_pre_hook(tap_head_input(view, lane_count, recorded))
                hooks.callback(handle.remove)
            original = stack_branches(model(inputs, all_seen=all_seen, sample_branch_only=True, independent_branches=branches_only))
        if check_parity and branches_only:
            reread = {}
            for view in VIEWS:
                raw = model.branches[view].head(recorded[view])
                tasks = range(lane_count) if all_seen else (model.current_task_id,)
                reread[view] = torch.cat([raw[:, lane, list(task_indices(t))]
                                          for lane, t in enumerate(tasks)], dim=1)
            reference = stack_branches({'branches': reread})
        if check_parity:
            torch.testing.assert_close(original, reference, rtol=0, atol=0)
    if set(recorded) != set(VIEWS):
        raise ValueError('Missing a native classifier CLS')
    return torch.stack([recorded[view] for view in VIEWS], dim=2).cpu(), original.cpu()


def capture_features(model, data, split, task, *, branches_only=False):
    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), BATCH), num_workers=2,
                        prefetch_factor=1, collate_fn=keep_images, worker_init_fn=single_thread_worker)
    all_seen = split != 'train'
    lane_count = task + 1 if all_seen else 1
    names, tokens, scores = [], [], []
    for groups in loader:
        ids, full, person, face, masks = zip(*groups)
        owners = torch.repeat_interleave(torch.arange(len(ids)), torch.tensor([len(mask) for mask in masks]))
        full, person, face, masks = torch.stack(full), torch.cat(person), torch.cat(face), torch.cat(masks)
        for start in range(0, len(masks), BATCH):
            rows = slice(start, start + BATCH)
            pixels = dict(full=full[owners[rows]].cuda(), person=person[rows].cuda(), face=face[rows].cuda())
            inputs = model_inputs(pixels, masks[rows].cuda())
            cls, logits = capture_batch(model, inputs, all_seen, lane_count, not names and start == 0, branches_only)
            tokens.append(cls if all_seen else cls[:, 0])
            scores.append(logits)
        names.extend(ids)
    if not names or names != data.names:
        raise ValueError('The original-image roster order changed during CLS extraction')
    return torch.cat(tokens).numpy(), torch.cat(scores).numpy()


def destination(directory, split, task):
    return directory / 'train' / f'task{task}.npz' if split == 'train' else directory / f'{split}.npz'


@torch.inference_mode()
def capture(split, task, smoke=False):
    if not 0 <= task <= LAST_TASK or (split != 'train' and task != LAST_TASK):
        raise ValueError('Evaluation CLS must be captured with the final frozen checkpoint')
    directory = OUT / ('smoke' if smoke else 'formal')
    seal = directory / 'validation_seal.json'
    if split == 'test' and not seal.is_file():
        raise ValueError('Seal all eight Validation stages before extracting Test')

    native, identity = read_native(split, task)
    identity.update(smoke=smoke, probe=PROBE, batch=BATCH, code_sha256=sha256_file(Path(__file__)))
    if split == 'test':
        identity['validation_seal_sha256'] = sha256_file(seal)
    dest = destination(directory, split, task)
    sidecar = dest.with_suffix('.json')
    if sidecar.is_file():
        saved = read(sidecar)
        if saved['identity'] != identity:
            raise ValueError('Existing eight-stage CLS capture provenance differs')
        require_digest(dest, saved['sha256'])
        return

    image_keys = np.asarray([group_key(person, split) for person in native['sample_ids']])
    if smoke:
        take = smoke_mask(native, image_keys, np.zeros(len(image_keys), dtype=np.bool_))
        scored = {key: rows[take] for key, rows in native.items()}
    else:
        scored = native
    data = OriginalImages(input_paths(), split, scored['sample_ids'], scored['reliable'], False)
    expected = (len(data.names), data.scored_people)
    if (data.scored_people != len(scored['sample_ids'])
            or not smoke and expected != FORMAL_COUNTS.get((split, task), expected)):
        raise ValueError('The scored original-image cohort changed')
    if split == 'train':
        assert_train_roles(source_path(SOURCE), data.names)

    model = load_evaluation_model(source_path(SOURCE), task).requires_grad_(False).eval()
    cls, original = capture_features(model, data, split, task)
    roster_ids = np.asarray(data.sample_ids)
    counts = np.asarray([len(rows) for rows in data.rows], dtype=np.int64)
    reliable = np.asarray(data.face_reliable, dtype=np.bool_)
    rows = len(roster_ids)
    lane_axes = () if split == 'train' else (task + 1,)
    classes = scored['targets'].shape[1]
    if (len(set(roster_ids)) != rows or rows != counts.sum() or np.any(counts < 1)
            or data.names != sorted(set(data.names))
            or [group_key(person, split) for person in roster_ids] != np.repeat(data.names, counts).tolist()
            or reliable.shape != (rows,) or cls.shape != (rows, *lane_axes, len(VIEWS), CLS_WIDTH)
            or original.shape != (rows, classes, len(VIEWS))
            or cls.dtype != np.float32 or not np.isfinite(cls).all() or not np.isfinite(original).all()):
        raise ValueError('Invalid raw CLS or original-image roster alignment')
    np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1, atol=1e-5, rtol=0)
    matches = compare_archive(roster_ids, reliable, original, scored)
    save_npz(dest, image_ids=np.asarray(data.names), counts=counts, roster_ids=roster_ids,
             roster_reliable=reliable, cls=cls, **scored)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(dest), view_order=list(VIEWS),
                             cls_width=CLS_WIDTH, images=len(data.names), roster_people=rows,
                             scored_people=data.scored_people, first_batch_original_logits_identical=True,
                             original_vs_score_archive=matches))
    print(split, task, len(data.names), rows, data.scored_people, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('train', 'val', 'test'))
    parser.add_argument('--task', type=int, choices=range(LAST_TASK + 1))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.split != 'train' and args.task is not None:
        parser.error('--task selects a TRAIN extraction only')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    set_seed(1, True)
    tasks = range(LAST_TASK + 1) if args.split == 'train' and args.task is None else (
        LAST_TASK if args.task is None else args.task,)
    for task in tasks:
        capture(args.split, task, args.smoke)
