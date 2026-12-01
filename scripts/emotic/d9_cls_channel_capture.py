"""Capture the native pre-classifier Task 0 CLS of each EMOTIC view."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_attention_capture import CFG
from scripts.emotic.d9_box_attention_capture import scored_rows
from scripts.emotic.d9_fill_image_source import assert_train_roles, native_scores
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key, keep_images, pack_images
from scripts.emotic.d9_signed_flip_capture import compare_archive, model_inputs, stack_branches
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


OUT = Path('output/d9_cls_channel_fusion/seed1')
SOURCE = 'equal90'
PROBE = 'final_task_cls'
TASK = 0
BATCH = 64
CLS_WIDTH = 512


def save_head_input(view, recorded):
    def capture_input(module, args):
        if view in recorded or len(args) != 1:
            raise ValueError(f'Expected one CLS input for the {view} classifier')
        (features,) = args
        if features.ndim != 3 or features.shape[1:] != (1, CLS_WIDTH):
            raise ValueError(f'Unexpected Task 0 CLS shape for {view}: {tuple(features.shape)}')
        recorded[view] = features[:, 0].detach().float()

    return capture_input


def capture_batch(model, inputs, check_parity, all_seen):
    recorded = {}
    with torch.autocast('cuda'):
        if check_parity:
            reference = stack_branches(model(inputs, all_seen=all_seen))
        with ExitStack() as hooks:
            for view in VIEWS:
                handle = model.branches[view].head.register_forward_pre_hook(save_head_input(view, recorded))
                hooks.callback(handle.remove)
            original = stack_branches(model(inputs, sample_branch_only=True))
        if check_parity:
            torch.testing.assert_close(original, reference, atol=0, rtol=0)
    if set(recorded) != set(VIEWS):
        raise ValueError('Missing a native classifier CLS input')
    cls = torch.stack([recorded[view] for view in VIEWS], dim=1)
    return original.cpu(), cls.cpu()


@torch.inference_mode()
def capture(split, smoke=False):
    directory = OUT / ('smoke' if smoke else 'formal')
    seal = directory / 'validation_seal.json'
    if split == 'test' and not seal.is_file():
        raise ValueError('Lock Validation before extracting Test')
    source = Path(CFG['sources'][SOURCE]['path'])
    native, meta, native_sha, checkpoint_sha = native_scores(
        source, Path(CFG['cache']) / SOURCE / 'features', split, TASK)
    protocol = meta['protocol']
    config_sha = sha256_file(source / 'config.json')
    if (protocol['task'] != TASK or protocol['split'] != split or protocol['smoke']
            or protocol['config_sha256'] != config_sha):
        raise ValueError('Expected a signed Task 0 native archive under the original configuration')
    if split == 'train':
        if protocol['classes'] != list(task_indices(TASK)):
            raise ValueError('TRAIN class order changed')
        for key, rel_path in (('roles', 'train_image_roles.json'), ('cohort', f'cohorts/task{TASK}.json')):
            require_digest(source / rel_path, protocol[f'{key}_sha256'])

    dest = directory / f'{split}.npz'
    sidecar = dest.with_suffix('.json')
    identity = dict(source=SOURCE, source_path=str(source), split=split, task=TASK, smoke=smoke,
                    checkpoint_sha256=checkpoint_sha, config_sha256=config_sha, native_sha256=native_sha,
                    code_sha256=sha256_file(Path(__file__)), batch=BATCH, probe=PROBE)
    if split == 'test':
        identity['validation_seal_sha256'] = sha256_file(seal)
    if sidecar.is_file():
        previous = read(sidecar)
        if previous['identity'] != identity:
            raise ValueError('Existing CLS capture provenance differs')
        require_digest(dest, previous['sha256'])
        return

    with np.load(native, allow_pickle=False) as archive:
        data = OriginalImages(input_paths(), split, archive['sample_ids'], archive['reliable'], smoke)
        scored = scored_rows(archive, data, split, smoke, source)
    if split == 'train':
        assert_train_roles(source, data.names)

    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), BATCH), num_workers=2,
                        prefetch_factor=1, collate_fn=keep_images, worker_init_fn=single_thread_worker)
    model = load_evaluation_model(source, TASK).requires_grad_(False).eval()
    names, counts, flags, originals, tokens = [], [], [], [], []
    for groups in loader:
        ids, full, person, face, masks = zip(*groups)
        sizes = [len(mask) for mask in masks]
        owner = torch.repeat_interleave(torch.arange(len(ids)), torch.tensor(sizes))
        full, person, face = torch.stack(full), torch.cat(person), torch.cat(face)
        reliable = torch.cat(masks)
        for start in range(0, len(reliable), BATCH):
            rows = slice(start, start + BATCH)
            pixels = dict(full=full[owner[rows]].cuda(), person=person[rows].cuda(), face=face[rows].cuda())
            inputs = model_inputs(pixels, reliable[rows].cuda())
            original, cls = capture_batch(model, inputs, check_parity=not names and start == 0,
                                          all_seen=split != 'train')
            originals.append(original)
            tokens.append(cls)
        names.extend(ids)
        counts.extend(sizes)
        flags.append(reliable)

    if not names or names != data.names or names != sorted(set(names)):
        raise ValueError('Complete original-image order differs')
    roster_ids = np.asarray(data.sample_ids)
    counts = np.asarray(counts, dtype=np.int64)
    reliable = torch.cat(flags).numpy()
    original = torch.cat(originals).numpy()
    cls = torch.cat(tokens).numpy()
    if (len(set(roster_ids)) != len(roster_ids) or len(roster_ids) != counts.sum()
            or [group_key(person_id, split) for person_id in roster_ids] != np.repeat(names, counts).tolist()
            or not np.array_equal(reliable, data.face_reliable)
            or original.shape != (len(roster_ids), len(task_indices(TASK)), len(VIEWS))
            or cls.shape != (len(roster_ids), len(VIEWS), CLS_WIDTH)
            or not np.isfinite(original).all() or not np.isfinite(cls).all()):
        raise ValueError('Invalid frozen Task 0 CLS, logits, or complete roster alignment')
    norms = np.linalg.norm(cls, axis=-1)
    np.testing.assert_allclose(norms, np.ones_like(norms), rtol=0, atol=1e-5)
    matches = compare_archive(roster_ids, reliable, original, scored)
    save_npz(dest, image_ids=np.asarray(names), counts=counts, roster_ids=roster_ids,
             roster_reliable=reliable, cls=cls, **scored)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(dest), images=len(names),
                             roster_people=len(roster_ids), scored_people=len(scored['sample_ids']),
                             view_order=list(VIEWS), cls_width=CLS_WIDTH,
                             first_batch_original_logits_identical=True, original_vs_score_archive=matches))
    print(split, len(names), len(scored['sample_ids']), flush=True)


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
