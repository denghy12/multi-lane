"""Capture original and horizontal-flip Task 0 logits for complete EMOTIC rosters."""

import argparse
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
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


OUT = Path('output/d9_signed_flip_gain/seed1')
SOURCE = 'equal90'
PROBE = 'synchronized_horizontal_flip'
TASK = 0
BATCH = 64


def model_inputs(pixels, reliable):
    """Use the same crop for a view and for the evidence it sends."""
    return {**pixels, **{f'evidence_{view}': pixels[view] for view in VIEWS},
            'evidence_face_reliable': reliable}


def stack_branches(output):
    return torch.stack([output['branches'][view].float() for view in VIEWS], dim=-1)


def compare_archive(roster_ids, reliable, original, scored):
    """Check scored persons' alignment and record archive replay deltas by view."""
    positions = {person: row for row, person in enumerate(roster_ids)}
    rows = np.array([positions[person] for person in scored['sample_ids']], dtype=np.int64)
    np.testing.assert_array_equal(reliable[rows], scored['reliable'])
    error = np.abs(original[rows] - scored['branch_logits'])
    matches = {}
    for column, view in enumerate(VIEWS):
        values = error[scored['reliable'], :, column] if view == 'face' else error[..., column]
        matches[view] = dict(max_abs=float(values.max(initial=0)),
                             mean_abs=float(values.mean()) if values.size else None,
                             nonzero=int(np.count_nonzero(values)), entries=int(values.size))
    return matches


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
            raise ValueError('Existing flip capture provenance differs')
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
    names, counts, flags, originals, flips = [], [], [], [], []
    for groups in loader:
        ids, full, person, face, masks = zip(*groups)
        sizes = [len(mask) for mask in masks]
        owner = torch.repeat_interleave(torch.arange(len(ids)), torch.tensor(sizes))
        full, person, face = torch.stack(full), torch.cat(person), torch.cat(face)
        reliable = torch.cat(masks)
        for start in range(0, len(reliable), BATCH):
            rows = slice(start, start + BATCH)
            pixels = dict(full=full[owner[rows]].cuda(), person=person[rows].cuda(), face=face[rows].cuda())
            valid = reliable[rows].cuda()
            inputs = model_inputs(pixels, valid)
            with torch.autocast('cuda'):
                original = stack_branches(model(inputs, sample_branch_only=True))
                mirrored = model_inputs({view: crop.flip((-1,)) for view, crop in pixels.items()}, valid)
                flipped = stack_branches(model(mirrored, sample_branch_only=True))
                if not names and start == 0:
                    reference = stack_branches(model(inputs, all_seen=split != 'train'))
                    torch.testing.assert_close(original, reference, atol=0, rtol=0)
            originals.append(original.cpu())
            flips.append(flipped.cpu())
        names.extend(ids)
        counts.extend(sizes)
        flags.append(reliable)

    if not names or names != data.names or names != sorted(set(names)):
        raise ValueError('Complete original-image order differs')
    roster_ids = np.asarray(data.sample_ids)
    counts = np.asarray(counts, dtype=np.int64)
    reliable = torch.cat(flags).numpy()
    original = torch.cat(originals).numpy()
    flipped = torch.cat(flips).numpy()
    shape = (len(roster_ids), len(task_indices(TASK)), len(VIEWS))
    if (len(set(roster_ids)) != len(roster_ids) or len(roster_ids) != counts.sum()
            or [group_key(person_id, split) for person_id in roster_ids] != np.repeat(names, counts).tolist()
            or not np.array_equal(reliable, data.face_reliable)
            or original.shape != shape or flipped.shape != shape
            or not np.isfinite(original).all() or not np.isfinite(flipped).all()):
        raise ValueError('Invalid frozen Task 0 logits or complete roster alignment')
    matches = compare_archive(roster_ids, reliable, original, scored)
    save_npz(dest, image_ids=np.asarray(names), counts=counts, roster_ids=roster_ids,
             roster_reliable=reliable, roster_logits=original, flip_logits=flipped, **scored)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(dest), images=len(names),
                             roster_people=len(roster_ids), scored_people=len(scored['sample_ids']),
                             view_order=list(VIEWS), first_batch_original_logits_identical=True,
                             original_vs_score_archive=matches))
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
