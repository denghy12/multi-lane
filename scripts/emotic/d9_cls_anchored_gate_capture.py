"""Capture the complete original-image roster for the C-source anchored CLS gate."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_channel_capture import BATCH, CLS_WIDTH, TASK
from scripts.emotic.d9_cls_linear_capture import batch_features, read_native, smoke_mask, source_path
from scripts.emotic.d9_fill_image_source import assert_train_roles
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key
from scripts.emotic.d9_signed_flip_capture import compare_archive
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


OUT = Path('output/d9_cls_anchored_gate/seed1')
SOURCE = 'full'
PROBE = 'anchored_gate_cls'
FORMAL_COUNTS = {'train': (4817, 5353), 'val': (1642, 2285), 'test': (2446, 3142)}


@torch.inference_mode()
def capture(split, smoke=False):
    directory = OUT / ('smoke' if smoke else 'formal')
    seal = directory / 'validation_seal.json'
    if split == 'test' and not seal.is_file():
        raise ValueError('Lock anchored-gate Validation before extracting Test')

    source = source_path(SOURCE)
    native, identity = read_native(SOURCE, split)
    identity.update(smoke=smoke, probe=PROBE, batch=BATCH, code_sha256=sha256_file(Path(__file__)),
                    roles_sha256=sha256_file(source / 'train_image_roles.json'))
    if split == 'test':
        identity['validation_seal_sha256'] = sha256_file(seal)
    dest = directory / f'{split}.npz'
    sidecar = dest.with_suffix('.json')
    if sidecar.is_file():
        cached = read(sidecar)
        if cached['identity'] != identity:
            raise ValueError('Existing anchored-gate CLS capture provenance differs')
        require_digest(dest, cached['sha256'])
        return

    image_keys = np.asarray([group_key(person, split) for person in native['sample_ids']])
    if smoke:
        take = smoke_mask(native, image_keys, np.zeros(len(image_keys), dtype=np.bool_))
        scored = {key: rows[take] for key, rows in native.items()}
    else:
        scored = native
    data = OriginalImages(input_paths(), split, scored['sample_ids'], scored['reliable'], False)
    if data.scored_people != len(scored['sample_ids']) or (not smoke and
            (len(data.names), data.scored_people) != FORMAL_COUNTS[split]):
        raise ValueError('C-source Task 0 scored image cohort changed')
    if split == 'train':
        assert_train_roles(source, data.names)

    model = load_evaluation_model(source, TASK).requires_grad_(False).eval()
    cls, original = batch_features(model, data, split)
    roster_ids = np.asarray(data.sample_ids)
    counts = np.asarray([len(rows) for rows in data.rows], dtype=np.int64)
    reliable = np.asarray(data.face_reliable, dtype=np.bool_)
    rows = len(roster_ids)
    if (len(set(roster_ids)) != rows or rows != counts.sum() or np.any(counts < 1)
            or data.names != sorted(set(data.names))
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
