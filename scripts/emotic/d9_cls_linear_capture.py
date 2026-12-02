"""Extract native Task 0 classifier inputs for the matched low-capacity CLS experiment."""

import argparse
import hashlib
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
from scripts.emotic.d9_cls_channel_capture import BATCH, CLS_WIDTH, TASK, capture_batch
from scripts.emotic.d9_fill_image_source import native_scores
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key, keep_images, pack_images
from scripts.emotic.d9_signed_flip_capture import compare_archive, model_inputs
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


OUT = Path('output/d9_cls_linear_data/seed1')
PROBE = 'final_task_cls'
FIELDS = ('sample_ids', 'targets', 'reliable', 'branch_logits')


def source_path(name):
    return Path(CFG['sources'][name]['path'])


def read_native(name, split):
    source = source_path(name)
    native, metadata, native_sha, checkpoint_sha = native_scores(
        source, Path(CFG['cache']) / name / 'features', split, TASK)
    protocol = metadata['protocol']
    config_sha = sha256_file(source / 'config.json')
    if (protocol['task'] != TASK or protocol['split'] != split or protocol['smoke']
            or protocol['config_sha256'] != config_sha):
        raise ValueError(f'Invalid Task 0 native score identity for {name}/{split}')
    if split == 'train':
        if protocol['classes'] != list(task_indices(TASK)):
            raise ValueError(f'Unexpected TRAIN class order for {name}')
        for key, rel_path in (('roles', 'train_image_roles.json'), ('cohort', f'cohorts/task{TASK}.json')):
            require_digest(source / rel_path, protocol[f'{key}_sha256'])

    with np.load(native, allow_pickle=False) as archive:
        data = {key: archive[key] for key in FIELDS}
        ids, labels, reliable, scores = (data[key] for key in FIELDS)
        people, classes = len(ids), len(task_indices(TASK))
        score_dtype = np.float16 if name == 'equal90' and split == 'train' else np.float32
        if (ids.shape != (people,) or len(set(ids.tolist())) != people
                or labels.shape != (people, classes) or not np.isin(labels, (0, 1)).all()
                or reliable.shape != (people,) or reliable.dtype != np.bool_
                or scores.shape != (people, classes, len(VIEWS)) or scores.dtype != score_dtype
                or not np.isfinite(scores).all()):
            raise ValueError(f'Invalid native Task 0 people or scores for {name}/{split}')
        if split != 'train' and (tuple(archive['view_order']) != VIEWS or tuple(archive['task_sizes']) != (classes,)):
            raise ValueError(f'Unexpected evaluation head or view order for {name}/{split}')

    if split == 'train':
        cohort = read(source / 'cohorts' / f'task{TASK}.json')['fusion']
        ids_sha = hashlib.sha256('\n'.join(ids.tolist()).encode()).hexdigest()
        if (people != cohort['people'] or ids_sha != cohort['sample_id_sha256']
                or labels.sum(0).astype(int).tolist() != cohort['positives']
                or int(reliable.sum()) != cohort['reliable_face']):
            raise ValueError(f'Unexpected TRAIN fusion cohort for {name}')
    identity = dict(source=name, source_path=str(source), split=split, task=TASK,
                    checkpoint_sha256=checkpoint_sha, config_sha256=config_sha, native_sha256=native_sha)
    if split == 'train':
        identity.update(roles_sha256=protocol['roles_sha256'], cohort_sha256=protocol['cohort_sha256'])
    return data, identity


def train_roles(full, held):
    ids = full['sample_ids']
    keys = [group_key(person, 'train') for person in ids]
    equal_roles = read(source_path('equal90') / 'train_image_roles.json')
    full_roles = read(source_path('full') / 'train_image_roles.json')
    if any(equal_roles.get(key) not in ('branch', 'fusion') or full_roles.get(key) != 'both' for key in keys):
        raise ValueError('TRAIN image roles differ from the matched stage-one protocol')
    seen_equal = np.array([equal_roles[key] == 'branch' for key in keys], dtype=np.bool_)
    if set(ids[~seen_equal].tolist()) != set(held['sample_ids'].tolist()):
        raise ValueError('The full cohort filtered by original image does not exactly reproduce the held-out people')
    positions = {person: row for row, person in enumerate(ids)}
    held_rows = np.asarray([positions[person] for person in held['sample_ids']], dtype=np.int64)
    for key in ('sample_ids', 'targets', 'reliable'):
        np.testing.assert_array_equal(full[key][held_rows], held[key])
    return seen_equal


def smoke_mask(scored, image_keys, equal_seen):
    """Deterministically include both TRAIN roles and positive examples for each class."""
    names = set()
    for exposure in np.unique(equal_seen):
        for face in (False, True):
            group = (equal_seen == exposure) & (scored['reliable'] == face)
            names.update(np.unique(image_keys[group])[:4])
            for positive in scored['targets'].T:
                names.update(np.unique(image_keys[group & (positive == 1)])[:4])
    return np.isin(image_keys, sorted(names))


def batch_features(model, data, split):
    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), BATCH), num_workers=2,
                        prefetch_factor=1, collate_fn=keep_images, worker_init_fn=single_thread_worker)
    names, tokens, logits = [], [], []
    for groups in loader:
        ids, full, person, face, masks = zip(*groups)
        owners = torch.repeat_interleave(torch.arange(len(ids)), torch.tensor([len(mask) for mask in masks]))
        full, person, face, masks = torch.stack(full), torch.cat(person), torch.cat(face), torch.cat(masks)
        for start in range(0, len(masks), BATCH):
            rows = slice(start, start + BATCH)
            pixels = dict(full=full[owners[rows]].cuda(), person=person[rows].cuda(), face=face[rows].cuda())
            scores, cls = capture_batch(model, model_inputs(pixels, masks[rows].cuda()),
                                        check_parity=not names and start == 0, all_seen=split != 'train')
            tokens.append(cls)
            logits.append(scores)
        names.extend(ids)
    if not names or names != data.names:
        raise ValueError('Complete ordered original-image coverage changed')
    return torch.cat(tokens).numpy(), torch.cat(logits).numpy()


@torch.inference_mode()
def capture(name, split, smoke=False):
    directory = OUT / ('smoke' if smoke else 'formal')
    seal = directory / 'validation_seal.json'
    if split == 'test' and not seal.is_file():
        raise ValueError('Lock Validation for all nine arms before extracting Test')

    native, identity = read_native(name, split)
    identity.update(smoke=smoke, code_sha256=sha256_file(Path(__file__)), batch=BATCH, probe=PROBE)
    other, other_id = read_native('full' if name == 'equal90' else 'equal90', split)
    if split == 'train':
        full, held = (other, native) if name == 'equal90' else (native, other)
        equal_seen = train_roles(full, held)
        exposure = equal_seen if name == 'equal90' else np.ones_like(equal_seen)
        roster = full
        identity['roster_native_sha256'] = (other_id if name == 'equal90' else identity)['native_sha256']
        identity['held_native_sha256'] = (identity if name == 'equal90' else other_id)['native_sha256']
    else:
        for key in ('sample_ids', 'targets', 'reliable'):
            np.testing.assert_array_equal(native[key], other[key])
        roster = native
        equal_seen = exposure = np.zeros(len(roster['sample_ids']), dtype=np.bool_)
        identity['roster_native_sha256'] = identity['native_sha256']
        identity['peer_native_sha256'] = other_id['native_sha256']
    if split == 'test':
        identity['validation_seal_sha256'] = sha256_file(seal)

    dest = directory / name / f'{split}.npz'
    sidecar = dest.with_suffix('.json')
    if sidecar.is_file():
        previous = read(sidecar)
        if previous['identity'] != identity:
            raise ValueError('Existing CLS archive provenance differs')
        require_digest(dest, previous['sha256'])
        return

    image_keys = np.asarray([group_key(person, split) for person in roster['sample_ids']])
    take = smoke_mask(roster, image_keys, equal_seen) if smoke else np.ones_like(exposure)
    scored = {key: values[take] for key, values in roster.items()}
    selected_people = set(scored['sample_ids'].tolist())
    data = OriginalImages(input_paths(), split, scored['sample_ids'], scored['reliable'], False)
    data.rows = [[row for row in rows if data.sample_ids[row] in selected_people] for rows in data.rows]
    positions = {data.sample_ids[row]: i for i, row in enumerate(row for rows in data.rows for row in rows)}
    if positions.keys() != selected_people or not all(data.rows) or data.names != np.unique(image_keys[take]).tolist():
        raise ValueError('Capture roster and native scored people differ')

    model = load_evaluation_model(source_path(name), TASK).requires_grad_(False).eval()
    cls, logits = batch_features(model, data, split)
    rows = np.asarray([positions[person] for person in scored['sample_ids']], dtype=np.int64)
    cls, logits = cls[rows], logits[rows]
    people = len(rows)
    if (cls.shape != (people, len(VIEWS), CLS_WIDTH) or logits.shape != (people, len(task_indices(TASK)), len(VIEWS))
            or not np.isfinite(cls).all() or not np.isfinite(logits).all()):
        raise ValueError('Invalid archived or reforwarded CLS/branch shape')
    norms = np.linalg.norm(cls, axis=-1)
    np.testing.assert_allclose(norms, np.ones_like(norms), rtol=0, atol=1e-5)
    native_take = np.isin(native['sample_ids'], scored['sample_ids'])
    matches = compare_archive(scored['sample_ids'], scored['reliable'], logits,
                              {key: values[native_take] for key, values in native.items()})
    if split == 'train':
        scored['branch_logits'] = logits
    save_npz(dest, image_ids=np.asarray(data.names), cls=cls, exposure=exposure[take], **scored)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(dest), images=len(data.names),
                             scored_people=people, exposed_people=int(exposure[take].sum()),
                             view_order=list(VIEWS), cls_width=CLS_WIDTH, first_batch_original_logits_identical=True,
                             original_vs_score_archive=matches))
    print(name, split, len(data.names), people, int(exposure[take].sum()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=('equal90', 'full'))
    parser.add_argument('split', choices=('train', 'val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    set_seed(1, True)
    capture(args.source, args.split, args.smoke)
