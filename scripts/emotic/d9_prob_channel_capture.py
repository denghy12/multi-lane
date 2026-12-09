"""Run fresh Task 0 branches on complete original-image rosters, before any fusion."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import DataLoader

from multi_lane.continual_datasets.continual_datasets import EMOTIC
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import read, single_thread_worker
from multi_lane.track_a.runner import CLASS_ORDER, set_seed, task_indices
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key, keep_images, pack_images
from scripts.emotic.d9_signed_flip_capture import model_inputs
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths

TASK = 0
FORMAL_COUNTS = {'train': (4817, 5353), 'val': (1642, 2285), 'test': (2446, 3142)}


def read_label_rows(split, class_indices=None):
    if split not in FORMAL_COUNTS:
        raise ValueError(f'Unknown EMOTIC split: {split}')
    # The 26-class order is locked. Only open the requested split of the MAT
    # file; preserve EMOTIC's official per-person order and missing-label rule.
    mat = loadmat(input_paths().data_root / 'CVPR17_Annotations.mat', squeeze_me=True,
                  struct_as_record=False, variable_names=[split])
    task_names = [CLASS_ORDER[c] for c in (task_indices(TASK) if class_indices is None else class_indices)]
    vocabulary = set(CLASS_ORDER)
    rows = {}
    for item in EMOTIC._as_list(mat[split]):
        for i, person in enumerate(EMOTIC._as_list(item.person)):
            cats = set(EMOTIC._categories_from_person(person))
            if not cats:
                continue
            if not cats <= vocabulary:
                raise ValueError(f'Unknown EMOTIC annotation in {split}: {cats - vocabulary}')
            name = EMOTIC._sample_id(split, item.folder, item.filename, i)
            if name in rows:
                raise ValueError(f'Duplicate annotated person: {name}')
            rows[name] = (len(rows), np.asarray([c in cats for c in task_names], dtype=np.float32))
    return rows


def read_scored_targets(split):
    return {person: y for person, (_, y) in read_label_rows(split).items() if y.any()}


def get_model(branches):
    torch.set_num_threads(2)
    set_seed(1, False)
    cfg = read(Path(branches) / 'config.json')
    if cfg.get('branches_only') is not True or cfg['mode'] != 'sample_holdout':
        raise ValueError('Expected a fresh independently trained three-branch checkpoint')
    model = load_evaluation_model(branches, TASK).requires_grad_(False).eval()
    if len(model.gates) or next(model.branches['full'].head.parameters()).dtype != torch.float32:
        raise ValueError('Expected independent branches with native FP32 heads')
    return model


def head_parameters(model):
    cols = list(task_indices(TASK))
    return tuple(np.stack([getattr(model.branches[v].head, field).detach()[cols].cpu().numpy()
                           for v in VIEWS]) for field in ('weight', 'bias'))


@torch.inference_mode()
def compute_views(model, pixels, flags):
    tokens = {}

    def record_and_classify(name):
        def hook(head, args, original):
            values = args[0].float()
            if values.shape[1:] != (1, 512):
                raise ValueError(f'Invalid {name} single-lane classifier input')
            tokens[name] = values[:, 0]
            # Reuse the native trained classifier in FP32 to prevent FP16 logit
            # rounding from obscuring parity checks of the same 512 input values.
            with torch.autocast('cuda', enabled=False):
                return torch.nn.functional.linear(values, head.weight, head.bias)
        return hook

    with ExitStack() as hooks, torch.autocast('cuda', dtype=torch.float16):
        for view in VIEWS:
            handle = model.branches[view].head.register_forward_hook(record_and_classify(view))
            hooks.callback(handle.remove)
        out = model(model_inputs(pixels, flags), sample_branch_only=True, independent_branches=True)
    cls = torch.stack([tokens[v] for v in VIEWS], dim=1).cpu().numpy()
    logits = torch.stack([out['branches'][v] for v in VIEWS], dim=2).float().cpu().numpy()
    if not np.isfinite(cls).all() or not np.isfinite(logits).all():
        raise FloatingPointError('Nonfinite fresh branch forward')
    return cls, logits


def iter_model_originals(model, split, image_ids, batch_size, workers):
    required = 'all' if image_ids is None else tuple(image_ids)
    empty = np.asarray([], dtype=str)
    data = OriginalImages(input_paths(), split, empty, empty.astype(bool), False, original_ids=required)
    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), batch_size),
                        num_workers=workers, collate_fn=keep_images, worker_init_fn=single_thread_worker,
                        **({'prefetch_factor': 1} if workers else {}))
    cursor = 0
    for groups in loader:
        image_keys, full, person, face, flags = zip(*groups)
        counts = [len(m) for m in flags]
        owners = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
        full, person, face, flags = torch.stack(full), torch.cat(person), torch.cat(face), torch.cat(flags)
        pieces = []
        for start in range(0, len(flags), batch_size):
            rows = slice(start, start + batch_size)
            pixels = dict(full=full[owners[rows]].cuda(), person=person[rows].cuda(), face=face[rows].cuda())
            pieces.append(compute_views(model, pixels, flags[rows].cuda()))
        cls, scores = [np.concatenate(arrays) for arrays in zip(*pieces)]
        pos = 0
        for name, count in zip(image_keys, counts):
            ids = np.array(data.sample_ids[cursor:cursor+count])
            if any(group_key(p, split) != name for p in ids):
                raise ValueError('Raw original and visible people disagree')
            rows = slice(pos, pos + count)
            yield dict(image_id=name, sample_ids=ids, cls=cls[rows], reliability=flags[rows].numpy(),
                       raw_logits=scores[rows])
            cursor += count
            pos += count
    if cursor != len(data.sample_ids):
        raise ValueError('Incomplete raw inference roster')


def iter_live_originals(branches, split, image_ids=None, *, batch_size=32, workers=2):
    """Fresh raw pixels of all visible people per requested original; no label access."""
    model = get_model(Path(branches))
    yield from iter_model_originals(model, split, image_ids, batch_size, workers)


def capture(branches, split, output, batch_size, workers):
    branches, output = Path(branches), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = branches / 'compact_checkpoints/task0.pth'
    cfg = read(branches / 'config.json')
    if cfg.get('branches_only') is not True:
        raise ValueError('This capture requires fresh branch-only weights')
    identity = dict(source_path=str(branches), task=TASK, split=split, smoke=cfg['smoke'],
                    checkpoint_sha256=sha256_file(checkpoint), config_sha256=sha256_file(branches / 'config.json'),
                    roles_sha256=sha256_file(branches / 'train_image_roles.json'),
                    code_sha256=sha256_file(Path(__file__)), batch_size=batch_size)
    dest, sidecar = output / f'{split}.npz', output / f'{split}.json'
    if sidecar.exists():
        old = read(sidecar)
        if old['identity'] != identity or old['sha256'] != sha256_file(dest):
            raise ValueError(f'Conflicting {split} capture')
        return
    lookup = read_label_rows(split)
    scored = {p for p, (_, y) in lookup.items() if y.any()}
    keys = sorted({group_key(p, split) for p in scored})
    if (len(keys), len(scored)) != FORMAL_COUNTS[split]:
        raise ValueError(f'Unexpected official Task 0 cohort {split}: {len(keys)}, {len(scored)}')
    model = get_model(branches)
    weight, bias = head_parameters(model)
    out = list(iter_model_originals(model, split, keys, batch_size, workers))
    if keys != [row['image_id'] for row in out]:
        raise ValueError('Lost or reordered original')
    arrays = {field: np.concatenate([row[field] for row in out])
              for field in ('sample_ids', 'reliability', 'raw_logits', 'cls')}
    ids = arrays['sample_ids']
    prev = np.einsum('nvd,vcd->ncv', arrays['cls'].astype(np.float64), weight.astype(np.float64))
    np.testing.assert_allclose(prev + bias.T, arrays['raw_logits'], rtol=0, atol=1e-5)
    image_keys = np.asarray([group_key(p, split) for p in ids])
    rows = np.asarray([lookup.get(p, (-1,))[0] for p in ids], dtype=np.int64)
    labels = np.asarray([lookup[p][1] if p in lookup else np.zeros(5, dtype=np.float32) for p in ids])
    mask = np.isin(ids, list(scored))
    if len(np.unique(ids)) != len(ids) or mask.sum() != len(scored):
        raise ValueError('Missing or duplicate scored people')
    roles = read(branches / 'train_image_roles.json')
    seen = np.asarray([roles[key] == 'branch' for key in image_keys]) if split == 'train' else np.zeros(len(ids), bool)
    save_npz(dest, head_weight=weight, head_bias=bias, image_ids=image_keys, row_ids=rows,
             targets=labels, score_mask=mask, branch_seen=seen, **arrays)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(dest), view_order=list(VIEWS),
                             images=len(keys), roster_people=len(ids), scored_people=int(mask.sum()),
                             raw_native_head_replay_max_abs=float(np.abs(prev + bias.T - arrays['raw_logits']).max())))
    print(f'{split}: {len(keys)} originals, {len(ids)} visible people, {mask.sum()} scored', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--branches', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--splits', nargs='+', choices=tuple(FORMAL_COUNTS), default=['train', 'val'])
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    for split in args.splits:
        capture(args.branches, split, args.output, args.batch_size, args.workers)
