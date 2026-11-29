"""Observe the released Selector read at block ten, without changing branch outputs."""
import argparse
import math
import os
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np
import torch
from torch.utils.data import DataLoader

from multi_lane.track_a.final_patch_fusion import VIEWS, roster_mean
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import set_seed
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_fill_image_source import native_scores, assert_train_roles
from scripts.emotic.d9_image_gate_extract import OriginalImages, pack_images, keep_images
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths

CFG = read(Path('scripts/emotic/configs/d9_task_patch_20261128.json'))
OUT = Path('output/d9_attention_transfer/seed1')
OLD = Path('../multi-lane-main-d9-task-patch-speed-20261128/output/d9_task_patch_speed/seed1_20261128/formal')


def observe(block, destination):
    def wrapped(*args, **kwargs):
        if args[4] == 9:
            native = kwargs.get('selector_spatial_weights')
            if native is not None:
                result = block(*args, **kwargs)
                destination.update(native)
                return result
            kwargs['selector_spatial_weights'] = destination
        return block(*args, **kwargs)
    return wrapped


def summaries(spatial):
    if spatial.shape[-1] != 196 or not torch.isfinite(spatial).all():
        raise ValueError('Invalid Selector map')
    torch.testing.assert_close(spatial.sum(-1), torch.ones_like(spatial[..., 0]), rtol=0, atol=2e-6)
    top = spatial.topk(20, dim=-1).values.sum(-1)
    entropy = -(spatial * spatial.clamp_min(1e-30).log()).sum(-1) / math.log(196)
    return torch.stack((top, entropy), -1)


@torch.inference_mode()
def capture(name, split, task, smoke=False):
    if split == 'train' and name != 'equal90':
        raise ValueError('Fit only on held-out original images')
    if split == 'test' and not (OUT/'validation_seal.json').is_file():
        raise ValueError('Both validation sources must be locked')
    source = Path(CFG['sources'][name]['path'])
    native, _, digest, checkpoint = native_scores(source, Path(CFG['cache'])/name/'features', split, task)
    dest = OUT/('smoke' if smoke else 'attention')/name/split/f'task{task}.npz'
    identity = dict(source=name, split=split, task=task, smoke=smoke, checkpoint=checkpoint, native=digest,
                    code=sha256_file(Path(__file__)), batch=64, layer=10)
    if dest.with_suffix('.json').exists():
        old = read(dest.with_suffix('.json'))
        if old['identity'] != identity:
            raise ValueError('Incompatible saved attention')
        require_digest(dest, old['sha256'])
        return
    with np.load(native, allow_pickle=False) as z:
        data = OriginalImages(input_paths(), split, z['sample_ids'], z['reliable'], smoke)
    if split == 'train':
        assert_train_roles(source, data.names)
    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), 64), num_workers=2,
                        prefetch_factor=1, collate_fn=keep_images, worker_init_fn=single_thread_worker)
    model = load_evaluation_model(source, task).requires_grad_(False).eval()
    heads = [task] if split == 'train' else list(range(task+1))
    stats, names, counts, masks = [], [], [], []
    for batch_idx, groups in enumerate(loader):
        ids, full, people, faces, flags = zip(*groups)
        sizes = list(map(len, flags))
        owner = torch.repeat_interleave(torch.arange(len(ids)), torch.tensor(sizes))
        full, people, faces, mask = torch.stack(full), torch.cat(people), torch.cat(faces), torch.cat(flags)
        for start in range(0, len(mask), 64):
            rows = slice(start, start+64)
            pixels = dict(full=full[owner[rows]].cuda(), person=people[rows].cuda(), face=faces[rows].cuda())
            inputs = {**pixels, **{'evidence_'+v:x for v,x in pixels.items()}, 'evidence_face_reliable':mask[rows].cuda()}
            all_seen = split != 'train'
            verify = batch_idx == 0 and start == 0
            with torch.autocast('cuda'):
                if verify:
                    plain = model(inputs, all_seen=all_seen)['branches']
                reads = {v:{} for v in VIEWS}
                with ExitStack() as stack:
                    for v in VIEWS:
                        branch = model.branches[v]
                        stack.enter_context(patch.object(branch, '_lane_block', observe(branch._lane_block, reads[v])))
                    result = model(inputs, all_seen=all_seen)['branches']
                if verify:
                    for v in VIEWS:
                        torch.testing.assert_close(plain[v], result[v], rtol=0, atol=0)
            if any(set(reads[v]) != set(heads) for v in VIEWS):
                raise ValueError('Missing corresponding Task Forward')
            spatial = torch.stack([torch.stack([reads[v][h] for v in VIEWS], 1) for h in heads], 1)
            stats.append(summaries(spatial).cpu())
        names.extend(ids)
        counts.extend(sizes)
        masks.append(mask)
    if names != data.names:
        raise ValueError('Original image order differs')
    stats = torch.cat(stats)
    flags, counts = torch.cat(masks), torch.tensor(counts)
    values = torch.stack([torch.stack([roster_mean(stats[:, i, j].double(), counts, flags if j == 2 else None)
                                       for j in range(3)], 1) for i in range(len(heads))], 1).float()
    save_npz(dest, image_ids=np.array(names), counts=counts.numpy(), reliable_counts=np.add.reduceat(
        flags.numpy().astype(int), np.r_[0, counts.numpy().cumsum()[:-1]]), heads=np.array(heads), features=values.numpy())
    write_json(dest.with_suffix('.json'), dict(identity=identity, sha256=sha256_file(dest), logits_identical=True,
                                               images=len(names), roster_people=len(flags)))
    print(name, split, task, len(names), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', choices=('equal90','full'))
    parser.add_argument('split', choices=('train','val','test'))
    parser.add_argument('task', type=int, choices=range(8))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(2)
    set_seed(1, True)
    capture(args.source, args.split, args.task, args.smoke)
