"""Encode each original, target-person crop and reliable-face crop with frozen OpenAI CLIP."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from multi_lane.track_a import openai_clip_model
from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256, sha256_file
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import CLASS_ORDER, CLIP_IMAGE_MEAN, CLIP_IMAGE_STD, TASK_SIZES, set_seed
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key, keep_images, pack_images
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_r1_frozen_cross_view import input_paths


BATCH = 64
WORKERS = 2
PROMPTS = tuple(f'This photo shows {label.lower()} emotion.' for label in CLASS_ORDER)
TASK0_PARENT = Path('../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1')


def merge_masks(people, ids, masks):
    if masks.shape != ids.shape or masks.dtype != np.bool_ or len(set(ids.tolist())) != len(ids):
        raise ValueError('Invalid or duplicate person IDs/availability in capture')
    for person, available in zip(ids.tolist(), masks.tolist()):
        if people.setdefault(person, available) != available:
            raise ValueError(f'Conflicting face availability for {person}')


def read_rosters(source, split, mode, task0_source):
    tasks = range(len(TASK_SIZES)) if split == 'train' else [len(TASK_SIZES)-1]
    scored, roster, sources = {}, {}, {}
    for task in tasks:
        path = source / f'{split}.npz'
        if split == 'train':
            path = task0_source if task == 0 else source / 'train' / f'task{task}.npz'
        meta = read(path.with_suffix('.json'))
        identity = meta['identity']
        if (identity['source'] != 'full' or identity['split'] != split or identity['task'] != task
                or identity['smoke'] != (mode == 'smoke') or tuple(meta['view_order']) != tuple(VIEWS)):
            raise ValueError(f'Unexpected CLS source identity: {path}')
        require_digest(path, meta['sha256'])
        sources[str(path)] = meta['sha256']
        with np.load(path, allow_pickle=False) as data:
            ids, masks = data['roster_ids'], data['roster_reliable']
            if [group_key(p, split) for p in ids] != np.repeat(data['image_ids'], data['counts']).tolist():
                raise ValueError(f'Person order and original-image IDs differ: {path}')
            merge_masks(roster, ids, masks)
            merge_masks(scored, data['sample_ids'], data['reliable'])
    if not scored or any(roster.get(person) != mask for person, mask in scored.items()):
        raise ValueError('Scored people do not match complete roster')
    return roster, scored, sources


def score_batch(groups, encode, nclasses):
    names, full, persons, faces, masks = zip(*groups)
    counts = torch.tensor([len(m) for m in masks])
    available = torch.cat(masks)
    full_scores = torch.repeat_interleave(encode(torch.stack(full)), counts, dim=0)
    person_scores = encode(torch.cat(persons))
    face_scores = torch.zeros((len(available), nclasses), dtype=torch.float32)
    if available.any():
        face_scores[available] = encode(torch.cat(faces)[available])
    return names, torch.stack((full_scores, person_scores, face_scores), dim=1)


@torch.inference_mode()
def capture(source, split, out, mode, task0_source):
    from open_clip.tokenizer import default_bpe, tokenize

    paths = input_paths()
    seal = out.parent / 'validation_seal.json'
    if split == 'test' and not seal.is_file():
        raise ValueError('Seal this experiment on Validation before accessing Test inputs')
    roster, scored, sources = read_rosters(source, split, mode, task0_source)
    tokens = tokenize(list(PROMPTS))
    if tokens.shape != (len(PROMPTS), 77) or len(tokens.unique(dim=0)) != len(PROMPTS):
        raise ValueError('Expected one distinct tokenized prompt per class')
    require_digest(paths.clip_checkpoint, OPENAI_VIT_B16_SHA256)
    data = OriginalImages(paths, split, np.asarray(list(scored)), np.asarray(list(scored.values())), False)
    if (len(data.sample_ids) != len(roster) or len(set(data.sample_ids)) != len(roster)
            or any(roster.get(p) != mask for p, mask in zip(data.sample_ids, data.face_reliable))):
        raise ValueError('Raw EMOTIC complete-person roster differs from cached tasks')
    transform = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                                    transforms.CenterCrop(224), transforms.ToTensor(),
                                    transforms.Normalize(CLIP_IMAGE_MEAN, CLIP_IMAGE_STD)])
    data.transforms = dict.fromkeys(VIEWS, transform)
    identity = dict(split=split, mode=mode, sources=sources, view_order=list(VIEWS), classes=list(CLASS_ORDER),
                    prompts=list(PROMPTS), token_ids=tokens.tolist(), batch=BATCH, workers=WORKERS,
                    checkpoint_sha256=OPENAI_VIT_B16_SHA256, vocab_sha256=sha256_file(Path(default_bpe())),
                    code_sha256=sha256_file(Path(__file__)), model_code_sha256=sha256_file(Path(openai_clip_model.__file__)),
                    annotation_sha256=sha256_file(paths.data_root/'CVPR17_Annotations.mat'),
                    face_manifest_sha256=sha256_file(paths.face_manifest_root/'manifests'/f'{split}.jsonl'),
                    person_crop_margin=data.person_crop_margin,
                    preprocessing='OpenAI RGB bicubic short edge 224, center crop 224, CLIP normalization',
                    scoring='L2-normalized image/text cosine; unavailable face scores set to zero',
                    validation_seal_sha256=sha256_file(seal) if split == 'test' else None)
    meta = out.with_suffix('.json')
    if meta.is_file():
        previous = read(meta)
        if previous['identity'] != identity:
            raise ValueError(f'Existing CLIP cache differs: {out}')
        require_digest(out, previous['sha256'])
        return
    jit = torch.jit.load(str(paths.clip_checkpoint), map_location='cpu').eval()
    model = openai_clip_model.build_model(jit.state_dict()).float().cuda().eval().requires_grad_(False)
    del jit
    texts = F.normalize(model.encode_text(tokens.cuda()).float(), dim=-1)

    def encode(pixels):
        blocks = []
        for block in pixels.split(BATCH):
            features = F.normalize(model.encode_image(block.cuda()).float(), dim=-1)
            blocks.append((features @ texts.T).cpu())
        return torch.cat(blocks)

    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), BATCH), num_workers=WORKERS,
                        prefetch_factor=1, worker_init_fn=single_thread_worker, collate_fn=keep_images)
    names, scores = [], []
    for groups in loader:
        images, batch = score_batch(groups, encode, len(CLASS_ORDER))
        names.extend(images)
        scores.append(batch)
    scores = torch.cat(scores).numpy()
    masks = np.asarray(data.face_reliable, dtype=np.bool_)
    if (names != data.names or scores.shape != (len(roster), len(VIEWS), len(CLASS_ORDER))
            or not np.isfinite(scores).all() or np.max(np.abs(scores)) > 1.00001 or scores[~masks, 2].any()):
        raise ValueError('Invalid CLIP score tensor, ordering, or missing-face mask')
    save_npz(out, image_ids=np.asarray(names), counts=np.asarray([len(rows) for rows in data.rows]),
             roster_ids=np.asarray(data.sample_ids), roster_reliable=masks, scores=scores,
             classes=np.asarray(CLASS_ORDER), view_order=np.asarray(VIEWS))
    write_json(meta, dict(identity=identity, sha256=sha256_file(out), images=len(names),
                          roster_people=len(roster), reliable_faces=int(masks.sum())))
    print(f'{split}: {len(names)} images, {len(roster)} people, {int(masks.sum())} reliable faces', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--task0-source', type=Path, help='Task 0 TRAIN npz (or directory containing train.npz)')
    args = parser.parse_args()
    zero = args.task0_source or TASK0_PARENT / args.mode / 'train.npz'
    if zero.is_dir():
        zero = zero/'train.npz'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(2)
    set_seed(1, tf32=False)
    torch.use_deterministic_algorithms(True)
    capture(args.source, args.split, args.out, args.mode, zero)
