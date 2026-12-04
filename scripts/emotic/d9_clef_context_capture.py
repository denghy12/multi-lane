"""Score clean Full inputs and targeted versus same-size background masks."""
import argparse
import math
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import linear
from torch.utils.data import DataLoader
from torchvision import transforms

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import CLIP_IMAGE_MEAN, set_seed, task_indices
from scripts.emotic import d9_cls_anchored_gate_eval as anchored
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_image_gate_extract import OriginalImages, keep_images, pack_images
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


TASK = 0
MODES = ('smoke', 'formal')
SPLITS = ('train', 'val', 'test')
NEUTRAL = tuple(round(value * 255) for value in CLIP_IMAGE_MEAN)
FEEDS = ('clean', 'target_masked', 'background_masked')
FLAGS = ('target_valid', 'control_valid', 'target_overlaps_other')


def load_stage(source, task0_source, split, smoke):
    """Read all original-image members, with the historical scoring rows kept separately."""
    source, task0_source = Path(source), Path(task0_source)
    if split == 'train':
        lock = task0_source / 'validation_seal.json'
        require_digest(task0_source / 'train.npz', read(lock)['files']['train.npz'])
        return anchored.read_stage(task0_source, split, smoke)
    if split not in ('val', 'test'):
        raise ValueError(f'Unexpected capture split {split}')
    lock = source / 'validation_seal.json'
    if split == 'val':
        for suffix in ('json', 'npz'):
            name = f'val.{suffix}'
            require_digest(source / name, read(lock)['files'][name])
    block, _ = eight.read_capture(source, split, max(eight.TASKS), smoke,
                                   sha256_file(lock) if split == 'test' else None)
    native, _ = eight.capture.read_native(split, TASK)
    _, stage = eight.select_stage(block, native, split, smoke)
    stage = replace(stage, cls=stage.cls[:, TASK])
    stage.identity = dict(block.identity)
    if not smoke and (len(stage.image_ids), len(stage.sample_ids)) != anchored.FORMAL_COUNTS[split]:
        raise ValueError(f'The official Task 0 scoring roster changed on {split}')
    return stage


def visible_box(box, original_size, resized_size, crop_size):
    """Project the annotated body box to what the Full branch actually sees."""
    bounds = np.asarray(box, dtype=np.float64).reshape(-1)[:4]
    if bounds.shape != (4,) or not np.isfinite(bounds).all():
        return None
    x0, y0, x1, y1 = bounds
    width, height = original_size
    scaled_width, scaled_height = resized_size
    crop_width, crop_height = crop_size
    if x1 <= x0 or y1 <= y0:
        return None
    offset_x = int(round((scaled_width - crop_width) / 2.))
    offset_y = int(round((scaled_height - crop_height) / 2.))
    left = max(0, math.floor(x0 * scaled_width / width) - offset_x)
    top = max(0, math.floor(y0 * scaled_height / height) - offset_y)
    right = min(crop_width, math.ceil(x1 * scaled_width / width) - offset_x)
    bottom = min(crop_height, math.ceil(y1 * scaled_height / height) - offset_y)
    return (left, top, right, bottom) if right > left and bottom > top else None


def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def background_box(target, boxes, size):
    """Find a same-size patch without intersection with any visible annotated person."""
    width, height = size
    left, top, right, bottom = target
    w, h = right - left, bottom - top
    # Any free rectangle can slide left and then up until blocked by an edge.
    # Try the edge coordinates plus the target position to prefer a nearby control.
    xs = {0, width - w, left}
    ys = {0, height - h, top}
    for x0, y0, x1, y1 in boxes:
        xs.update((x0 - w, x1))
        ys.update((y0 - h, y1))
    corners = ((x, y) for x in xs if 0 <= x <= width - w for y in ys if 0 <= y <= height - h)
    for x, y in sorted(corners, key=lambda xy: ((xy[0] - left) ** 2 + (xy[1] - top) ** 2, *xy)):
        patch = (x, y, x + w, y + h)
        if not any(overlap(patch, box) for box in boxes):
            return patch
    return None


class MaskedOriginals(OriginalImages):
    """Return clean and masked Full inputs together on unfiltered original rosters."""

    def __init__(self, stage, split):
        super().__init__(input_paths(), split, stage.sample_ids, stage.reliable.numpy(), False)
        np.testing.assert_array_equal(self.names, stage.image_ids)
        np.testing.assert_array_equal(self.sample_ids, stage.roster_ids)
        np.testing.assert_array_equal(self.face_reliable, stage.roster_reliable.numpy())
        resize, crop, *rest = self.transforms['full'].transforms
        if (not isinstance(resize, transforms.Resize) or not isinstance(crop, transforms.CenterCrop)
                or tuple(crop.size) != (224, 224) or resize.size != 256):
            raise ValueError('Unexpected Full inference preprocessing')
        self.resize, self.center_crop, self.tensorize = resize, crop, transforms.Compose(rest)

    def __getitem__(self, index):
        name = self.names[index]
        relative = name.partition(':')[2]
        with Image.open(self.image_root / relative) as original:
            image = original.convert('RGB')
        resized = self.resize(image)
        cropped = self.center_crop(resized)
        clean = self.tensorize(cropped)
        boxes = [visible_box(self.body_bboxes[row], image.size, resized.size, cropped.size)
                 for row in self.rows[index]]
        occupied = [box for box in boxes if box is not None]
        masks = []
        for i, target in enumerate(boxes):
            if target is None:
                masks.append((None, None, 0., False))
                continue
            background = background_box(target, occupied, cropped.size)
            area = (target[2] - target[0]) * (target[3] - target[1]) / (224 * 224)
            overlapping = any(j != i and box is not None and overlap(target, box)
                              for j, box in enumerate(boxes))

            def with_mask(rectangle):
                changed = cropped.copy()
                changed.paste(NEUTRAL, rectangle)
                return self.tensorize(changed)

            masks.append((with_mask(target), None if background is None else with_mask(background),
                          area, overlapping))
        return name, clean, masks


@torch.inference_mode()
def collect(branch, data, batch_size, workers):
    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), batch_size),
                        num_workers=workers, collate_fn=keep_images, worker_init_fn=single_thread_worker,
                        **({'prefetch_factor': 1} if workers else {}))
    columns = list(task_indices(TASK))
    weights = branch.head.weight[columns].float()
    biases = branch.head.bias[columns].float()
    records = {key: [] for key in (*FEEDS, *FLAGS, 'mask_area')}
    names = []
    for batch in loader:
        inputs, orders, flags, areas = [], [], [], []
        for name, clean, people in batch:
            clean_slot = len(inputs)
            names.append(name)
            inputs.append(clean)
            for target, control, area, overlaps in people:
                slots = [clean_slot]
                for masked in (target, control):
                    slots.append(len(inputs) if masked is not None else clean_slot)
                    if masked is not None:
                        inputs.append(masked)
                orders.append(slots)
                flags.append((target is not None, control is not None, overlaps))
                areas.append(area)
        scores = []
        for start in range(0, len(inputs), batch_size):
            pixels = torch.stack(inputs[start:start + batch_size]).cuda()
            # Use the same full-view encoder as the original three-branch forward.
            with torch.autocast('cuda', dtype=torch.float16):
                features = branch.encode_lanes(pixels, False)
            if features.ndim != 3 or tuple(features.shape[1:]) != (1, 512):
                raise ValueError('Expected one Full Task 0 CLS per image')
            scores.append(linear(features[:, 0].float(), weights, biases).cpu().numpy())
        z = np.concatenate(scores)[np.asarray(orders)]
        for key, values in zip(FEEDS, z.transpose(1, 0, 2)):
            records[key].append(values)
        for key, values in zip(FLAGS, np.asarray(flags, dtype=bool).T):
            records[key].append(values)
        records['mask_area'].append(np.asarray(areas, dtype=np.float64))
    if names != data.names:
        raise ValueError('Masked pixels did not preserve the original-image order')
    return {key: np.concatenate(pieces) for key, pieces in records.items()}


def check_arrays(arrays, stage):
    for name, expected in (('sample_ids', stage.roster_ids), ('image_ids', stage.image_ids),
                           ('counts', stage.counts), ('reliable', stage.roster_reliable.numpy())):
        np.testing.assert_array_equal(arrays[name], expected)
    people = len(stage.roster_ids)
    for key in FEEDS:
        x = arrays[key]
        if x.shape != (people, 5) or not np.isfinite(x).all():
            raise ValueError(f'Unexpected shape or nonfinite Full scores: {key}')
    for key in FLAGS:
        if arrays[key].shape != (people,) or arrays[key].dtype != np.bool_:
            raise ValueError(f'Expected a complete-roster flag: {key}')
    target, control, overlap_flag = (arrays[key] for key in FLAGS)
    area = arrays['mask_area']
    if (control[~target].any() or overlap_flag[~target].any() or area.shape != (people,)
            or not ((0 <= area) & (area <= 1)).all() or not np.array_equal(area > 0, target)):
        raise ValueError('Invalid visibility geometry or background-control state')
    np.testing.assert_array_equal(arrays['clean'][~target], arrays['target_masked'][~target])
    np.testing.assert_array_equal(arrays['clean'][~control], arrays['background_masked'][~control])


def load_capture(out, stage, split, smoke):
    path = Path(out) / 'capture' / f'{split}.npz'
    meta = read(path.with_suffix('.json'))
    identity = meta['identity']
    required = dict(split=split, smoke=smoke, task=TASK, stage_source=stage.identity,
                    code_sha256=sha256_file(Path(__file__)))
    if split == 'test':
        required['validation_seal_sha256'] = sha256_file(Path(out) / 'validation_seal.json')
    if any(identity.get(k) != value for k, value in required.items()):
        raise ValueError(f'Unexpected mask capture identity for {split}')
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as src:
        arrays = {key: src[key] for key in src.files}
    check_arrays(arrays, stage)
    return arrays


@torch.inference_mode()
def capture(args):
    seal = args.out / 'validation_seal.json'
    if args.split == 'test' and not seal.is_file():
        raise ValueError('Seal Validation before extracting any Test information')
    stage = load_stage(args.source, args.task0_source, args.split, args.mode == 'smoke')
    source, task0 = eight.capture.source_path('full'), TASK
    checkpoint = source / 'compact_checkpoints' / f'task{task0}.pth'
    config = source / 'config.json'
    _, head_identity = eight.capture.read_native(args.split, task0)
    require_digest(checkpoint, head_identity['checkpoint_sha256'])
    require_digest(config, head_identity['config_sha256'])
    identity = dict(split=args.split, smoke=args.mode == 'smoke', task=task0, stage_source=stage.identity,
                    code_sha256=sha256_file(Path(__file__)), frozen_full=head_identity, neutral_fill=list(NEUTRAL),
                    batch_size=args.batch_size, workers=args.workers)
    if args.split == 'test':
        identity['validation_seal_sha256'] = sha256_file(seal)
    path = args.out / 'capture' / f'{args.split}.npz'
    if path.with_suffix('.json').is_file():
        if read(path.with_suffix('.json'))['identity'] != identity:
            raise ValueError(f'A differently configured mask capture already exists on {args.split}')
        load_capture(args.out, stage, args.split, args.mode == 'smoke')
        return
    model = load_evaluation_model(source, task0).requires_grad_(False)
    branch = model.branches['full']
    arrays = collect(branch, MaskedOriginals(stage, args.split), args.batch_size, args.workers)
    arrays.update(image_ids=stage.image_ids, sample_ids=stage.roster_ids, counts=stage.counts,
                  reliable=stage.roster_reliable.numpy())
    check_arrays(arrays, stage)
    columns = list(task_indices(TASK))
    archived = linear(stage.cls[:, 0].float(), branch.head.weight[columns].cpu().float(),
                      branch.head.bias[columns].cpu().float()).numpy()
    parity = np.abs(arrays['clean'] - archived)
    if parity.mean() > eight.MAX_BRANCH_MEAN_ABS:
        raise ValueError(f'Clean Full mask capture disagrees with archived CLS logits: {parity.mean():.6f}')
    save_npz(path, **arrays)
    details = dict(identity=identity, sha256=sha256_file(path), images=len(stage.image_ids),
                   roster_people=len(stage.roster_ids), scored_people=len(stage.targets),
                   **{key: int(arrays[key].sum()) for key in FLAGS},
                   clean_archive_mean_abs=float(parity.mean()), clean_archive_max_abs=float(parity.max()))
    write_json(path.with_suffix('.json'), details)
    print({k: v for k, v in details.items() if k not in ('identity', 'sha256')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=SPLITS)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--task0-source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=2)
    options = parser.parse_args()
    if options.batch_size < 1 or options.workers < 0:
        parser.error('Batch size must be positive and workers must be nonnegative')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    set_seed(1, True)
    capture(options)
