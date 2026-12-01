"""Read Task 0 Full Selector attention inside each EMOTIC target box."""

import argparse
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from multi_lane.track_a.final_patch_fusion import roster_mean
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.paired_transforms import PairedFullPersonTransform
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import set_seed, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_attention_capture import CFG, observe
from scripts.emotic.d9_fill_image_source import assert_train_roles, native_scores
from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key, keep_images, pack_images
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model
from scripts.emotic.run_r1_frozen_cross_view import input_paths


OUT = Path('output/d9_box_attention_gain/seed1')
GRID = 14
CROP = 224
TASK = 0
BATCH = 64


def patch_coverage(bbox, original_size, resized_size):
    """Fraction of each Full patch covered by the target box, in CLIP order."""
    width, height = original_size
    resized_width, resized_height = resized_size
    box = PairedFullPersonTransform.target_box(bbox, width, height)
    if box is None:
        return torch.zeros(GRID * GRID, dtype=torch.float64)
    x1, y1, x2, y2 = box
    scaled = (x1 * resized_width / width, y1 * resized_height / height,
              x2 * resized_width / width, y2 * resized_height / height)
    crop = (round((resized_height - CROP) / 2), round((resized_width - CROP) / 2), CROP, CROP)
    geometry = PairedFullPersonTransform.geometry(scaled, crop, False)
    left = torch.arange(GRID, dtype=torch.float64)
    right = left + 1
    x1, y1, x2, y2 = geometry[:4].double() * GRID
    patch_width = (right.clamp(max=x2) - left.clamp(min=x1)).clamp(0, 1)
    patch_height = (right.clamp(max=y2) - left.clamp(min=y1)).clamp(0, 1)
    return (patch_height[:, None] * patch_width[None, :]).flatten()


class FullBoxImages(OriginalImages):
    """Keep the complete original-image roster and its exact native Full crop."""

    def __getitem__(self, index):
        name = self.names[index]
        with Image.open(self.image_root / name.partition(':')[2]) as original:
            image = original.convert('RGB')
        resize, *remaining_transforms = self.transforms['full'].transforms
        resized = resize(image)
        rows = self.rows[index]
        full = resized
        for transform in remaining_transforms:
            full = transform(full)
        person = torch.stack([self.transforms['person'](self._crop_person(image, self.body_bboxes[row]))
                              for row in rows])
        face = torch.stack([self.transforms['face'](self._crop_face(image, row)) for row in rows])
        reliable = torch.tensor([self.face_reliable[row] for row in rows], dtype=torch.bool)
        coverage = torch.stack([patch_coverage(self.body_bboxes[row], image.size, resized.size)
                                for row in rows])
        return name, full, person, face, reliable, coverage


def scored_rows(native, data, split, smoke, source):
    sample_ids = native['sample_ids']
    targets = native['targets']
    reliable = native['reliable']
    logits = native['branch_logits']
    n = len(sample_ids)
    classes = len(task_indices(TASK))
    logits_dtype = np.float16 if split == 'train' else np.float32
    if (sample_ids.shape != (n,) or len(set(sample_ids.tolist())) != n
            or targets.shape != (n, classes) or not np.isin(targets, (0, 1)).all()
            or reliable.shape != (n,) or reliable.dtype != np.bool_
            or logits.shape != (n, classes, len(VIEWS)) or logits.dtype != logits_dtype
            or not np.isfinite(logits).all()):
        raise ValueError('Invalid Task 0 native subjects, labels, reliability, or logits')
    if split == 'train':
        cohort = read(source / 'cohorts' / f'task{TASK}.json')['fusion']
        people_hash = hashlib.sha256('\n'.join(sample_ids.tolist()).encode()).hexdigest()
        if (n != cohort['people'] or people_hash != cohort['sample_id_sha256']
                or targets.sum(0).astype(int).tolist() != cohort['positives']
                or int(reliable.sum()) != cohort['reliable_face']):
            raise ValueError('TRAIN archive differs from its declared fusion cohort')
    elif tuple(native['view_order']) != VIEWS or tuple(native['task_sizes']) != (classes,):
        raise ValueError('Evaluation head or view order changed')

    image_keys = np.array([group_key(sample_id, split) for sample_id in sample_ids])
    take = np.isin(image_keys, data.names)
    if (set(image_keys[take]) != set(data.names) or int(take.sum()) != data.scored_people
            or (not smoke and not take.all())):
        raise ValueError('Scored targets do not match the selected original images')
    return dict(sample_ids=sample_ids[take], targets=targets[take], reliable=reliable[take],
                branch_logits=logits[take].astype(np.float32, copy=False))


@torch.inference_mode()
def capture(split, smoke=False):
    directory = OUT / ('smoke' if smoke else 'formal')
    seal = directory / 'validation_seal.json'
    if split == 'test' and not seal.is_file():
        raise ValueError('Lock Validation before extracting Test')
    source_name = 'equal90'
    source = Path(CFG['sources'][source_name]['path'])
    native, metadata, native_sha, checkpoint_sha = native_scores(
        source, Path(CFG['cache']) / source_name / 'features', split, TASK,
    )
    protocol = metadata['protocol']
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
    identity = dict(source=source_name, source_path=str(source), split=split, task=TASK, smoke=smoke,
                    checkpoint_sha256=checkpoint_sha, config_sha256=config_sha, native_sha256=native_sha,
                    code_sha256=sha256_file(Path(__file__)), batch=BATCH, layer=10)
    if split == 'test':
        identity['validation_seal_sha256'] = sha256_file(seal)
    if sidecar.exists():
        existing = read(sidecar)
        if existing['identity'] != identity:
            raise ValueError('Existing attention capture provenance differs')
        require_digest(dest, existing['sha256'])
        return

    with np.load(native, allow_pickle=False) as archive:
        data = FullBoxImages(input_paths(), split, archive['sample_ids'], archive['reliable'], smoke)
        scored = scored_rows(archive, data, split, smoke, source)
    if split == 'train':
        assert_train_roles(source, data.names)

    loader = DataLoader(data, batch_sampler=pack_images(map(len, data.rows), BATCH), num_workers=2,
                        prefetch_factor=1, collate_fn=keep_images, worker_init_fn=single_thread_worker)
    model = load_evaluation_model(source, TASK).requires_grad_(False).eval()
    branch = model.branches['full']
    names, counts, reliable_counts, areas, attention, logit_gaps = [], [], [], [], [], []
    for groups in loader:
        ids, full, person, face, masks, coverage = zip(*groups)
        people = torch.tensor([len(mask) for mask in masks])
        owners = torch.repeat_interleave(torch.arange(len(ids)), people)
        full, person, face = torch.stack(full), torch.cat(person), torch.cat(face)
        reliable, coverage = torch.cat(masks), torch.cat(coverage)
        area = coverage.mean(dim=1)
        box_parts, gap_parts = [], []
        for start in range(0, len(reliable), BATCH):
            rows = slice(start, start + BATCH)
            pixels = dict(full=full[owners[rows]].cuda(), person=person[rows].cuda(), face=face[rows].cuda())
            inputs = {**pixels, **{f'evidence_{view}': pixels[view] for view in VIEWS},
                      'evidence_face_reliable': reliable[rows].cuda()}
            reads = {}
            with torch.autocast('cuda'):
                reference = model(inputs, sample_branch_only=True)['branches'] if not names and start == 0 else None
                with patch.object(branch, '_lane_block', observe(branch._lane_block, reads)):
                    logits = model(inputs, sample_branch_only=True)['branches']
                if reference is not None:
                    for view in VIEWS:
                        torch.testing.assert_close(logits[view], reference[view], rtol=0, atol=0)
            if set(reads) != {TASK} or reads[TASK].shape != coverage[rows].shape:
                raise ValueError('Missing native Task 0 Full Selector weights')
            spatial = reads[TASK].cpu().double()
            if not torch.isfinite(spatial).all() or (spatial < 0).any():
                raise ValueError('Invalid native attention map')
            torch.testing.assert_close(spatial.sum(-1), torch.ones_like(area[rows]), rtol=0, atol=2e-6)
            mass = (spatial * coverage[rows]).sum(dim=1)
            box_parts.append(mass - area[rows])
            branch_scores = torch.stack([logits[view].float() for view in VIEWS], dim=-1)
            if not torch.isfinite(branch_scores).all():
                raise ValueError('Invalid Task 0 logits in the complete roster')
            probabilities = branch_scores.sigmoid()
            gap_parts.append((probabilities[..., 1:] - probabilities[..., :1]).abs().mean(dim=1).cpu().double())

        gaps = torch.cat(gap_parts)
        logit_gaps.append(torch.cat((roster_mean(gaps[:, :1], people),
                                     roster_mean(gaps[:, 1:], people, reliable)), dim=1))
        areas.append(roster_mean(area[:, None], people).squeeze(1))
        attention.append(roster_mean(torch.cat(box_parts)[:, None], people).squeeze(1))
        names.extend(ids)
        counts.append(people)
        reliable_counts.append(torch.tensor([int(mask.sum()) for mask in masks]))
    if not names or names != data.names or names != sorted(set(names)):
        raise ValueError('Complete original-image order differs')

    counts = torch.cat(counts).numpy()
    reliable_counts = torch.cat(reliable_counts).numpy()
    save_npz(dest, image_ids=np.asarray(names), counts=counts, reliable_counts=reliable_counts,
             area=torch.cat(areas).numpy(), box_attention=torch.cat(attention).numpy(),
             logit_gaps=torch.cat(logit_gaps).numpy(), **scored)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(dest), images=len(names),
                             roster_people=int(counts.sum()), scored_people=len(scored['sample_ids']),
                             logit_gap_order=['person_vs_full', 'reliable_face_vs_full'],
                             first_batch_branch_logits_identical_with_capture=True))
    print(split, len(names), len(scored['sample_ids']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('train', 'val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(2)
    set_seed(1, True)
    capture(args.split, args.smoke)
