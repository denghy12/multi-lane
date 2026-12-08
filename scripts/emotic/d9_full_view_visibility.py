"""Post-hoc CPU sensitivity to person-box retention in the six-view Full Validation capture."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_full_view_rank import VIEWS
from scripts.emotic.d9_full_view_uncertainty import differences, view_maps
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_r1_frozen_cross_view import input_paths


def minimum_person_fraction(box, width, height):
    """Minimum retained fraction of clipped xyxy bbox across center and four translations."""
    if box is None:
        return np.nan
    coords = np.asarray(box, dtype=np.float64)
    if coords.shape != (4,) or not np.isfinite(coords).all():
        return np.nan
    x0, y0, x1, y1 = np.clip(coords, 0, [width, height, width, height])
    if x0 >= x1 or y0 >= y1:
        return np.nan
    short = min(width, height)
    rw, rh = width * 256 // short, height * 256 // short
    cx, cy = round((rw - 224) / 2), round((rh - 224) / 2)
    # Keep the original dimensions as denominators so scaled pixel coordinates
    # are never rounded. The same denominators cancel in the two areas.
    x0, x1 = x0 * rw, x1 * rw
    y0, y1 = y0 * rh, y1 * rh
    area = (x1 - x0) * (y1 - y0)
    fractions = []
    for dx, dy in ((0, 0), (-8, 0), (8, 0), (0, -8), (0, 8)):
        x, y = cx + dx, cy + dy
        w = max(0.0, min(x1, (x + 224) * width) - max(x0, x * width))
        h = max(0.0, min(y1, (y + 224) * height) - max(y0, y * height))
        fractions.append(w * h / area)
    return min(fractions)


def fractions_for_ids(ids, targets, manifest, data_root):
    rows = {}
    with manifest.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row['split'] != 'val' or row['sample_id'] in rows:
                raise ValueError('Invalid split or duplicate person in Validation manifest')
            rows[row['sample_id']] = row
    if set(ids) != set(rows):
        raise ValueError('Task 7 capture and Validation manifest person IDs differ')
    sizes = {}
    result = []
    for person, target in zip(ids, targets):
        row = rows[person]
        path = data_root / row['image_path']
        if path not in sizes:
            with Image.open(path) as image:
                sizes[path] = image.size
        width, height = sizes[path]
        if (width, height) != (row['image_width'], row['image_height']):
            raise ValueError(f'Image and manifest dimensions differ for {person}')
        if sorted(row['target_indices']) != np.flatnonzero(target).tolist():
            raise ValueError(f'Capture and manifest labels differ for {person}')
        result.append(minimum_person_fraction(row['body_bbox'], width, height))
    return np.array(result)


def run(root, manifest, data_root):
    archive = root / 'task7.npz'
    meta = read(archive.with_suffix('.json'))
    if meta['task'] != 7 or meta['split'] != 'val' or meta['smoke'] or meta['center_max_abs_logit_error'] != 0:
        raise ValueError('Expected full Task 7 Validation score capture with verified center')
    require_digest(archive, meta['scores_sha256'])
    with np.load(archive, allow_pickle=False) as data:
        ids, targets, eligible = data['sample_ids'], data['targets'], data['eligible']
        logits, names = data['logits'], tuple(data['view_names'])
    if (names != VIEWS or len(ids) != len(set(ids)) or len(ids) != meta['people']
            or targets.shape != (len(ids), len(CLASS_ORDER)) or not np.isin(targets, (0, 1)).all()
            or logits.shape != (len(VIEWS), *targets.shape) or not np.isfinite(logits).all()
            or eligible.dtype != np.bool_ or int(eligible.sum()) != meta['eligible_people']):
        raise ValueError('Invalid person rows, logits or labels')
    fractions = fractions_for_ids(ids, targets, manifest, data_root)
    np.testing.assert_array_equal(fractions == 1, eligible)
    scores = torch.from_numpy(np.ascontiguousarray(logits)).float().sigmoid().numpy()
    images = np.array([group_key(person, 'val') for person in ids])
    anger = CLASS_ORDER.index('Anger')
    other = np.arange(len(CLASS_ORDER)) != anger
    results = {}
    for name, mask in (('primary_100pct', eligible), ('posthoc_ge90pct', fractions >= .90),
                       ('all_reference', np.ones_like(eligible))):
        y, p = targets[mask], scores[:, mask]
        maps = view_maps(p, y)
        no_anger = view_maps(p[:, :, other], y[:, other])
        diffs = differences(maps)
        horizontal_difference = (diffs['left_minus_center'] + diffs['right_minus_center']) / 2
        horizontal_without_anger = ((no_anger['left'] + no_anger['right']) / 2) - no_anger['center']
        results[name] = dict(people=int(mask.sum()), original_images=len(set(images[mask])),
                             anger_positive_people=int(y[:, anger].sum()), view_mAP=maps,
                             contrasts=diffs, mean_horizontal_minus_center=horizontal_difference,
                             mean_horizontal_minus_center_excluding_anger=horizontal_without_anger)
    return dict(task=7, split='val', scores_sha256=meta['scores_sha256'], manifest_sha256=sha256_file(manifest),
                exact_eligible_replay=True, invalid_boxes=int(np.isnan(fractions).sum()),
                metric='Official mean class AP on float32 sigmoid predictions, in points',
                retention='Minimum of five separate retained body-area fractions. The flip uses the center crop.',
                horizontal='Mean of separate left and right mAP minus center mAP within each cohort.',
                cohorts=results)


if __name__ == '__main__':
    paths = input_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--manifest', type=Path, default=paths.face_manifest_root / 'manifests/val.jsonl')
    parser.add_argument('--data-root', type=Path, default=paths.data_root)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = run(args.root, args.manifest, args.data_root)
    write_json(args.root / 'final_visibility.json', result)
    print(json.dumps(result['cohorts'], ensure_ascii=False, indent=2), flush=True)
