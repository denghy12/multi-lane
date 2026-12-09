"""Task 7 center-crop performance and Validation-only, matched shift ranking audit."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from multi_lane.continual_datasets.continual_datasets import EMOTIC
from multi_lane.track_a import d9_validation_perturbations as views
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import CLASS_ORDER, average_precision, build_transforms, dataset_view, seen_indices, set_seed, validate_classes
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_balanced_full_train import load_full
from scripts.emotic.d9_full_view_capture import SOURCE
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_r1_frozen_cross_view import input_paths


ARMS = ('baseline', 'rank')
SHIFTS = ('left', 'right', 'up', 'down')
TASK = 7
BATCH = 64
PARENT_SHA = '41bc06d07cc481e824ac39b38873cbc11f2048902a296dcf695be85b6a45b416'


def identity(root, smoke):
    inputs = {}
    for arm, weight in zip(ARMS, (0., .1)):
        directory = root / arm
        cfg = read(directory / 'config.json')
        expected = dict(seed=1, smoke=smoke, arm=arm, rank_weight=weight, parent_checkpoint_sha256=PARENT_SHA)
        if any(cfg.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Unexpected training configuration: {directory}')
        inputs[arm] = {f: sha256_file(directory / f) for f in ('config.json', 'compact_checkpoints/task7.pth')}
    return dict(inputs=inputs, evaluator_sha256=sha256_file(Path(__file__)), smoke=smoke,
                batch_size=BATCH, bootstrap_repetitions=12 if smoke else 1000, bootstrap_seed=1)


def val_seal(root, run):
    directory = root / 'evaluation' / 'val'
    return dict(identity=run, files={f: sha256_file(directory / f) for f in ('scores.npz', 'result.json')})


def get_loader(split, workers, smoke):
    _, transform = build_transforms('clip', input_mode='full')
    source = EMOTIC(str(input_paths().data_root.parent), train=False, eval_splits=(split,),
                    input_mode='full', transform=transform)
    validate_classes(source)
    dataset = dataset_view(source, seen_indices(TASK), include_sample_id=True)
    rows = dataset.indices[:BATCH] if smoke else dataset.indices
    data = (views.ValidationPerturbations(source, rows, uint8=True) if split == 'val'
            else Subset(dataset, range(len(rows))))
    return DataLoader(data, batch_size=BATCH, shuffle=False, num_workers=workers,
                      worker_init_fn=single_thread_worker, generator=torch.Generator().manual_seed(77191 + TASK),
                      **({'prefetch_factor': 1} if workers else {}))


@torch.inference_mode()
def capture(root, split, workers, smoke):
    keys = ('center', *SHIFTS) if split == 'val' else ('center',)
    models = {arm: load_full(root / arm, TASK).requires_grad_(False).eval() for arm in ARMS}
    branches = {arm: {k: [] for k in keys} for arm in ARMS}
    ids, targets, eligible = [], [], []
    for batch in get_loader(split, workers, smoke):
        if split == 'val':
            names, labels = batch['sample_id'], batch['target']
            eligible.append(batch['eligible'])
        else:
            center, labels, names = batch
        ids.extend(names)
        targets.append(labels)
        for view in keys:
            pixels = (views.normalize_views(batch['views'][:, views.VIEW_NAMES.index(view)].contiguous())
                      if split == 'val' else center).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                for arm, model in models.items():
                    output = model.seen_logits(pixels)
                    branches[arm][view].append(output.float().cpu())
    ids, targets = np.asarray(ids), torch.cat(targets).numpy()
    logits = {arm: {k: torch.cat(parts).numpy() for k, parts in paths.items()} for arm, paths in branches.items()}
    ref = SOURCE / 'evaluation' / split / 'task7.npz'
    meta = read(ref.with_suffix('.json'))
    if (meta['protocol']['task'] != TASK or meta['protocol']['split'] != split or meta['protocol']['smoke']):
        raise ValueError('Official roster provenance differs')
    require_digest(ref, meta['scores_sha256'])
    with np.load(ref, allow_pickle=False) as official:
        n = min(BATCH, len(official['sample_ids'])) if smoke else len(official['sample_ids'])
        np.testing.assert_array_equal(ids, official['sample_ids'][:n])
        np.testing.assert_array_equal(targets, official['targets'][:n])
    if len(set(ids.tolist())) != n or targets.shape != (n, len(CLASS_ORDER)):
        raise ValueError('Duplicate or missing official person or class')
    if any(z.shape != targets.shape or not np.isfinite(z).all() for paths in logits.values() for z in paths.values()):
        raise ValueError('Incorrect shape or nonfinite Full logits')
    return ids, targets, torch.cat(eligible).numpy() if eligible else None, logits, meta['scores_sha256']


def ap_per_class(scores, labels):
    return np.array([100 * average_precision(p, y) for p, y in zip(scores.T, labels.T)])


def center_comparison(owners, targets, logits, repeats):
    scores = [torch.from_numpy(logits[a]['center']).float().sigmoid().numpy() for a in ARMS]
    aps = [ap_per_class(z, targets) for z in scores]
    areas = {'all26': slice(None), 'new3': slice(-3, None), 'old23': slice(None, -3)}
    observed = aps[1] - aps[0]
    sampled = np.empty((repeats, len(areas)))
    rng = np.random.default_rng(1)
    n_images = int(owners.max()) + 1
    for r in range(repeats):
        draws = np.bincount(rng.integers(n_images, size=n_images), minlength=n_images)
        rows = np.repeat(np.arange(len(owners)), draws[owners])
        y = targets[rows]
        delta = ap_per_class(scores[1][rows], y) - ap_per_class(scores[0][rows], y)
        sampled[r] = [delta[c].mean() for c in areas.values()]
    result = {}
    for j, (name, cols) in enumerate(areas.items()):
        interval = np.percentile(sampled[:, j], [2.5, 97.5]).tolist()
        result[name] = dict(baseline=float(aps[0][cols].mean()), rank=float(aps[1][cols].mean()),
                            rank_minus_baseline=float(observed[cols].mean()), paired_image_percentile95=interval)
    return dict(groups=result, per_class_AP={a: dict(zip(CLASS_ORDER, ap.tolist())) for a, ap in zip(ARMS, aps)},
                max_old23_abs_logit_change=float(np.abs(logits['rank']['center'][:, :-3] -
                                                         logits['baseline']['center'][:, :-3]).max()))


def rank_tables(owner, target, logits):
    # Axes: class, direction, arm, center sign, shift sign. Signs are wrong/tied/right.
    shape = (target.shape[1], len(SHIFTS), len(ARMS), 3, 3)
    tables = np.zeros(shape, dtype=np.int64)
    matched = np.zeros(shape, dtype=np.int64)
    for c in range(target.shape[1]):
        pos = np.flatnonzero(target[:, c] == 1)
        neg = np.flatnonzero(target[:, c] == 0)
        for begin in range(0, len(pos), 128):
            p = pos[begin:begin+128]
            valid = owner[p, None] != owner[neg]
            def sign(arm, view):
                v = logits[arm][view][:, c]
                return np.sign(v[p, None] - v[neg])[valid].astype(np.int8) + 1
            centers = [sign(a, 'center') for a in ARMS]
            both = centers[0] == centers[1]
            for j, view in enumerate(SHIFTS):
                for i, arm in enumerate(ARMS):
                    code = 3 * centers[i] + sign(arm, view)
                    tables[c, j, i] += np.bincount(code, minlength=9).reshape(3, 3)
                    matched[c, j, i] += np.bincount(code[both], minlength=9).reshape(3, 3)
    return tables, matched


def describe(matrix):
    right, wrong = int(matrix[2].sum()), int(matrix[0].sum())
    lost, fixed = int(matrix[2, 0]), int(matrix[0, 2])
    return dict(counts=matrix.tolist(), harmed=lost, corrected=fixed, center_right=right, center_wrong=wrong,
                harmed_rate=lost/right if right else None, corrected_rate=fixed/wrong if wrong else None)


def by_direction(matrices):
    result = {k: {a: describe(matrices[j, i]) for i, a in enumerate(ARMS)} for j, k in enumerate(SHIFTS)}
    # Every eligible pair contributes in all four directions. The denominator is four times the people-pair count.
    result['four_directions_pooled'] = {a: describe(matrices[:, i].sum(0)) for i, a in enumerate(ARMS)}
    return result


def shift_audit(owners, targets, logits, mask):
    eligible = {a: {v: z[mask] for v, z in rows.items()} for a, rows in logits.items()}
    matrices, same_center = rank_tables(owners[mask], targets[mask], eligible)
    output = {}
    for name, which in [('all26', slice(None)), ('new3', slice(-3, None))]:
        output[name] = dict(each_arm_center=by_direction(matrices[which].sum(0)),
                            identical_center_sign_in_both_arms=by_direction(same_center[which].sum(0)))
    return dict(eligible_people=int(mask.sum()), eligible_images=len(np.unique(owners[mask])),
                sign_order=['wrong', 'tied', 'right'], groups=output,
                classes={c: by_direction(matrices[i]) for i, c in enumerate(CLASS_ORDER)})


def run(root, split, workers, smoke):
    run_id = identity(root, smoke)
    seal = root / 'evaluation' / 'val_seal.json'
    if split == 'test' or seal.exists():
        if read(seal) != val_seal(root, run_id):
            raise ValueError('Validation seal, scores, or trained checkpoints have changed')
        if split == 'val':
            return
    ids, y, eligible, logits, roster_sha = capture(root, split, workers, smoke)
    names, owner = np.unique([group_key(p, split) for p in ids], return_inverse=True)
    directory = root / 'evaluation' / split
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {f'{a}_{view}': z for a, rows in logits.items() for view, z in rows.items()}
    if eligible is not None:
        arrays['eligible'] = eligible
    save_npz(directory / 'scores.npz', sample_ids=ids, targets=y, **arrays)
    report = dict(identity=run_id, split=split, people=len(ids), images=len(names), class_order=list(CLASS_ORDER),
                  native_roster_sha256=roster_sha, scores_sha256=sha256_file(directory / 'scores.npz'),
                  center=center_comparison(owner, y, logits, run_id['bootstrap_repetitions']))
    if eligible is not None:
        report['shift'] = shift_audit(owner, y, logits, eligible)
    if identity(root, smoke) != run_id:
        raise RuntimeError('Checkpoint or training configuration changed during evaluation')
    write_json(directory / 'result.json', report)
    if split == 'val':
        write_json(seal, val_seal(root, run_id))
    print(split, report['center']['groups'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--split', choices=('val', 'test'), required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.workers < 0:
        p.error('workers must be nonnegative')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    set_seed(1, True)
    run(args.root, args.split, args.workers, args.smoke)
