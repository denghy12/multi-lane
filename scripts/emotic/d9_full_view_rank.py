"""Compare strict Validation person-pair rankings under matched Full image transformations."""
import argparse
from pathlib import Path

import numpy as np

from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.evaluate_d9_relation import write_json
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision, compute_metrics


A = Path('../multi-lane-main-d9-protected-fixed-20261117/output/d9_protected_fixed/seed1_20261117/fixed/evaluation/val')
B = Path('../multi-lane-main-d9-full-balanced-batches/output/d9_full_balanced_batches/formal/seed1/random/evaluation/val')
SHIFTS = ('left', 'right', 'up', 'down')
VIEWS = ('center', 'flip', *SHIFTS)
CONTRASTS = ('flip', *SHIFTS, 'ensemble')


def load_stage(root, task):
    """Return matched eligible person IDs, binary targets and logit arrays by view."""
    path = root / f'task{task}.npz'
    meta = read(path.with_suffix('.json'))
    if meta['task'] != task or meta['split'] != 'val' or meta['center_max_abs_logit_error'] != 0:
        raise ValueError(f'Unexpected Validation capture identity or unmatched center: {path}')
    require_digest(path, meta['scores_sha256'])
    with np.load(path, allow_pickle=False) as capture:
        ids, targets = capture['sample_ids'], capture['targets']
        mask, logits = capture['eligible'], capture['logits']
        names = tuple(capture['view_names'])
    n = len(ids)
    n_classes = sum(TASK_SIZES[:task + 1])
    if (names != VIEWS or logits.shape != (len(VIEWS), n, n_classes) or targets.shape != (n, n_classes)
            or mask.dtype != np.bool_ or mask.shape != (n,) or not np.any(mask)
            or ids.ndim != 1 or len(set(ids.tolist())) != n or not np.isfinite(logits).all()
            or not np.isin(targets, (0, 1)).all()):
        raise ValueError(f'Invalid capture arrays on stage {task}')
    protected = A / path.name
    random_run = B / path.name
    a_meta = read(protected.with_suffix('.json'))
    b_report = read(B / 'result.json')
    identity, b_stage = b_report['identity'], b_report['stages'][task]
    if (a_meta['protocol']['task'] != task or a_meta['protocol']['smoke'] or a_meta['protocol']['split'] != 'val'
            or identity['seed'] != 1 or identity['mode'] != 'random' or identity['smoke']
            or b_stage['task'] != task or b_report['split'] != 'val'):
        raise ValueError('Unexpected Full score archive protocol')
    require_digest(protected, a_meta['scores_sha256'])
    require_digest(random_run, b_stage['scores_sha256'])
    with np.load(protected, allow_pickle=False) as a, np.load(random_run, allow_pickle=False) as b:
        for archive in (a, b):
            np.testing.assert_array_equal(archive['sample_ids'][:n], ids)
            np.testing.assert_array_equal(archive['targets'][:n], targets)
        expected_people = min(64, len(a['sample_ids'])) if meta['smoke'] else len(a['sample_ids'])
        if n != expected_people:
            raise ValueError('Capture does not match the declared official cohort')
        np.testing.assert_array_equal(a['sample_ids'], b['sample_ids'])
        np.testing.assert_array_equal(a['targets'], b['targets'])
        col = a['view_order'].tolist().index('full')
        np.testing.assert_array_equal(a['branch_logits'][:n, :, col], logits[0])
        other = b['full'][:n][mask]
    by_name = {name: logits[i, mask] for i, name in enumerate(names)}
    if other.shape != by_name['center'].shape or not np.isfinite(other).all():
        raise ValueError('Unexpected B Full logits')
    by_name['ensemble'] = (by_name['center'].astype(np.float32) + other.astype(np.float32)) * .5
    return ids[mask], targets[mask], by_name


def class_counts(labels, owner, values):
    """Rows/columns of each 3x3 table are wrong, tied and right, in that order."""
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    matrix = np.zeros((len(CONTRASTS), 3, 3), dtype=np.int64)
    joint = np.zeros(len(CONTRASTS), dtype=np.int64)
    shift_harms = np.zeros(5, dtype=np.int64)
    shift_fixes = np.zeros(5, dtype=np.int64)
    for start in range(0, len(pos), 128):
        p = pos[start:start+128]
        valid = owner[p, None] != owner[neg]
        if not valid.any():
            continue
        # 0 means the positive person scored lower, 1 tied, 2 strictly higher.
        signs = {name: np.sign(v[p, None] - v[neg])[valid].astype(np.int8) + 1
                 for name, v in values.items()}
        center = signs['center']
        wrong, right = center == 0, center == 2
        ensemble_fix = wrong & (signs['ensemble'] == 2)
        for i, name in enumerate(CONTRASTS):
            change = signs[name]
            matrix[i] += np.bincount(3 * center + change, minlength=9).reshape(3, 3)
            joint[i] += np.count_nonzero(ensemble_fix & (change == 2))
        four = np.stack([signs[s] for s in SHIFTS])
        shift_harms += np.bincount((four[:, right] == 0).sum(0), minlength=5)
        shift_fixes += np.bincount((four[:, wrong] == 2).sum(0), minlength=5)
    return matrix, joint, shift_harms, shift_fixes


def ratio(a, b):
    return float(a / b) if b else None


def mean_available(values):
    finite = [v for v in values if v is not None]
    return float(np.mean(finite)) if finite else None


def describe(counts):
    matrix, joint, harms, fixes = counts
    center = matrix[0].sum(1)
    n = int(center.sum())
    ensemble_fixes = int(matrix[-1, 0, 2])
    by_view = {}
    for i, name in enumerate(CONTRASTS):
        m = matrix[i]
        corrected, harmed = int(m[0, 2]), int(m[2, 0])
        rates = dict(corrected_among_center_wrong=ratio(corrected, center[0]),
                     harmed_among_center_right=ratio(harmed, center[2]),
                     net_corrected_minus_harmed_per_pair=ratio(corrected - harmed, n),
                     corrected_among_ensemble_fixes=ratio(joint[i], ensemble_fixes),
                     corrected_among_other_center_wrong=ratio(corrected - joint[i], center[0] - ensemble_fixes))
        by_view[name] = dict(strict_corrected=corrected, strict_harmed=harmed,
                             joint_with_ensemble_corrected=int(joint[i]), transition_counts=m.tolist(), rates=rates)
    shift_mean = {k: mean_available([by_view[s]['rates'][k] for s in SHIFTS])
                  for k in by_view['flip']['rates']}
    return dict(pairs=n, center_wrong=int(center[0]), center_tied=int(center[1]), center_right=int(center[2]),
                ensemble_corrected=ensemble_fixes, views=by_view, shift_mean_rates=shift_mean,
                shift_multiplicity=dict(harms_on_center_right=harms.tolist(), fixes_on_center_wrong=fixes.tolist(),
                                        harmed_by_at_least_two=ratio(harms[2:].sum(), center[2]),
                                        corrected_by_at_least_two=ratio(fixes[2:].sum(), center[0])))


def stage_report(root, task):
    import torch
    ids, targets, logits = load_stage(root, task)
    _, owner = np.unique([group_key(person_id, 'val') for person_id in ids], return_inverse=True)
    # Match the project's CPU sigmoid and discontinuous AP tie ordering on this exact person cohort.
    scores = {k: torch.from_numpy(np.ascontiguousarray(v)).float().sigmoid().numpy() for k, v in logits.items()}
    classes = {}
    per_class_counts = []
    for c, name in enumerate(CLASS_ORDER[:targets.shape[1]]):
        counts = class_counts(targets[:, c], owner, {key: value[:, c] for key, value in logits.items()})
        per_class_counts.append(counts)
        row = describe(counts)
        row.update(positives=int(targets[:, c].sum()),
                   AP={k: 100 * average_precision(v[:, c], targets[:, c]) for k, v in scores.items()})
        classes[name] = row
    pooled = describe(tuple(np.sum(part, axis=0) for part in zip(*per_class_counts)))
    macro = {v: {k: mean_available([row['views'][v]['rates'][k] for row in classes.values()])
                 for k in pooled['views'][v]['rates']} for v in CONTRASTS}
    macro['shift_mean'] = {k: mean_available([macro[s][k] for s in SHIFTS]) for k in macro['flip']}
    map_by_view = {k: float(np.mean([row['AP'][k] for row in classes.values()])) for k in scores}
    with np.load(root / f'task{task}.npz', allow_pickle=False) as capture:
        all_persons = len(capture['sample_ids'])
        all_targets = torch.from_numpy(capture['targets'])
        all_logits = capture['logits']
        all_map = {name: compute_metrics(task, torch.from_numpy(all_logits[VIEWS.index(name)]).sigmoid(),
                                         all_targets, .5).mAP for name in ('center', 'flip')}
    if not read(root / f'task{task}.json')['smoke']:
        historical_map = read(A / f'task{task}.json')['metrics']['full']['all']['mAP']
        np.testing.assert_allclose(all_map['center'], historical_map, rtol=0, atol=1e-8)
    return dict(task=task, captured_people=all_persons, eligible_people=len(ids), eligible_images=int(owner.max() + 1),
                all_captured_mAP=all_map, classes=len(classes), official_mAP=map_by_view,
                pooled_counts=pooled, macro_rates=macro, per_class=classes)


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+', type=int, choices=range(1, 8), default=list(range(1, 8)))
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = dict(split='val', ranking='strict positive/negative raw logit order across original images',
                  cohort='all five windows fully retain the annotated target bbox; same people for all views',
                  transition_axis=['wrong', 'tied', 'right'], rate_units='fractions; AP and mAP in points',
                  macro='unweighted mean of classes with nonzero denominators',
                  ensemble='(archived A Full center + seed-1 random B Full center)/2, before sigmoid',
                  sources={'A': str(A), 'B': str(B)}, stages={})
    for t in args.tasks:
        row = stage_report(args.root, t)
        report['stages'][str(t)] = row
        print(f"Task {t}: {row['eligible_people']} people, mAP {row['official_mAP']}", flush=True)
    write_json(args.root / 'ranking.json', report)


if __name__ == '__main__':
    main()
