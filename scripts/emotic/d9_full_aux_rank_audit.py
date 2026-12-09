"""Verify historical Full replay and paired Validation shift error rates for the auxiliary-rank pilot."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_shift_rank_eval import ARMS, BATCH, SHIFTS, SOURCE, TASK, ap_per_class, identity, val_seal
from scripts.emotic.evaluate_d9_relation import write_json


def shift_intervals(ids, y, eligible, archive, repeats):
    """Original-image cluster multiplicities weight each cross-image pair by their product."""
    names, owners = np.unique([group_key(s, 'val') for s in ids[eligible]], return_inverse=True)
    k = len(names)
    cls = y[eligible, -3:]
    views = {a: {v: archive[a + '_' + v][eligible, -3:] for v in ('center', *SHIFTS)} for a in ARMS}
    # First axis labels center-common-right/wrong. Second labels denominator, baseline and rank counts.
    counts = np.zeros((2, 3, k, k), dtype=np.float64)
    for c in range(cls.shape[1]):
        pos, neg = np.nonzero(cls[:, c, None] > cls[:, c])
        keep = owners[pos] != owners[neg]
        p, n = pos[keep], neg[keep]
        pair = (owners[p], owners[n])
        def sign(arm, view):
            z = views[arm][view]
            return np.sign(z[p, c] - z[n, c])
        b, r = (sign(a, 'center') for a in ARMS)
        right, wrong = (b > 0) & (r > 0), (b < 0) & (r < 0)
        np.add.at(counts[0, 0], pair, len(SHIFTS) * right)
        np.add.at(counts[1, 0], pair, len(SHIFTS) * wrong)
        for arm_index, arm in enumerate(ARMS, start=1):
            for view in SHIFTS:
                shifted = sign(arm, view)
                np.add.at(counts[0, arm_index], pair, right & (shifted < 0))
                np.add.at(counts[1, arm_index], pair, wrong & (shifted > 0))

    rng = np.random.default_rng(1)
    w = np.asarray([np.bincount(rng.integers(k, size=k), minlength=k) for _ in range(repeats)], dtype=np.float64)
    nr = {}
    for category, tables in zip(('harmed', 'corrected'), counts):
        denom, baseline, rank = tables.sum(axis=(1, 2)).astype(np.int64).tolist()
        boot_den = np.sum((w @ tables[0]) * w, axis=1)
        boot_diff = np.sum((w @ (tables[2] - tables[1])) * w, axis=1)
        valid = boot_den > 0
        ci = np.percentile(100 * boot_diff[valid] / boot_den[valid], [2.5, 97.5]).tolist() if valid.any() else None
        nr[category] = dict(denominator=denom, baseline_events=baseline, rank_events=rank,
                            baseline_pct=100*baseline/denom if denom else None,
                            rank_pct=100*rank/denom if denom else None,
                            delta_percentage_points=100*(rank-baseline)/denom if denom else None,
                            original_image_percentile95=ci, valid_repeats=int(valid.sum()))
    return dict(eligible_images=k, eligible_people=int(eligible.sum()), bootstrap_seed=1,
                repetitions=repeats, direction_counts_pooled=True, **nr)


def compare_logits(candidate, reference, people, labels):
    diff = np.abs(candidate - reference)
    row, c = np.unravel_index(int(np.argmax(diff)), diff.shape)
    count = int(np.count_nonzero(diff))
    return dict(n_values=diff.size, different=count, changed_people=int(np.any(diff, axis=1).sum()),
                mean_abs=float(diff.mean()), max_abs=float(diff.max()),
                max_example=dict(person=str(people[row]), emotion=labels[c], candidate=float(candidate[row, c]),
                                 protected=float(reference[row, c])) if count else None)


def compute_ap(logits, y, protected=False):
    values = torch.from_numpy(logits)
    if protected:
        # The published scorer selects its 'all' rows before the two-thread CPU sigmoid.
        values = values[torch.ones(len(y), dtype=torch.bool)]
    return ap_per_class(values.float().sigmoid().numpy(), y)


def verify(root, split, smoke):
    directory = root / 'evaluation' / split
    path = directory / 'scores.npz'
    result = read(directory / 'result.json')
    run_id = identity(root, smoke)
    if (result['split'] != split or result['identity'] != run_id
            or list(CLASS_ORDER) != result['class_order']
            or read(root / 'evaluation' / 'val_seal.json') != val_seal(root, run_id)):
        raise ValueError('Mismatch in experiment identities, class order or Validation seal')
    if split == 'test':
        val = read(root / 'evaluation' / 'val' / 'audit.json')
        if val['identity'] != run_id or not val['passed']:
            raise ValueError('A successful Validation replay audit is required before Test reporting')
    require_digest(path, result['scores_sha256'])
    historical = SOURCE / 'evaluation' / split / 'task7.npz'
    meta = read(historical.with_suffix('.json'))
    protocol = meta['protocol']
    if (protocol['task'] != TASK or protocol['smoke'] or protocol['split'] != split
            or result['native_roster_sha256'] != meta['scores_sha256']):
        raise ValueError('Unexpected official evaluation identity')
    require_digest(historical, meta['scores_sha256'])
    with np.load(historical, allow_pickle=False) as ref, np.load(path, allow_pickle=False) as data:
        limit = min(BATCH, len(ref['sample_ids'])) if smoke else len(ref['sample_ids'])
        ids, y = data['sample_ids'], data['targets']
        np.testing.assert_array_equal(ids, ref['sample_ids'][:limit])
        np.testing.assert_array_equal(y, ref['targets'][:limit])
        full = ref['branch_logits'][:limit, :, ref['view_order'].tolist().index('full')]
        baseline, rank = data['baseline_center'], data['rank_center']
        if any(x.shape != y.shape or not np.isfinite(x).all() for x in (full, baseline, rank)):
            raise ValueError('Invalid class shape or nonfinite Full logits')
        checks = {name: compare_logits(baseline[:, cols], full[:, cols], ids, CLASS_ORDER[cols]) for name, cols in
                  [('all26', slice(None)), ('old23', slice(None, -3)), ('new3', slice(-3, None))]}
        rank_old = compare_logits(rank[:, :-3], full[:, :-3], ids, CLASS_ORDER[:-3])
        aps = {a: compute_ap(z, y, protected=(a == 'protected'))
               for a, z in zip(('protected', *ARMS), (full, baseline, rank))}
        for arm in ARMS:
            recorded = [result['center']['per_class_AP'][arm][c] for c in CLASS_ORDER]
            np.testing.assert_allclose(aps[arm], recorded, rtol=0, atol=1e-8)
        # On the full official roster also check the scorer against the independently archived official metrics.
        official_full = meta['metrics']['full']['all']
        comparison = dict(history=float(aps['protected'].mean()), baseline=float(aps['baseline'].mean()),
                          rank=float(aps['rank'].mean()), max_abs_baseline_vs_archived_AP=float(
                              np.abs(aps['baseline']-aps['protected']).max()))
        if not smoke:
            np.testing.assert_allclose(aps['protected'], official_full['per_class_ap'], rtol=0, atol=1e-8)
            np.testing.assert_allclose(comparison['history'], official_full['mAP'], rtol=0, atol=1e-8)
        audit = dict(identity=run_id, split=split, scores_sha256=result['scores_sha256'],
                     historical_scores_sha256=meta['scores_sha256'], people=len(ids), images=result['images'],
                     baseline_vs_historical_logits=checks, rank_old23_vs_historical_logits=rank_old,
                     center_mAP=comparison, center_groups=result['center']['groups'],
                     new3_AP={c: {a: float(v[j]) for a, v in aps.items()} for j, c in enumerate(CLASS_ORDER[-3:], -3)},
                     formal_replay_required=not smoke, passed=smoke or checks['all26']['different'] == 0)
        if split == 'val':
            shift = shift_intervals(ids, y, data['eligible'], data, run_id['bootstrap_repetitions'])
            matched = result['shift']['groups']['new3']['identical_center_sign_in_both_arms']['four_directions_pooled']
            for name, den in [('harmed', 'center_right'), ('corrected', 'center_wrong')]:
                for a in ARMS:
                    if matched[a][name] != shift[name][a+'_events'] or matched[a][den] != shift[name]['denominator']:
                        raise ValueError('Matched cross-image shift pair counts disagree with the evaluator')
            audit['matched_new3_shifts'] = shift
    return audit


def display(audit):
    print(f"{audit['split']} | {audit['people']} people, {audit['images']} images")
    raw = audit['baseline_vs_historical_logits']['all26']
    print(f"Baseline vs protected Full: {raw['different']}/{raw['n_values']} logits differ, max |Δ| {raw['max_abs']:.6g}")
    print(f"Protected center mAP {audit['center_mAP']['history']:.4f}")
    for k, v in audit['center_groups'].items():
        lo, hi = v['paired_image_percentile95']
        print(f"{k}: baseline {v['baseline']:.4f}, rank {v['rank']:.4f}, Δ {v['rank_minus_baseline']:+.4f}, "
              f"95% [{lo:+.3f}, {hi:+.3f}]")
    for name, ap in audit['new3_AP'].items():
        print(f"{name}: {ap['baseline']:.4f} -> {ap['rank']:.4f}")
    if 'matched_new3_shifts' in audit:
        for name in ('harmed', 'corrected'):
            row = audit['matched_new3_shifts'][name]
            print(f"{name}: {row['baseline_events']} -> {row['rank_events']} / {row['denominator']}; "
                  f"Δ pp {row['delta_percentage_points']}, 95% {row['original_image_percentile95']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = verify(args.root, args.split, args.smoke)
    dest = args.root / 'evaluation' / args.split / 'audit.json'
    write_json(dest, report)
    display(report)
    if not report['passed']:
        raise SystemExit(f'Historical Full replay differs; inspect {dest} before evaluating Test or interpreting results.')
