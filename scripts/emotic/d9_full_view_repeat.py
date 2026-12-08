"""Cross-stage recurrence and a margin-matched check of the final-stage ranking overlap."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.emotic.d9_full_view_rank import load_stage
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.evaluate_d9_relation import write_json
from multi_lane.track_a.runner import CLASS_ORDER


VIEWS = ('flip', 'left', 'right', 'up', 'down')


def people(ids, target):
    owners = np.array([group_key(person, 'val') for person in ids])
    pos, neg = np.flatnonzero(target), np.flatnonzero(target == 0)
    return pos, neg, owners[pos, None] != owners[neg]


def difference(values, pos, neg):
    return values[pos, None] - values[neg]


def recurrence(prev, cur):
    ids0, y0, z0 = prev
    ids1, y1, z1 = cur
    if len(set(ids0)) != len(ids0) or len(set(ids1)) != len(ids1):
        raise ValueError('Nonunique person IDs')
    ids, a, b = np.intersect1d(ids0, ids1, return_indices=True)
    width = y0.shape[1]
    y = y0[a]
    np.testing.assert_array_equal(y, y1[b, :width])
    z0 = {k: v[a] for k, v in z0.items()}
    z1 = {k: v[b, :width] for k, v in z1.items()}
    delta = np.abs(z0['center'] - z1['center'])
    changed = {k: float(np.mean(z0[k] != z1[k])) for k in ('center', *VIEWS)}
    by_view = {k: dict(base_right_both=0, harmed_first=0, harmed_second=0, harmed_both=0) for k in VIEWS}
    examples = {}
    for c in range(width):
        pos, neg, keep = people(ids, y[:, c])
        centers = [difference(z['center'][:, c], pos, neg) for z in (z0, z1)]
        right = keep & (centers[0] > 0) & (centers[1] > 0)
        for k, total in by_view.items():
            old = right & (difference(z0[k][:, c], pos, neg) < 0)
            new = right & (difference(z1[k][:, c], pos, neg) < 0)
            both = old & new
            for key, arr in [('base_right_both', right), ('harmed_first', old),
                             ('harmed_second', new), ('harmed_both', both)]:
                total[key] += int(arr.sum())
            if k not in examples and np.any(both):
                i,j = np.unravel_index(both.argmax(), both.shape)
                pp, nn = pos[i], neg[j]
                examples[k] = dict(emotion=CLASS_ORDER[c], positive_id=str(ids[pp]), negative_id=str(ids[nn]),
                                   logits_positive_negative={f'{stage}_{view}': z[view][[pp,nn],c].tolist()
                                       for stage,z in (('previous',z0),('current',z1))
                                       for view in ('center', k)})
    return dict(common_people=len(ids), shared_classes=width, fractions_logits_different=changed,
                max_center_logit_change=float(delta.max()), pooled_cross_image_pairs=by_view, examples=examples)


def margin_overlap(stage):
    ids, labels, scores = stage
    counts = {k: dict(ensemble_fixes=0, joint_fixes=0, expected_joint_fixes=0., matched_ensemble_fixes=0,
                      all_joint_on_matched=0) for k in VIEWS}
    for c in range(labels.shape[1]):
        pos, neg, keep = people(ids, labels[:, c])
        base = difference(scores['center'][:, c], pos, neg)
        wrong = keep & (base < 0)
        if not np.any(wrong):
            continue
        gap = -base[wrong]
        bins = np.searchsorted(np.unique(np.quantile(gap, np.arange(1,10)/10)), gap, side='left')
        repaired = difference(scores['ensemble'][:,c], pos, neg)[wrong] > 0
        for k, rec in counts.items():
            improves = difference(scores[k][:,c], pos, neg)[wrong] > 0
            rec['ensemble_fixes'] += int(repaired.sum())
            rec['joint_fixes'] += int(np.sum(improves & repaired))
            for b in np.unique(bins):
                select = bins == b
                case = select & repaired
                controls = select & ~repaired
                if not np.any(controls):
                    continue
                rec['matched_ensemble_fixes'] += int(case.sum())
                rec['all_joint_on_matched'] += int(np.sum(improves & case))
                rec['expected_joint_fixes'] += float(case.sum() * improves[controls].mean())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    root=parser.parse_args().root
    first = load_stage(root, 1)
    out = {}
    for task in range(2,8):
        second = load_stage(root, task)
        out[f'{task-1}_to_{task}'] = recurrence(first, second)
        first = second
    write_json(root/'repeat.json', dict(adjacent_stages=out, task7_margin_overlap=margin_overlap(first),
               notes='Strict raw-logit reversals between people on different original images. Controls are unrepaired baseline-wrong pairs in the same emotion and baseline error-margin decile. Mask and people intersect for each adjacent comparison.'))


if __name__ == '__main__':
    main()
