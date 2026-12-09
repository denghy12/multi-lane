"""Match branch-seen and unseen original TRAIN images without reading predictions."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from multi_lane.track_a.runner import CLASS_ORDER, task_indices


SEED = 1
LABELS = tuple(CLASS_ORDER[index] for index in task_indices(0))
STRUCTURE = ('roster_people', 'roster_reliable_face', 'scored_people', 'scored_reliable_face')
COVARIATES = (*STRUCTURE, *(f'positive_{label}' for label in LABELS))


def _invalid_inverse(inverse, n_images):
    return (inverse.ndim != 1 or inverse.dtype.kind not in 'iu'
            or (inverse < 0).any() or (inverse >= n_images).any())


def _metadata(stage, labels=LABELS):
    ids = np.asarray(stage.image_ids)
    roster_inverse = np.asarray(stage.roster_inverse)
    roster_reliable = np.asarray(stage.roster_reliable)
    scored_inverse = np.asarray(stage.inverse)
    scored_reliable = np.asarray(stage.reliable)
    score_rows = np.asarray(stage.score_rows)
    targets = np.asarray(stage.targets)
    if (ids.ndim != 1 or not len(ids) or len(set(ids.tolist())) != len(ids)
            or _invalid_inverse(roster_inverse, len(ids)) or _invalid_inverse(scored_inverse, len(ids))
            or roster_reliable.shape != roster_inverse.shape or roster_reliable.dtype != np.bool_
            or scored_reliable.shape != scored_inverse.shape or scored_reliable.dtype != np.bool_
            or score_rows.shape != scored_inverse.shape or score_rows.dtype.kind not in 'iu'
            or (score_rows < 0).any() or (score_rows >= len(roster_inverse)).any()
            or not np.array_equal(roster_inverse[score_rows], scored_inverse)
            or not np.array_equal(roster_reliable[score_rows], scored_reliable)
            or targets.shape != (len(scored_inverse), len(labels)) or not np.isin(targets, [0, 1]).all()):
        raise ValueError('Expected a complete image roster, aligned Face flags, and binary TRAIN labels')

    n_images = len(ids)
    n_roster = np.bincount(roster_inverse, minlength=n_images)
    n_scored = np.bincount(scored_inverse, minlength=n_images)
    if not np.array_equal(n_roster, stage.counts) or (n_scored == 0).any():
        raise ValueError('Each matched image must have all roster rows and at least one scored person')
    positives = np.zeros((n_images, len(labels)), dtype=np.int64)
    np.add.at(positives, scored_inverse, targets.astype(np.int64))
    counts = np.column_stack((n_roster, np.bincount(roster_inverse[roster_reliable], minlength=n_images),
                              n_scored, np.bincount(scored_inverse[scored_reliable], minlength=n_images)))
    return np.column_stack((counts, positives)), scored_inverse, n_scored


def _by_image(exposure, scored_inverse, n_scored):
    exposure = np.asarray(exposure)
    if exposure.dtype != np.bool_:
        raise ValueError('Exposure must be a boolean vector in scored-person or original-image order')
    # When those lengths coincide, the archive still declares scored-person order.
    if exposure.shape == scored_inverse.shape:
        seen = np.bincount(scored_inverse[exposure], minlength=len(n_scored))
        if ((seen > 0) & (seen != n_scored)).any():
            raise ValueError('All people on an original image must have the same exposure role')
        return seen > 0
    if exposure.shape == n_scored.shape:
        return exposure
    raise ValueError('Exposure vector does not align with scored people or original images')


def _stable_order(rows, ids):
    def key(index):
        image = ids[index]
        return sha256(f'd9-cls-exposure:{SEED}:{image}'.encode()).digest(), image

    return np.array(sorted(rows, key=key), dtype=np.int64)


def _assign(values, unseen, seen):
    incoming, candidates = values[unseen], values[seen]
    shape = (len(unseen), len(seen))
    structural = np.zeros(shape, dtype=np.int64)
    labels = np.zeros(shape, dtype=np.int64)
    for column in range(values.shape[1]):
        difference = abs(incoming[:, column, None] - candidates[None, :, column])
        if column < len(STRUCTURE):
            structural += difference
        else:
            labels += difference
    l1 = structural + labels
    n_pairs = min(shape)
    joint_cost = n_pairs * int(l1.max()) + 1
    structure_cost = (n_pairs + 1) * joint_cost
    costs = l1 + joint_cost * (l1 != 0) + structure_cost * (structural != 0)
    rows, columns = linear_sum_assignment(costs)
    assignment = zip(unseen[rows].tolist(), seen[columns].tolist())
    return np.asarray(sorted(assignment), dtype=np.int64)


def _subset(stage, selected):
    keep = np.zeros(len(stage.image_ids), dtype=bool)
    keep[selected] = True
    image_index = torch.from_numpy(np.cumsum(keep) - 1)
    keep = torch.from_numpy(keep)
    roster_keep = keep[stage.roster_inverse]
    scored_keep = keep[stage.inverse]
    roster_index = roster_keep.long().cumsum(dim=0) - 1
    indices = roster_index[stage.score_rows[scored_keep]]
    new_inverse = image_index[stage.inverse[scored_keep]]
    new_roster_inverse = image_index[stage.roster_inverse[roster_keep]]
    if not torch.equal(new_roster_inverse[indices], new_inverse):
        raise RuntimeError('Source subsets no longer agree on scored image owners')
    return replace(stage, cls=stage.cls[roster_keep], roster_reliable=stage.roster_reliable[roster_keep],
                   roster_inverse=new_roster_inverse, score_rows=indices, targets=stage.targets[scored_keep],
                   reliable=stage.reliable[scored_keep], inverse=new_inverse,
                   branch_logits=stage.branch_logits[scored_keep], image_ids=stage.image_ids[keep.numpy()],
                   sample_ids=stage.sample_ids[scored_keep.numpy()], roster_ids=stage.roster_ids[roster_keep.numpy()],
                   counts=stage.counts[keep.numpy()])


def _group_summary(values, labels=LABELS):
    totals = [int(value) for value in values.sum(axis=0)]
    result = dict(images=len(values), **dict(zip(STRUCTURE, totals[:len(STRUCTURE)])),
                  positives=dict(zip(labels, totals[len(STRUCTURE):])))
    result['positive_person_rates'] = {name: value / result['scored_people'] for name, value in result['positives'].items()}
    return result


def match_roles(stage, exposure, labels=LABELS):
    """Build equally sized seen/unseen groups and a paired original-image audit."""
    if stage.identity.get('split') != 'train':
        raise ValueError('Exposure matching may only read TRAIN metadata')
    values, scored_inverse, n_scored = _metadata(stage, labels)
    roles = _by_image(exposure, scored_inverse, n_scored)
    ids = stage.image_ids
    seen = _stable_order(np.flatnonzero(roles), ids)
    unseen = _stable_order(np.flatnonzero(~roles), ids)
    smoke = bool(stage.identity.get('smoke', False))
    if not len(seen) or not len(unseen) or (not smoke and len(seen) < len(unseen)):
        raise ValueError('Both exposure roles are required, and formal matching must keep every unseen original')

    pairs = _assign(values, unseen, seen)
    if len(pairs) != min(len(unseen), len(seen)):
        raise RuntimeError('Incomplete one-to-one exposure assignment')
    matched_unseen, matched_seen = pairs.T
    groups = {'seen': _subset(stage, matched_seen), 'unseen': _subset(stage, matched_unseen)}
    if set(groups['seen'].image_ids) & set(groups['unseen'].image_ids):
        raise RuntimeError('A matched original appeared in both groups')

    seen_values, unseen_values = values[matched_seen], values[matched_unseen]
    seen_summary, unseen_summary = _group_summary(seen_values, labels), _group_summary(unseen_values, labels)
    diff = seen_values - unseen_values
    absolute = abs(diff)
    count = len(STRUCTURE)
    covariates = (*STRUCTURE, *(f"positive_{name}" for name in labels))
    balance = dict(
        exact_structure_pairs=int((absolute[:, :count] == 0).all(axis=1).sum()),
        exact_label_count_pairs=int((absolute[:, count:] == 0).all(axis=1).sum()),
        exact_all_pairs=int((absolute == 0).all(axis=1).sum()),
        seen_minus_unseen_total=dict(zip(covariates, diff.sum(axis=0).tolist())),
        mean_pair_abs_difference=dict(zip(covariates, absolute.mean(axis=0).tolist())),
        max_pair_abs_difference=dict(zip(covariates, absolute.max(axis=0).tolist())),
        seen_minus_unseen_positive_person_rate={
            name: seen_summary['positive_person_rates'][name] - unseen_summary['positive_person_rates'][name]
            for name in labels
        },
    )
    report = dict(
        seed=SEED, split='train', smoke=smoke, covariates=list(covariates),
        objective=['maximize exact roster and Face counts', 'maximize exact all-covariate pairs',
                   'minimize total absolute count differences'],
        pools={'seen_images': len(seen), 'unseen_images': len(unseen), 'selected_pairs': len(pairs),
               'discarded_unseen_images': len(unseen) - len(pairs)},
        seen=seen_summary, unseen=unseen_summary, balance=balance,
        pairs=[dict(seen_image_id=str(ids[s]), unseen_image_id=str(ids[u]),
                    seen_counts=values[s].tolist(), unseen_counts=values[u].tolist()) for u, s in pairs],
    )
    return groups, report
