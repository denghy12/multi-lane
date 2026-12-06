"""Evaluate three fixed-roster Task 0 predictions and their changes in emotion ranking."""

import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_oracle_metrics import image_means, metric_row


METHODS = ('baseline', 'hard', 'soft')
PAIRS = (('hard', 'baseline'), ('soft', 'hard'), ('soft', 'baseline'))


def _ranking_changes(before, after, labels):
    """Count every positive-negative person pair once, including ties as their own state."""
    positive = labels == 1
    negative = ~positive
    old_positive, new_positive = before[positive], after[positive]
    old_negative, new_negative = before[negative], after[negative]
    counts = np.zeros((3, 3), dtype=np.int64)
    # Limit temporary storage for common emotions with many positive-negative pairs.
    for start in range(0, len(old_positive), 128):
        stop = start + 128
        old = np.sign(old_positive[start:stop, None] - old_negative).astype(np.int8) + 1
        new = np.sign(new_positive[start:stop, None] - new_negative).astype(np.int8) + 1
        counts += np.bincount((3 * old + new).ravel(), minlength=9).reshape(3, 3)
    pairs = int(positive.sum() * negative.sum())
    if counts.sum() != pairs:
        raise ValueError('Incomplete positive-negative pair census')
    return dict(pairs=pairs, corrected=int(counts[0, 2]), broken=int(counts[2, 0]),
                wrong_to_tie=int(counts[0, 1]), tie_to_right=int(counts[1, 2]),
                right_to_tie=int(counts[2, 1]), tie_to_wrong=int(counts[1, 0]),
                unchanged=int(counts.trace()), tied_before=int(counts[1].sum()),
                tied_after=int(counts[:, 1].sum()))


def evaluate(block, predictions, draws=400, *, method_names=METHODS, pairs=PAIRS):
    labels = np.asarray(block['labels'])
    ids = np.asarray(block['image_ids'])
    sample_ids = np.asarray(block['sample_ids'])
    owners = np.asarray(block['inverse'])
    score_rows = np.asarray(block['score_rows'])
    if (set(predictions) != set(method_names) or labels.shape != (len(sample_ids), 5) or
            not np.isin(labels, [0, 1]).all() or len(np.unique(sample_ids)) != len(sample_ids) or
            len(np.unique(ids)) != len(ids) or not len(ids) or owners.shape != (len(labels),) or
            owners.dtype.kind not in 'iu' or not np.array_equal(np.unique(owners), np.arange(len(ids))) or
            draws < 1):
        raise ValueError('Expected paired methods on the same complete Task 0 scoring roster')
    np.testing.assert_array_equal(np.asarray(block['roster_ids'])[score_rows], sample_ids)
    np.testing.assert_array_equal(np.asarray(block['roster_inverse'])[score_rows], owners)

    logits = np.stack([np.asarray(predictions[name], dtype=np.float64) for name in method_names])
    if logits.shape != (len(method_names), len(labels), 5) or not np.isfinite(logits).all():
        raise ValueError('All methods must return five finite logits per scored person')
    # Use the same float32 sigmoid as the official AP, including ties from saturation.
    probabilities = torch.from_numpy(logits).float().sigmoid().double().numpy()
    counts = np.bincount(owners, minlength=len(ids))
    image_loss = np.stack([image_means(np.logaddexp(0., np.where(labels, -z, z)).mean(1),
                                       owners, counts) for z in logits])
    methods = {name: metric_row(logits[i], labels, image_loss[i].mean())
               for i, name in enumerate(method_names)}
    for method in methods.values():
        np.testing.assert_allclose(np.mean(list(method['class_AP'].values())), method['mAP'], atol=1e-8, rtol=0)

    # Sampling original IDs retains all scored people on each drawn image, including duplicates.
    groups = np.split(np.argsort(owners, kind='stable'), np.cumsum(counts)[:-1])
    rng = np.random.default_rng(1)
    bootstrap = np.empty((draws, len(method_names), 2))
    for draw in range(draws):
        originals = rng.integers(len(ids), size=len(ids))
        people = np.concatenate([groups[i] for i in originals])
        bootstrap[draw, :, 0] = batch_map(logits[:, people], labels[people])
        bootstrap[draw, :, 1] = image_loss[:, originals].mean(1)

    comparisons = {}
    for new, old in pairs:
        new_idx, old_idx = method_names.index(new), method_names.index(old)
        deltas = bootstrap[:, new_idx] - bootstrap[:, old_idx]
        low, high = np.quantile(deltas, [.025, .975], axis=0)
        metrics = {}
        for column, key in enumerate(('mAP', 'image_bce')):
            metrics[key] = dict(delta=methods[new][key] - methods[old][key],
                                ci95=[float(low[column]), float(high[column])])
        per_class = {}
        for col, name in enumerate(CLASS_ORDER[:5]):
            before, after = probabilities[[old_idx, new_idx], :, col]
            pp_change = 100. * (after - before)
            per_class[name] = dict(probability_mean_change_pp=float(pp_change.mean()),
                                   probability_mean_abs_change_pp=float(np.abs(pp_change).mean()),
                                   logit_mean_abs_change=float(np.abs(logits[new_idx, :, col] -
                                                                      logits[old_idx, :, col]).mean()),
                                   AP_delta=methods[new]['class_AP'][name] - methods[old]['class_AP'][name],
                                   ranking=_ranking_changes(before, after, labels[:, col]))
        comparisons[f'{new}_minus_{old}'] = dict(metrics=metrics, per_class=per_class)
    return dict(images=len(ids), people=len(labels), bootstrap_draws=draws, bootstrap_seed=1,
                methods=methods, comparisons=comparisons)
