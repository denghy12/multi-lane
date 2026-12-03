"""Compare a common original-image action with a separate action for every scored person."""
import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER, average_precision
from scripts.emotic.d9_direction_permutation import batch_map


EPS = 1e-12


def image_means(matrix, owners, counts):
    sums = np.zeros((len(counts), *matrix.shape[1:]), dtype=np.float64)
    np.add.at(sums, owners, matrix)
    return sums / counts.reshape((-1,) + (1,) * (matrix.ndim - 1))


def change_counts(change):
    return dict(improved=int((change > EPS).sum()), harmed=int((change < -EPS).sum()),
                tied=int((np.abs(change) <= EPS).sum()))


def subgroup(rows, scored_n, global_gain, gains, mixed, rng, draws):
    size = int(rows.sum())
    if size == 0:
        return dict(images=0, scored_people=0)
    values = gains[rows]
    avg = values.mean(0)
    # Each row contains the three comparisons for the same original.
    distribution = np.asarray([values[rng.integers(size, size=size)].mean(0) for _ in range(draws)])
    ci = np.quantile(distribution, [.025, .975], axis=0)
    keys = ('person_gain', 'image_gain', 'sharing_cost')
    return dict(images=size, scored_people=int(scored_n[rows].sum()),
                **{key: float(value) for key, value in zip(keys, avg)},
                bootstrap_95={key: ci[:, i].tolist() for i, key in enumerate(keys)},
                retained_fraction=float(avg[1] / avg[0]) if avg[0] > EPS else None,
                global_gain=float(global_gain[rows].mean()),
                image_oracle_change=change_counts(values[:, 1]),
                positive_sharing_cost=int((values[:, 2] > EPS).sum()),
                mixed_person_outcomes=int(mixed[rows].sum()))


def metric_row(logits, labels, mean_bce):
    probs = torch.from_numpy(logits).float().sigmoid().numpy()
    ap = {name: 100. * average_precision(score, y)
          for name, score, y in zip(CLASS_ORDER, probs.T, labels.T)}
    return dict(image_bce=float(mean_bce), mAP=float(batch_map(logits[None], labels)[0]), class_AP=ap)


def swap_actions(logits, labels, owners, patterns, losses, choices, rng, repeats):
    groups = {}
    for i, pattern in enumerate(patterns):
        groups.setdefault(pattern, []).append(i)
    eligible = [np.asarray(group) for group in groups.values() if len(group) > 1]
    indices = np.arange(len(choices))
    people = np.arange(len(owners))
    donors = np.tile(indices, (repeats, 1))
    scores = []
    bces = []
    for assignment in donors:
        for group in eligible:
            cycle = rng.permutation(group)
            assignment[cycle] = np.roll(cycle, 1)
        actions = choices[assignment]
        scores.append(float(batch_map(logits[people, actions[owners]][None], labels)[0]))
        bces.append(float(losses[indices, actions].mean()))
    return dict(repeats=repeats, movable_images=sum(map(len, eligible)),
                mAP_mean=float(np.mean(scores)), image_bce_mean=float(np.mean(bces)),
                mAP_each=scores, image_bce_each=bces), donors


def evaluate_actions(logits, labels, image_ids, reliable, *, complete_patterns=None, global_action=None,
                     seed=1, n_swaps=20, n_bootstrap=400):
    """Input rows are people, including repeat image IDs. Action zero is the fixed anchor.

    For TRAIN, global_action=None estimates one action by mean TRAIN image BCE.
    On held-out splits supply that exact index. Only oracle and oracle-donor actions use
    evaluation labels. Losses weight emotions within person and scored people within image equally.
    """
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels)
    image_ids = np.asarray(image_ids)
    reliable = np.asarray(reliable)
    if logits.ndim != 3 or min(logits.shape) <= 0:
        raise ValueError('Expected nonempty person x action x class logits')
    n, k, c = logits.shape
    if (labels.shape != (n, c) or not np.isin(labels, [0, 1]).all() or not np.isfinite(logits).all()
            or image_ids.shape != (n,) or reliable.shape != (n,) or reliable.dtype != np.bool_
            or n_swaps < 1 or n_bootstrap < 1 or c > len(CLASS_ORDER)):
        raise ValueError('Invalid person arrays, labels, scores, or draw counts')
    originals, owners, scored_n = np.unique(image_ids, return_inverse=True, return_counts=True)
    person_groups = np.split(np.argsort(owners, kind='stable'), np.cumsum(scored_n)[:-1])
    if complete_patterns is None:
        patterns = [tuple(reliable[group]) for group in person_groups]
    else:
        patterns = [tuple(complete_patterns[key]) for key in originals]
        for pattern, group in zip(patterns, person_groups):
            if (not set(pattern).issubset({False, True})
                    or sum(pattern) < reliable[group].sum()
                    or len(pattern) - sum(pattern) < (~reliable[group]).sum()):
                raise ValueError('Scored Face availability disagrees with complete roster')
    roster_n = np.asarray([len(pattern) for pattern in patterns])
    people = np.arange(n)
    images = np.arange(len(originals))
    # logaddexp(0, signed logit) avoids cancellation at very confident correct predictions.
    signs = np.where(labels == 1, -1., 1.)
    losses = np.logaddexp(0., logits * signs[:, None, :]).mean(axis=2)
    image_losses = image_means(losses, owners, scored_n)
    if global_action is None:
        global_action = int(np.argmin(image_losses.mean(axis=0)))
    if not isinstance(global_action, (int, np.integer)) or not 0 <= global_action < k:
        raise ValueError('Invalid TRAIN global action')
    global_action = int(global_action)
    person_action = losses.argmin(axis=1)
    image_action = image_losses.argmin(axis=1)
    person_bce = image_means(losses[people, person_action], owners, scored_n)
    shared_bce = image_losses[images, image_action]
    person_gain = image_losses[:, 0] - person_bce
    image_gain = image_losses[:, 0] - shared_bce
    cost = shared_bce - person_bce
    if min(cost.min(), image_gain.min(), person_gain.min()) < -EPS:
        raise ValueError('BCE ordering failed (check fixed action and oracle aggregation)')
    single = scored_n[owners] == 1
    np.testing.assert_array_equal(image_action[owners[single]], person_action[single])
    np.testing.assert_array_equal(person_bce[scored_n == 1], shared_bce[scored_n == 1])
    shared_person_gain = losses[:, 0] - losses[people, image_action[owners]]
    low = np.full(len(images), np.inf)
    high = np.full(len(images), -np.inf)
    np.minimum.at(low, owners, shared_person_gain)
    np.maximum.at(high, owners, shared_person_gain)
    mixed = (low < -EPS) & (high > EPS)
    gain_table = np.column_stack((person_gain, image_gain, cost))
    global_gain = image_losses[:, 0] - image_losses[:, global_action]
    masks = dict(all=np.ones(len(images), dtype=bool), roster_single=roster_n == 1,
                 roster_multi=roster_n > 1, scored_single=scored_n == 1, scored_multi=scored_n > 1)
    bootstrap_rng = np.random.default_rng(seed)
    groups = {name: subgroup(mask, scored_n, global_gain, gain_table, mixed, bootstrap_rng, n_bootstrap)
              for name, mask in masks.items()}
    choices = {'fixed': np.zeros(n, dtype=int), 'train_global': np.full(n, global_action),
               'image_oracle': image_action[owners], 'person_oracle': person_action}
    methods = {name: metric_row(logits[people, action], labels,
                                image_means(losses[people, action], owners, scored_n).mean())
               for name, action in choices.items()}
    swap, donors = swap_actions(logits, labels, owners, patterns, image_losses, image_action,
                                np.random.default_rng(seed), n_swaps)
    # Illustration chosen reproducibly near median sharing cost among images with mixed outcomes.
    example = None
    if mixed.any():
        eligible = images[mixed]
        i = eligible[np.argmin(np.abs(cost[eligible] - np.median(cost[eligible])))]
        person_rows = person_groups[i]
        example = dict(image_id=originals[i].item(), person_rows=person_rows.tolist(),
                       shared_action=int(image_action[i]), person_actions=person_action[person_rows].tolist(),
                       individual_gains_with_shared_action=shared_person_gain[person_rows].tolist(),
                       individual_oracle_gains=(losses[person_rows, 0]
                                                - losses[person_rows, person_action[person_rows]]).tolist())
    summary = dict(global_action=global_action, methods=methods, groups=groups, swap=swap,
                   n_bootstrap=n_bootstrap, seed=seed, action_count=k,
                   shared_action_counts=np.bincount(image_action, minlength=k).tolist(),
                   person_action_counts=np.bincount(person_action, minlength=k).tolist(),
                   mixed_example=example)
    arrays = dict(image_ids=originals, inverse=owners, roster_n=roster_n, scored_n=scored_n,
                  person_loss=losses, image_loss=image_losses, image_action=image_action,
                  person_action=person_action, person_gain=person_gain, image_gain=image_gain,
                  sharing_cost=cost, swap_donors=donors)
    return summary, arrays
