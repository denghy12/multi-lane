"""Score complete-image decisions against Task 0 labels on the original scored roster."""
import numpy as np

from scripts.emotic.d9_action_gain_eval import donor_indices
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_oracle_metrics import image_means, metric_row


def evaluate(block, decision, shared, draws):
    greedy, switched = decision['greedy'], decision['switched']
    ids = block['image_ids']
    roster_scores = np.asarray(block['roster_logits'])
    people = np.arange(len(block['labels']))
    images = np.arange(len(ids))
    owners = block['inverse']
    y = block['labels']
    z = roster_scores[block['score_rows']]
    np.testing.assert_allclose(z, block['logits'], atol=1e-10, rtol=0)
    counts = np.bincount(owners, minlength=len(ids))
    true_loss = image_means(np.logaddexp(0., z * np.where(y == 1, -1., 1.)[:, None]).mean(2), owners, counts)
    np.testing.assert_allclose(true_loss, block['image_loss'], atol=1e-12, rtol=0)
    oracle = true_loss.argmin(1)
    actions = dict(fixed=np.zeros(len(ids), int), shared=np.full(len(ids), shared, int),
                   greedy=greedy, policy=switched, oracle=oracle)
    logits = {key: z[people, a[owners]] for key, a in actions.items()}
    losses = {key: true_loss[images, a] for key, a in actions.items()}
    logits['direct_q'] = decision['q_logits'][block['score_rows']]
    q_bce = np.logaddexp(0., logits['direct_q'] * np.where(y == 1, -1., 1.)).mean(1)
    losses['direct_q'] = image_means(q_bce, owners, counts)
    methods = {k: metric_row(out, y, losses[k].mean()) for k, out in logits.items()}
    patterns = [tuple(x) for x in np.split(block['roster_reliable'], np.cumsum(block['roster_n'])[:-1])]
    donors = donor_indices(patterns)
    swaps, borrowed_predictions, borrowed_losses = {}, {}, {}
    for key in ('policy', 'greedy', 'oracle'):
        borrowed = actions[key][donors]
        outputs = z[people[None, :], borrowed[:, owners]]
        group_loss = true_loss[images[None, :], borrowed]
        scores = batch_map(outputs, y)
        swaps[key] = dict(mAP_mean=float(scores.mean()), image_bce_mean=float(group_loss.mean()),
                          mAP_each=scores.tolist(), image_bce_each=group_loss.mean(1).tolist())
        if key in ('policy', 'greedy'):
            borrowed_predictions[key] = outputs
            borrowed_losses[key] = group_loss
    intervals = {}
    rng = np.random.default_rng(1)
    groups = np.split(np.argsort(owners, kind='stable'), np.cumsum(counts)[:-1])
    sample_draws = [rng.integers(len(ids), size=len(ids)) for _ in range(draws)]
    for key in ('policy', 'greedy'):
        diff = []
        predictions = np.concatenate((np.stack([logits[k] for k in (key,'fixed','shared')]),
                                      borrowed_predictions[key]))
        for sample in sample_draws:
            idx = np.concatenate([groups[g] for g in sample])
            scores = batch_map(predictions[:, idx], y[idx])
            own = losses[key][sample].mean()
            diff.append([scores[0]-scores[1],scores[0]-scores[2],scores[0]-scores[3:].mean(),
                         own-losses['fixed'][sample].mean(),own-losses['shared'][sample].mean(),
                         own-borrowed_losses[key][:,sample].mean()])
        names = ('mAP_minus_fixed','mAP_minus_shared','mAP_minus_swap',
                 'BCE_minus_fixed','BCE_minus_shared','BCE_minus_swap')
        intervals[key] = dict(zip(names, np.quantile(diff,[.025,.975],axis=0).T.tolist()))
    usage = {}
    for key in ('policy','greedy'):
        changed = actions[key] != shared
        gain = losses['shared'] - losses[key]
        # No-op Face changes on a recipient without a face are ties.
        usage[key] = dict(kept_shared=int((~changed).sum()), changes=int(changed.sum()),
                          wins=int((gain[changed] > 1e-12).sum()), harms=int((gain[changed] < -1e-12).sum()),
                          ties=int((np.abs(gain[changed]) <= 1e-12).sum()),
                          mean_actual_gain=float(gain[changed].mean()) if changed.any() else None,
                          frequencies=np.bincount(actions[key], minlength=17).tolist())
    ranked = np.argsort(-decision['estimated_gain'], kind='stable')
    gain = losses['shared'] - losses['greedy']
    gain_quartiles = []
    for rows in np.array_split(ranked, 4):
        if len(rows):
            gain_quartiles.append(dict(images=len(rows), predicted=float(decision['estimated_gain'][rows].mean()),
                                       actual=float(gain[rows].mean()), improved=int((gain[rows] > 1e-12).sum()),
                                       harmed=int((gain[rows] < -1e-12).sum())))
    summary = dict(images=len(ids), people=len(y), full_roster=len(roster_scores),
                   greedy_gain_quartiles_descending=gain_quartiles, methods=methods, swaps=swaps,
                   intervals=intervals, usage=usage, movable=int((donors[0] != images).sum()))
    # These are final evaluation predictions; inference never reads them.
    arrays = dict(image_ids=ids, sample_ids=block['sample_ids'], labels=y, inverse=owners,
                  **{f'{k}_logits': v for k,v in logits.items()})
    for key, v in logits.items():
        independent = np.logaddexp(0., v * np.where(y == 1,-1.,1.)).mean(1)
        replay = np.bincount(owners, weights=independent) / counts
        np.testing.assert_allclose(replay, losses[key], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.mean(list(methods[key]['class_AP'].values())),
                                   methods[key]['mAP'], atol=1e-8, rtol=0)
    return summary, arrays
