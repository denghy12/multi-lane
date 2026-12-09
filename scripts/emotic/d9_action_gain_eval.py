"""Apply TRAIN-locked action scores to archived Task 0 people and evaluate by original."""
import json
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER, average_precision
from scripts.emotic.d9_a_eight_eval import require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import gate_groups
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_oracle_metrics import EPS, change_counts, image_means, metric_row


ORACLE_DIR = Path('../multi-lane-main-d9-shared-action-oracle/output/d9_shared_action_oracle/seed1/formal')


def read_json(path):
    return json.loads(path.read_text())


def select(scores, have_face, face_actions):
    """Choose from 17 expected gains or preferences; fixed wins a zero tie."""
    scores = np.asarray(scores)
    if (scores.shape != (len(have_face), len(face_actions)) or scores.shape[1] != 17
            or not np.isfinite(scores).all() or not (scores[:, 0] == 0).all()):
        raise ValueError('Expected 17 finite action scores with a literal zero fixed reference')
    allowed = have_face[:, None] | ~face_actions[None, :]
    return np.where(allowed, scores, -np.inf).argmax(1)


def donor_indices(patterns):
    n = len(patterns)
    groups = gate_groups(patterns)
    donors = np.tile(np.arange(n), (20, 1))
    rng = np.random.default_rng(1)
    for arr in donors:
        for group in groups:
            cycle = rng.permutation(group)
            arr[cycle] = np.roll(cycle, 1)
    return donors


def load_archived(oracle_dir, split, image_ids, smoke):
    source = Path(oracle_dir)
    if split not in ('val', 'test') or (smoke and split == 'test'):
        raise ValueError('Expected held-out evaluations; smoke only uses Validation')
    history = read_json(source / f'{split}_summary.json')
    path = source / f'{split}_predictions.npz'
    require_digest(path, history['prediction_sha256'])
    global_action = read_json(source / 'train_lock.json')['global_action']
    if global_action != history['global_action']:
        raise ValueError('Historical single candidate differs from TRAIN lock')
    with np.load(path, allow_pickle=False) as old:
        rows = np.isin(old['image_ids'], image_ids)
        if not smoke and not rows.all():
            raise ValueError('The formal evaluation requires the complete archive')
        selected = old['image_ids'][rows]
        np.testing.assert_array_equal(selected, image_ids)
        person_keep = rows[old['inverse']]
        inv = np.cumsum(rows) - 1
        owners = inv[old['inverse'][person_keep]]
        np.testing.assert_array_equal(selected[owners], old['person_image_ids'][person_keep])
        roster_parts = np.split(old['roster_reliable'], old['roster_n'].cumsum()[:-1])
        patterns = [tuple(roster_parts[i]) for i in np.flatnonzero(rows)]
        donors = donor_indices(patterns)
        if not smoke:
            np.testing.assert_array_equal(old['swap_donors'], donors)
            np.testing.assert_array_equal(old['pca128_swap_donors'], donors)
        arrays = {name: old[name][person_keep] for name in ('logits', 'labels', 'sample_ids', 'pca128')}
        arrays.update(image_loss=old['image_loss'][rows], image_action=old['image_action'][rows],
                      action_names=old['action_names'], have_face=np.asarray([any(p) for p in patterns]),
                      inverse=owners, scored_n=old['scored_n'][rows], donors=donors)
    return arrays, global_action, history


def diagnostics(gains, score, action, gain_units, scored_n):
    rows = np.arange(len(action))
    used = action > 0
    picked = gains[rows, action]
    active = picked[used]
    pos, neg = active[active > EPS], active[active < -EPS]
    result = dict(selected=int(used.sum()), selected_fraction=float(used.mean()),
                  action_histogram=np.bincount(action, minlength=gains.shape[1]).tolist(),
                  selected_outcomes=change_counts(active),
                  actual_gain_mean=float(picked.mean()),
                  selected_actual_gain=float(active.mean()) if active.size else None,
                  mean_gain_on_wins=float(pos.mean()) if pos.size else None,
                  mean_loss_on_harms=float(-neg.mean()) if neg.size else None)
    result['actual_gain_by_scored_people'] = {
        key: (float(picked[mask].mean()) if mask.any() else None)
        for key, mask in [('one', scored_n == 1), ('multiple', scored_n > 1)]}
    if gain_units:
        confidence = score[rows, action]
        # The ranking includes fixed decisions at exactly zero predicted gain.
        order = np.argsort(confidence, kind='stable')
        result['mean_predicted_selected_gain'] = float(confidence[used].mean()) if used.any() else None
        result['calibration_quartiles_low_to_high'] = [
            dict(images=len(idx), predicted=float(confidence[idx].mean()), actual=float(picked[idx].mean()),
                 outcomes=change_counts(picked[idx]))
            for idx in np.array_split(order, 4) if len(idx)]
    return result


def bootstrap(logits, image_losses, owners, labels, deployed, primary_swaps, draws):
    """Sample complete originals, retaining all people and the same donor assignments for each draw."""
    names = ['fixed'] + list(deployed) + ['image_oracle']
    base = np.stack([logits[k] for k in names])
    loss = np.stack([image_losses[k] for k in names])
    swap_logits, swap_losses = primary_swaps
    all_logits = np.concatenate((base, swap_logits))
    members = np.split(np.argsort(owners, kind='stable'), np.cumsum(np.bincount(owners))[:-1])
    rng = np.random.default_rng(1)
    differences = {key: [] for key in deployed}
    for _ in range(draws):
        images = rng.integers(len(members), size=len(members))
        people = np.concatenate([members[i] for i in images])
        scores = batch_map(all_logits[:, people], labels[people])
        bce = loss[:, images].mean(1)
        for i, key in enumerate(deployed, start=1):
            values = [scores[i] - scores[0], bce[0] - bce[i]]
            if key == 'gain':
                values.extend([scores[i] - scores[len(names):].mean(), swap_losses[:, images].mean() - bce[i]])
            differences[key].append(values)
    keys = ('mAP_minus_fixed', 'bce_gain_over_fixed', 'mAP_minus_swap_mean', 'bce_gain_over_swap_mean')
    return {name: dict(zip(keys, np.quantile(values, [.025, .975], axis=0).T.tolist()))
            for name, values in differences.items()}


def evaluate_split(split, image_ids, predictions, *, oracle_dir=ORACLE_DIR, smoke=False, draws=400, choices=None):
    """Each prediction is keyed by a split's sorted original IDs. Positive choices are made without labels."""
    if not {'gain', 'control'} <= predictions.keys() <= {'gain', 'control', 'exact'} or draws < 1:
        raise ValueError('Expected gain and control rules and optional exact-menu rule')
    source, global_action, history = load_archived(oracle_dir, split, image_ids, smoke)
    loss = source['image_loss']
    owners, labels, person_logits = source['inverse'], source['labels'], source['logits']
    rows, people = np.arange(len(image_ids)), np.arange(len(owners))
    names = source['action_names']
    face_actions = np.char.startswith(names, 'face_')
    if names[0] != 'fixed' or face_actions.sum() != 8:
        raise ValueError('Unexpected archived action menu')
    selected = {name: select(s, source['have_face'], face_actions) for name, s in predictions.items()}
    if choices is not None:
        if set(choices) != set(selected):
            raise ValueError('Missing locked actions')
        for name, a in selected.items():
            np.testing.assert_array_equal(a, choices[name])
    # Do not consult outcomes until all three choices have been computed and verified.
    menu = dict(fixed=np.zeros(len(rows), dtype=int), train_global=np.full(len(rows), global_action),
                image_oracle=loss.argmin(1), **selected)
    np.testing.assert_array_equal(menu['image_oracle'], source['image_action'])
    actions_logits = {name: person_logits[people, a[owners]] for name, a in menu.items()}
    image_losses = {name: loss[rows, a] for name, a in menu.items()}
    actions_logits['pca128'] = source['pca128']
    old_loss = np.logaddexp(0., source['pca128'] * np.where(labels == 1, -1., 1.)).mean(1)
    image_losses['pca128'] = image_means(old_loss, owners, source['scored_n'])
    methods = {k: metric_row(scores, labels, image_losses[k].mean()) for k, scores in actions_logits.items()}
    swaps = {}
    donors = source['donors']
    primary_swaps = None
    for name in list(selected) + ['image_oracle']:
        borrowed = menu[name][donors]
        borrowed_logits = person_logits[people[None, :], borrowed[:, owners]]
        borrowed_losses = loss[rows[None, :], borrowed]
        scores = batch_map(borrowed_logits, labels)
        swaps[name] = dict(mAP_mean=float(scores.mean()), image_bce_mean=float(borrowed_losses.mean()),
                           mAP_each=scores.tolist(), image_bce_each=borrowed_losses.mean(1).tolist(),
                           mAP_own_minus_swap=float(methods[name]['mAP'] - scores.mean()),
                           bce_gain_over_swap=float(borrowed_losses.mean() - image_losses[name].mean()))
        if name == 'gain':
            primary_swaps = borrowed_logits, borrowed_losses
    if not smoke:
        for key in ('fixed', 'train_global', 'image_oracle', 'pca128'):
            ref = history['learned_gate'] if key == 'pca128' else history['methods'][key]
            for metric in ('mAP', 'image_bce'):
                np.testing.assert_allclose(methods[key][metric], ref[metric], atol=1e-8, rtol=0)
        np.testing.assert_allclose(swaps['image_oracle']['mAP_each'], history['swap']['mAP_each'], atol=1e-8, rtol=0)
        # Reuse the prior locked continuous gate's exact same 20 donor predictions.
        swaps['pca128'] = {metric: history['learned_gate'][f'swap_{metric}']
                           for metric in ('mAP_mean', 'image_bce_mean', 'mAP_each', 'image_bce_each')}
    base = methods['fixed']
    headroom = methods['image_oracle']['mAP'] - base['mAP']
    for value in methods.values():
        value['mAP_minus_fixed'] = value['mAP'] - base['mAP']
        value['bce_gain_over_fixed'] = base['image_bce'] - value['image_bce']
        value['mAP_recovery_percent'] = 100 * value['mAP_minus_fixed'] / headroom if headroom > EPS else None
    gains = loss[:, :1] - loss
    checks = {k: diagnostics(gains, predictions[k], a, k != 'control', source['scored_n'])
              for k, a in selected.items()}
    intervals = bootstrap(actions_logits, image_losses, owners, labels, list(selected), primary_swaps, draws)
    summary = dict(split=split, images=len(rows), people=len(people), global_action=global_action,
                   methods=methods, swap=swaps, bootstrap=intervals, diagnostics=checks,
                   paired_image_bootstrap_draws=draws, swap_movable=int(np.count_nonzero(donors[0] != rows)),
                   action_names=names.tolist(), oracle_mAP_headroom=headroom)
    result = dict(image_ids=image_ids, sample_ids=source['sample_ids'], inverse=owners, labels=labels,
                  donor_indices=donors, action_names=names)
    for key in selected:
        result[f'{key}_scores'] = predictions[key]
        result[f'{key}_action'] = selected[key]
    result.update({f'{name}_logits': v for name, v in actions_logits.items()})
    return summary, result


def audit_split(split, result_path, summary_path, *, oracle_dir=ORACLE_DIR, smoke=False):
    """Independent per-person official AP + per-image torch BCE replay from saved actions."""
    report = read_json(Path(summary_path))
    with np.load(result_path, allow_pickle=False) as saved:
        image_ids = saved['image_ids']
        source, global_action, _ = load_archived(oracle_dir, split, image_ids, smoke)
        owners, y = source['inverse'], source['labels']
        for name, reference in (('labels', y), ('sample_ids', source['sample_ids']), ('inverse', owners),
                                ('donor_indices', source['donors']), ('action_names', source['action_names'])):
            np.testing.assert_array_equal(saved[name], reference)
        face_cols = np.flatnonzero(np.char.startswith(saved['action_names'], 'face_'))
        replay = {}
        for key, reported in report['methods'].items():
            if key == 'pca128':
                logits = source['pca128']
            else:
                if key in ('gain', 'control', 'exact'):
                    a = saved[f'{key}_action']
                    scores = saved[f'{key}_scores'].copy()
                    scores[np.ix_(~source['have_face'], face_cols)] = -np.inf
                    np.testing.assert_array_equal(a, scores.argmax(1))
                elif key == 'image_oracle':
                    a = source['image_action']
                else:
                    a = np.full(len(image_ids), 0 if key == 'fixed' else global_action)
                logits = source['logits'][np.arange(len(owners)), a[owners]]
            np.testing.assert_array_equal(saved[f'{key}_logits'], logits)
            z = torch.from_numpy(logits).double()
            person_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                z, torch.from_numpy(y).double(), reduction='none').mean(1).numpy()
            image_bce = np.bincount(owners, weights=person_bce) / np.bincount(owners)
            p = z.float().sigmoid().numpy()
            class_ap = [100 * average_precision(scores, tags) for scores, tags in zip(p.T, y.T)]
            check = dict(image_bce=float(image_bce.mean()), mAP=float(np.mean(class_ap)))
            for field, number in check.items():
                np.testing.assert_allclose(number, reported[field], rtol=0, atol=1e-8)
            np.testing.assert_allclose(class_ap, [reported['class_AP'][c] for c in CLASS_ORDER[:len(class_ap)]],
                                       rtol=0, atol=1e-8)
            replay[key] = check
    return dict(images=len(image_ids), people=len(owners), replay=replay)
