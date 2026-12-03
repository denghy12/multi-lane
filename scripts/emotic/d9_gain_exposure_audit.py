"""Replay the matched gain-selection study from its saved decisions and equal90 archives."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import CLASS_ORDER, average_precision


HISTORY = Path('../multi-lane-main-d9-cls-exposure/output/d9_cls_exposure/seed1/formal')
ROLES = ('seen', 'unseen')


def read(path):
    return json.loads(Path(path).read_text())


def audit_training(menu_path, smoke=False, *, history=HISTORY):
    """Verify exact pair identities and the role of each candidate-support original independently."""
    with np.load(menu_path, allow_pickle=False) as saved:
        support = saved['support_images'].tolist()
        seen = saved['seen_images'].tolist()
        unseen = saved['unseen_images'].tolist()
    pairs = read(history / 'match.json')['pairs']
    historic_pairs = {(p['seen_image_id'], p['unseen_image_id']) for p in pairs}
    used_pairs = set(zip(seen, unseen))
    if (len(seen) != len(unseen) or len(set(seen)) != len(seen)
            or len(set(unseen)) != len(unseen) or set(seen) & set(unseen)
            or not used_pairs <= historic_pairs or (not smoke and used_pairs != historic_pairs)):
        raise ValueError('TRAIN sample assignment no longer matches the archived pairs')
    all_matched_ids = {name for pair in historic_pairs for name in pair}
    identity = read(history / 'train.json')['identity']
    role = read(Path(identity['source_path']) / 'train_image_roles.json')
    if (any(role[i] != 'branch' for i in seen + support) or any(role[i] != 'fusion' for i in unseen)
            or len(set(support)) != len(support) or set(support) & all_matched_ids):
        raise ValueError('Candidate support or selector cohorts have incorrect branch exposure')
    if not smoke:
        with np.load(history / 'train.npz', allow_pickle=False) as prior:
            pool = set(prior['image_ids'].tolist())
        if set(support) != {i for i in pool - all_matched_ids if role[i] == 'branch'}:
            raise ValueError('Formal common support differs from unmatched seen TRAIN originals')
    return dict(pairs=len(used_pairs), support=len(support), equal90_role_map_verified=True,
                overlap_with_all_archived_pairs=0)


def check_historical(split, saved, smoke, history):
    ids, inverse = saved['image_ids'], saved['inverse']
    with np.load(history / f'{split}_predictions.npz', allow_pickle=False) as old:
        keep = np.isin(old['image_ids'], ids)
        if not smoke and not keep.all():
            raise ValueError('Formal predictions must include every historical Task 0 original')
        np.testing.assert_array_equal(old['image_ids'][keep], ids)
        rows = keep[old['inverse']]
        np.testing.assert_array_equal(old['sample_ids'][rows], saved['sample_ids'])
        np.testing.assert_array_equal(old['targets'][rows], saved['labels'])
        np.testing.assert_array_equal(old['image_ids'][old['inverse'][rows]], ids[inverse])
        np.testing.assert_allclose(old['fixed_old_logits'][rows], saved['logits'][:, 0], atol=1e-9, rtol=0)
    with np.load(history / f'{split}.npz', allow_pickle=False) as old:
        keep = np.isin(old['image_ids'], ids)
        np.testing.assert_array_equal(old['image_ids'][keep], ids)
        np.testing.assert_array_equal(old['counts'][keep], saved['roster_n'])
        roster_keep = np.repeat(keep, old['counts'])
        np.testing.assert_array_equal(old['roster_reliable'][roster_keep], saved['roster_reliable'])


def audit_split(split, result_path, summary_path, *, smoke=False, history=HISTORY):
    if split not in ('val', 'test') or (split == 'test' and smoke):
        raise ValueError('Invalid held-out split for this audit')
    report = read(summary_path)
    with np.load(result_path, allow_pickle=False) as saved:
        check_historical(split, saved, smoke, history)
        y = saved['labels']
        logits = saved['logits']
        owners = saved['inverse']
        images = np.arange(len(saved['image_ids']))
        people = np.arange(len(y))
        names = saved['action_names']
        if (logits.shape != (len(y), 17, 5) or len(names) != 17 or names[0] != 'fixed'
                or not np.isfinite(logits).all() or not np.isin(y, (0, 1)).all()):
            raise ValueError('Expected 17 real five-label action predictions')
        counts = np.bincount(owners, minlength=len(images))
        patterns = [tuple(a) for a in np.split(saved['roster_reliable'], saved['roster_n'].cumsum()[:-1])]
        donors = saved['donor_indices']
        group_sizes = Counter(patterns)
        can_move = np.array([group_sizes[p] > 1 for p in patterns])
        if donors.shape != (20, len(images)):
            raise ValueError('Unexpected donor assignment shape')
        for order in donors:
            np.testing.assert_array_equal(np.sort(order), images)
            np.testing.assert_array_equal(order != images, can_move)
            if any(patterns[i] != patterns[j] for i, j in zip(images, order)):
                raise ValueError('Original-image donor differs in complete roster structure')

        scores = torch.as_tensor(logits, dtype=torch.float64)
        labels = torch.as_tensor(y, dtype=torch.float64)[:, None, :].expand_as(scores)
        per_person = torch.nn.functional.binary_cross_entropy_with_logits(
            scores, labels, reduction='none').mean(2).numpy()
        loss = np.stack([np.bincount(owners, weights=column) / counts for column in per_person.T], axis=1)
        gains = loss[:, :1] - loss
        if 'image_loss' in saved:
            np.testing.assert_allclose(saved['image_loss'], loss, rtol=0, atol=1e-12)
        face_actions = np.char.startswith(names, 'face_')
        allowed = np.array([any(p) for p in patterns])[:, None] | ~face_actions[None, :]
        if face_actions.sum() != 8:
            raise ValueError('Face actions missing or reordered')
        methods = {'fixed': np.zeros(len(images), dtype=int)}
        error = {}
        for role in ROLES:
            prediction = saved[f'{role}_scores']
            np.testing.assert_array_equal(prediction[:, 0], np.zeros(len(images)))
            if prediction.shape != allowed.shape or not np.isfinite(prediction).all():
                raise ValueError('Invalid action scores')
            action = np.where(allowed, prediction, -np.inf).argmax(1)
            np.testing.assert_array_equal(action, saved[f'{role}_action'])
            methods[role] = action
            methods[f'{role}_global'] = np.full(len(images), report['global_actions'][role], dtype=int)
            diff = prediction[:, 1:] - gains[:, 1:]
            available = allowed[:, 1:]
            error[role] = {}
            for kind, values in (('mae', np.abs(diff)), ('mse', diff * diff)):
                error[role][kind] = float(values.mean())
                error[role][f'available_{kind}'] = float(((values * available).sum(1) /
                                                         available.sum(1)).mean())
            for name, value in error[role].items():
                np.testing.assert_allclose(value, report['prediction_error'][role][name], rtol=0, atol=1e-12)
            actual = gains[images, action]
            diag = report['diagnostics'][role]
            np.testing.assert_allclose(actual.mean(), diag['actual_gain_mean'], rtol=0, atol=1e-12)
            np.testing.assert_allclose(prediction[images, action].mean(), diag['mean_predicted_gain'],
                                       rtol=0, atol=1e-12)
        for key, u_value in error['unseen'].items():
            np.testing.assert_allclose(u_value - error['seen'][key],
                                       report['prediction_error']['unseen_minus_seen'][key]['estimate'],
                                       rtol=0, atol=1e-12)

        # Different numerically tied minimizers on faceless images have the same score.
        methods['image_oracle'] = saved['image_loss'].argmin(1) if 'image_loss' in saved else loss.argmin(1)
        np.testing.assert_allclose(loss[images, methods['image_oracle']], loss.min(1), rtol=0, atol=1e-12)
        checks = {}
        for name, choice in methods.items():
            z = logits[people, choice[owners]]
            np.testing.assert_allclose(z, saved[f'{name}_logits'], rtol=0, atol=1e-10)
            prob = torch.as_tensor(z).float().sigmoid().numpy()
            ap = [100 * average_precision(p, t) for p, t in zip(prob.T, y.T)]
            row = dict(mAP=float(np.mean(ap)), image_bce=float(loss[images, choice].mean()))
            published = report['methods'][name]
            for col in row:
                np.testing.assert_allclose(row[col], published[col], rtol=0, atol=1e-8)
            np.testing.assert_allclose(ap, [published['class_AP'][c] for c in CLASS_ORDER[:5]], rtol=0, atol=1e-8)
            checks[name] = row
    return dict(images=len(images), people=len(y), movable_images=int(can_move.sum()), scores=checks,
                error=error, historical_fixed_reproduced=True)
