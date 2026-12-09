"""Compare gain selectors taught by matched stage-one seen and unseen original images."""

import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_action_gain_model as model
from scripts.emotic import d9_gain_exposure_audit as audit
from scripts.emotic import d9_gain_exposure_eval as evaluation
from scripts.emotic import d9_gain_exposure_source as source
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_action_gain_selector import decide
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


ROLES = ('seen', 'unseen')


def matched_folds(groups):
    """Keep both members of a previously sealed pair in the same diagnostic holdout fold."""
    seen, unseen = (groups[role] for role in ROLES)
    ids = np.asarray(seen['image_ids'])
    peers = dict(zip(ids, seen['paired_ids']))
    reverse = dict(zip(unseen['image_ids'], unseen['paired_ids']))
    if (len(peers) != len(reverse) or len(peers) != len(ids) or set(peers) & set(reverse)
            or any(reverse.get(other) != key for key, other in peers.items())):
        raise ValueError('Expected a one-to-one seen/unseen pairing')
    slots = np.empty(len(ids), dtype=np.int64)
    slots[np.random.default_rng(1).permutation(len(ids))] = np.arange(len(ids)) % 5
    lookup = dict(zip(ids, slots))
    return dict(seen=slots, unseen=np.asarray([lookup[reverse[key]] for key in unseen['image_ids']]))


def cross_check(groups, steps):
    """Both selectors predict both roles of the same held-out pairs, without fitting on them."""
    folds = matched_folds(groups)
    scores = {(trained, evaluated): np.full_like(groups[evaluated]['gains'], np.nan)
              for trained in ROLES for evaluated in ROLES}
    for fold in range(5):
        for trained in ROLES:
            rows = folds[trained] != fold
            t = groups[trained]
            selector, _ = model.fit_selector(t['x'][rows], t['gains'][rows], steps=steps)
            for evaluated in ROLES:
                held = folds[evaluated] == fold
                scores[trained, evaluated][held] = model.predict_scores(selector, groups[evaluated]['x'][held])
    results, arrays = {}, {}
    for role, block in groups.items():
        arrays[f'{role}_image_ids'] = block['image_ids']
        arrays[f'{role}_paired_ids'] = block['paired_ids']
        arrays[f'{role}_folds'] = folds[role]
        arrays[f'{role}_true_gains'] = block['gains']
    for (trained, evaluated), prediction in scores.items():
        block = groups[evaluated]
        chosen = decide(prediction, block['x'], block['action_names'])
        rows = np.arange(len(chosen))
        actual = block['gains'][rows, chosen]
        projected = prediction[rows, chosen]
        idx = np.arange(len(block['inverse']))
        logit = block['logits']
        m_ap = batch_map(np.stack((logit[:, 0], logit[idx, chosen[block['inverse']]])), block['labels'])
        key = f'{trained}_on_{evaluated}'
        results[key] = dict(images=len(rows), selected=int(np.count_nonzero(chosen)),
                            fixed_mAP=float(m_ap[0]), picked_mAP=float(m_ap[1]),
                            predicted_gain=float(projected.mean()), actual_gain=float(actual.mean()),
                            mean_absolute_error=float(np.abs(prediction[:, 1:] - block['gains'][:, 1:]).mean()))
        arrays[f'{key}_scores'] = prediction
        arrays[f'{key}_action'] = chosen
    return results, arrays


def fit(out, smoke, signature):
    groups, meta = source.build_train(out, smoke)
    roles_audit = audit.audit_training(out / 'common_menu.npz', smoke)
    steps = 8 if smoke else 100
    cross, arrays = cross_check(groups, steps)
    save_npz(out / 'held_pairs.npz', **arrays)
    states, training, average = {}, {}, {}
    for role, block in groups.items():
        selector, info = model.fit_selector(block['x'], block['gains'], steps=steps)
        states[role] = selector.state_dict()
        average[role] = np.mean(block['gains'], axis=0).tolist()
        training[role] = info
    temp = out / 'selectors.pt.tmp'
    torch.save(states, temp)
    temp.replace(out / 'selectors.pt')
    protected = ('selectors.pt', 'held_pairs.npz', 'source_lock.json', 'common_menu.npz', 'common_menu.pt')
    write_json(out / 'train_lock.json', dict(
        code=signature, smoke=smoke, fit=training, steps=steps, actions=groups['seen']['action_names'].tolist(),
        global_actions={role: int(np.argmax(value)) for role, value in average.items()},
        mean_train_gains=average, matched_fold_transfer=cross, source=meta, roles_audit=roles_audit,
        files={name: sha256_file(out / name) for name in protected}))


def evaluate(out, split, smoke, signature):
    lock = read(out / 'train_lock.json')
    if lock['code'] != signature or lock['smoke'] != smoke:
        raise ValueError('TRAIN protocol changed')
    for name, digest in lock['files'].items():
        require_digest(out / name, digest)
    if split == 'test':
        for name, digest in read(out / 'validation_seal.json').items():
            require_digest(out / name, digest)
    block = source.load_eval(out, split, smoke)
    np.testing.assert_array_equal(block['action_names'], lock['actions'])
    states = torch.load(out / 'selectors.pt', map_location='cpu', weights_only=True)
    scores = {key: model.predict_scores(model.restore_selector(states[key], 'gain_mse'), block['x'])
              for key in ROLES}
    choices = {key: decide(s, block['x'], block['action_names']) for key, s in scores.items()}
    policy = out / f'{split}_policy.npz'
    save_npz(policy, image_ids=block['image_ids'], **{f'{r}_action': a for r, a in choices.items()},
             **{f'{r}_scores': s for r, s in scores.items()})
    summary, arrays = evaluation.evaluate(block, block['image_ids'], scores, lock['global_actions'],
                                          draws=12 if smoke else 400)
    for role in ROLES:
        np.testing.assert_array_equal(arrays[f'{role}_action'], choices[role])
    gains = block['gains'][:, 1:]
    summary['train_mean_gain_MAE'] = {k: float(np.abs(gains - np.array(z)[1:]).mean())
                                      for k, z in lock['mean_train_gains'].items()}
    summary['policy_sha256'] = sha256_file(policy)
    pred_file = out / f'{split}_predictions.npz'
    save_npz(pred_file, **arrays)
    summary_file = out / f'{split}_summary.json'
    write_json(summary_file, summary)
    write_json(out / f'{split}_audit.json', audit.audit_split(split, pred_file, summary_file, smoke=smoke))
    if split == 'val':
        files = ('train_lock.json', 'val_policy.npz', 'val_predictions.npz', 'val_summary.json', 'val_audit.json')
        write_json(out / 'validation_seal.json', {name: sha256_file(out / name) for name in files})
    print(split, {k: v['mAP'] for k, v in summary['methods'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'formal'))
    parser.add_argument('--out', type=Path, default=Path('output/d9_gain_exposure/seed1'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.out / args.mode
    out.mkdir(parents=True, exist_ok=True)
    signature = {Path(p).name: sha256_file(Path(p)) for p in
                 (__file__, source.__file__, evaluation.__file__, audit.__file__, model.__file__)}
    smoke = args.mode == 'smoke'
    if not (out / 'train_lock.json').exists():
        fit(out, smoke, signature)
    for split in (('val',) if smoke else ('val', 'test')):
        evaluate(out, split, smoke, signature)


if __name__ == '__main__':
    main()
