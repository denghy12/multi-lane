"""Fit and lock a Task 0 image-level selector before scoring Validation and Test."""

import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_action_gain_data as data
from scripts.emotic import d9_action_gain_eval as evaluation
from scripts.emotic import d9_action_gain_model as selector
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


OBJECTIVES = {'gain': 'gain_mse', 'control': 'expected_bce', 'exact': 'gain_mse'}


def decide(scores, x, names):
    """Keep the original on ties. Face-only actions cannot change any person on a faceless original."""
    masked = np.array(scores, copy=True)
    masked[np.ix_(x[:, -1] == 0, np.char.startswith(names, 'face_'))] = 0.
    return selector.choose_actions(masked)


def train_fold_check(train, steps):
    """A held TRAIN image is unseen by both the candidate-fitter and the selector in this check."""
    scores = np.full_like(train['gains'], np.nan)
    chosen = np.full(len(scores), -1, dtype=np.int64)
    for fold in train['fold_data']:
        held, x, gains = fold['held'], fold['x'], fold['gains']
        model, _ = selector.fit_selector(x[~held], gains[~held], steps=steps)
        scores[held] = selector.predict_scores(model, x[held])
        chosen[held] = decide(scores[held], x[held], train['action_names'])
    if not np.isfinite(scores).all() or np.any(chosen < 0):
        raise ValueError('Incomplete held-TRAIN selector predictions')
    rows = np.arange(len(chosen))
    actual = train['gains'][rows, chosen]
    people = np.arange(len(train['archive']['inverse']))
    logit = train['oof_logits']
    methods = np.stack((logit[:, 0], logit[people, chosen[train['archive']['inverse']]]))
    maps = batch_map(methods, train['archive']['labels'])
    return scores, chosen, dict(fixed_mAP=float(maps[0]), picked_mAP=float(maps[1]),
                                actual_mean_gain=float(actual.mean()),
                                predicted_mean_gain=float(scores[rows, chosen].mean()),
                                original_images=len(chosen), unchanged_images=int((chosen == 0).sum()))


def fit(out, smoke, signature):
    train = data.load_train(smoke)
    steps = 8 if smoke else 100
    exact_loss = train['archive']['image_loss']
    exact_gains = exact_loss[:, :1] - exact_loss
    fold_scores, fold_actions, fold_report = train_fold_check(train, steps)
    states, info = {}, {}
    for name, objective in OBJECTIVES.items():
        targets = exact_gains if name == 'exact' else train['gains']
        model, summary = selector.fit_selector(train['x'], targets, objective=objective, steps=steps)
        states[name] = model.state_dict()
        info[name] = summary
    weight_path = out / 'selectors.pt'
    temp = weight_path.with_suffix('.pt.tmp')
    torch.save(states, temp)
    temp.replace(weight_path)
    save_npz(out / 'train_targets.npz', image_ids=train['image_ids'], folds=train['folds'],
             action_names=train['action_names'], fold_gains=train['gains'], exact_gains=exact_gains,
             held_train_scores=fold_scores, held_train_actions=fold_actions)
    candidate_source = data.ORACLE_DIR / 'candidate_weights.npz'
    write_json(out / 'train_lock.json', dict(
        code=signature, seed=1, selector_steps=steps, choice_threshold=0.,
        menu_sha256=sha256_file(candidate_source), states_sha256=sha256_file(weight_path),
        train_targets_sha256=sha256_file(out / 'train_targets.npz'),
        actions=train['action_names'].tolist(), objectives=OBJECTIVES, fits=info,
        fold_diagnostics=train['diagnostics'], held_train_diagnostic=fold_report,
        fold_to_exact_gain_mae=float(np.abs(train['gains'][:, 1:] - exact_gains[:, 1:]).mean())
    ))


def evaluate(out, split, smoke, signature):
    lock = read(out / 'train_lock.json')
    if lock['code'] != signature or lock['objectives'] != OBJECTIVES:
        raise ValueError('Fit protocol changed after TRAIN lock')
    require_digest(data.ORACLE_DIR / 'candidate_weights.npz', lock['menu_sha256'])
    require_digest(out / 'selectors.pt', lock['states_sha256'])
    require_digest(out / 'train_targets.npz', lock['train_targets_sha256'])
    if split == 'test':
        seal = read(out / 'validation_seal.json')
        for name, digest in seal.items():
            require_digest(out / name, digest)
    features = data.load_eval(split, smoke)
    np.testing.assert_array_equal(features['action_names'], lock['actions'])
    states = torch.load(out / 'selectors.pt', map_location='cpu', weights_only=True)
    x, ids = features['x'], features['image_ids']
    predictions, choices = {}, {}
    for name, objective in OBJECTIVES.items():
        model = selector.restore_selector(states[name], objective)
        predictions[name] = selector.predict_scores(model, x)
        choices[name] = decide(predictions[name], x, features['action_names'])
    # Freeze choices computed exclusively from image features before attaching any evaluation gains.
    policy_path = out / f'{split}_policy.npz'
    save_npz(policy_path, image_ids=ids, **{f'{name}_action': value for name, value in choices.items()},
             **{f'{name}_scores': value for name, value in predictions.items()})
    summary, arrays = evaluation.evaluate_split(split, ids, predictions, smoke=smoke,
                                                draws=12 if smoke else 400, choices=choices)
    summary['policy_sha256'] = sha256_file(policy_path)
    results = out / f'{split}_predictions.npz'
    save_npz(results, **arrays)
    summary_path = out / f'{split}_summary.json'
    write_json(summary_path, summary)
    audit = evaluation.audit_split(split, results, summary_path, smoke=smoke)
    write_json(out / f'{split}_audit.json', audit)
    if split == 'val':
        files = ('train_lock.json', 'selectors.pt', 'val_policy.npz', 'val_predictions.npz',
                 'val_summary.json', 'val_audit.json')
        write_json(out / 'validation_seal.json', {name: sha256_file(out / name) for name in files})
    print(split, summary['methods']['gain'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'formal'))
    parser.add_argument('--out', type=Path, default=Path('output/d9_action_gain_selector/seed1'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = args.out / args.mode
    out.mkdir(parents=True, exist_ok=True)
    signature = {Path(p).name: sha256_file(Path(p)) for p in
                 (__file__, data.__file__, selector.__file__, evaluation.__file__)}
    smoke = args.mode == 'smoke'
    # A retry can reuse a completed TRAIN fit; evaluate() checks its signatures.
    if not (out / 'train_lock.json').exists():
        fit(out, smoke, signature)
    for split in (('val',) if smoke else ('val', 'test')):
        evaluate(out, split, smoke, signature)


if __name__ == '__main__':
    main()
