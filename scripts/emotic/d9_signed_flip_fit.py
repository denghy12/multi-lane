"""Fit label probabilities from signed disagreements and flipped-view stability."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_box_attention_fit import (
    ACTIONS, FOLD_COUNT, SEED, TRANSFER, assert_same_source, correlation, evaluate, image_mean,
    selected_actions,
)
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits


OUT = Path('output/d9_signed_flip_gain/seed1')
RIDGE = 0.05
SHUFFLES = 50
FEATURES = ('fixed_logit', 'person_action_shift', 'face_action_shift', 'face_reliable',
            'full_flip_change', 'person_flip_change', 'face_flip_change')
WIDTH = {'signed': 4, 'signed_flip': 7}
SEALED_FILES = ('train.npz', 'train.json', 'train_oof.npz', 'val.npz', 'val.json', 'fit.json',
                'val_metrics.json', 'val_predictions.npz')


@dataclass
class Stage:
    image_ids: np.ndarray
    sample_ids: np.ndarray
    inverse: np.ndarray
    targets: np.ndarray
    availability: np.ndarray
    face_scored: np.ndarray
    candidates: np.ndarray
    losses: np.ndarray
    identity: dict
    counts: np.ndarray
    roster_inverse: np.ndarray
    roster_reliable: np.ndarray
    roster_candidates: np.ndarray
    score_rows: np.ndarray
    features: np.ndarray

    @property
    def benefits(self):
        return self.losses[:, :1] - self.losses[:, 1:]


def candidate_logits(logits, reliable):
    full, person, face = (logits[..., view] for view in range(3))
    fixed = fuse_logits(*(torch.from_numpy(view) for view in (full, person, face)),
                        torch.from_numpy(reliable)).numpy()
    person_shift = np.where(reliable[:, None], TRANSFER, TRANSFER / np.float32(0.80))
    person_action = fixed + person_shift * (person - full)
    face_action = np.where(reliable[:, None], fixed + TRANSFER * (face - (0.8 * full + 0.2 * person)), fixed)
    return np.stack((fixed, person_action, face_action), axis=1).astype(np.float64)


def action_losses(candidates, true_probabilities, inverse, size):
    per_person = (np.logaddexp(0, candidates) - true_probabilities[:, None, :] * candidates).mean(axis=2)
    return np.column_stack([image_mean(per_person[:, index], inverse, size) for index in range(len(ACTIONS))])


def read_stage(directory, split, smoke, seal_sha=None):
    path = directory / f'{split}.npz'
    meta = read(path.with_suffix('.json'))
    identity = meta['identity']
    expected = dict(source='equal90', split=split, task=0, smoke=smoke, probe='synchronized_horizontal_flip')
    if split == 'test':
        expected['validation_seal_sha256'] = seal_sha
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Unexpected capture identity: {path}')
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as data:
        ids, counts, roster_ids, roster_reliable, roster_logits, flip, sample_ids, reliable, targets, logits = (
            data[key] for key in ('image_ids', 'counts', 'roster_ids', 'roster_reliable', 'roster_logits',
                                  'flip_logits', 'sample_ids', 'reliable', 'targets', 'branch_logits')
        )

    images, people, scored = len(ids), len(roster_ids), len(sample_ids)
    if (not images or not scored or ids.shape != (images,) or ids.tolist() != sorted(set(ids.tolist()))
            or counts.shape != (images,) or counts.dtype.kind not in 'iu' or np.any(counts < 1)
            or counts.sum() != people or roster_ids.shape != (people,) or len(set(roster_ids.tolist())) != people
            or sample_ids.shape != (scored,) or len(set(sample_ids.tolist())) != scored
            or roster_reliable.shape != (people,) or roster_reliable.dtype != np.bool_
            or reliable.shape != (scored,) or reliable.dtype != np.bool_
            or targets.shape != (scored, 5) or not np.isin(targets, (0, 1)).all()):
        raise ValueError(f'Invalid complete or supervised image roster: {path}')
    for scores, rows in ((roster_logits, people), (flip, people), (logits, scored)):
        if scores.shape != (rows, 5, 3) or scores.dtype != np.float32 or not np.isfinite(scores).all():
            raise ValueError(f'Invalid paired branch scores: {path}')

    roster_inverse = np.repeat(np.arange(images), counts)
    roster_group = np.asarray([group_key(person, split) for person in roster_ids])
    if not np.array_equal(roster_group, ids[roster_inverse]):
        raise ValueError('Complete roster rows must match contiguous original images')
    row_lookup = {person: index for index, person in enumerate(roster_ids)}
    score_rows = np.asarray([row_lookup[person] for person in sample_ids], dtype=np.int64)
    inverse = roster_inverse[score_rows]
    if len(np.unique(inverse)) != images or not np.array_equal(roster_reliable[score_rows], reliable):
        raise ValueError('The scored roster differs from the complete roster')
    face_count = np.bincount(roster_inverse[roster_reliable], minlength=images)
    availability = np.where(face_count == 0, 0, np.where(face_count == counts, 2, 1))
    face_scored = np.bincount(inverse[reliable], minlength=images) > 0
    candidates = candidate_logits(logits, reliable)
    losses = action_losses(candidates, targets, inverse, images)
    roster_candidates = candidate_logits(roster_logits, roster_reliable)
    fixed, person_action, face_action = roster_candidates.transpose(1, 0, 2)
    has_face = np.broadcast_to(roster_reliable[:, None], fixed.shape)
    stability = np.abs(expit(flip.astype(np.float64)) - expit(roster_logits.astype(np.float64)))
    stability[..., 2] *= has_face
    signed = np.stack((fixed, person_action - fixed, face_action - fixed, has_face), axis=-1)
    features = np.concatenate((signed, stability), axis=-1)
    return Stage(ids, sample_ids, inverse, targets, availability, face_scored, candidates, losses,
                 identity, counts, roster_inverse, roster_reliable, roster_candidates, score_rows, features)


def calibrate(features, labels):
    """Fit Bernoulli cross-entropy, penalizing mean squared standardized slopes."""
    center = features.mean(axis=0)
    std = features.std(axis=0)
    scale = np.where(std > 1e-12, std, 1.)
    inputs = (features - center) / scale
    size, width = inputs.shape
    # Use one penalty per slope across both feature sets.
    penalty = RIDGE / WIDTH['signed']
    bias = float(np.log((labels.sum() + 0.5) / (size - labels.sum() + 0.5)))
    start = np.r_[bias, np.zeros(width)]

    if np.unique(labels).size > 1:
        def objective(params):
            slopes = params[1:]
            linear = params[0] + (inputs @ slopes)
            error = expit(linear) - labels
            loss = (np.logaddexp(0, linear) - labels * linear).mean() + penalty * (slopes @ slopes)
            gradient = np.r_[error.mean(), (inputs.T @ error) / size + 2. * penalty * slopes]
            return loss, gradient

        fit = minimize(objective, start, jac=True, method='L-BFGS-B',
                       options={'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-8})
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError(f'Probability calibration failed: {fit.message}')
        start = fit.x
    return dict(center=center.tolist(), scale=scale.tolist(), bias=float(start[0]), weight=start[1:].tolist(),
                people=size, positives=int(labels.sum()))


def fit_models(stage, indices):
    rows = np.isin(stage.inverse, indices)
    features = stage.features[stage.score_rows[rows]]
    if not len(features):
        raise ValueError('No scored TRAIN rows for probability calibration')
    targets = stage.targets[rows].astype(np.float64)
    return {name: [calibrate(features[:, label, :width], targets[:, label]) for label in range(targets.shape[1])]
            for name, width in WIDTH.items()}


def predict(stage, name, model, features=None):
    features = stage.features if features is None else features
    inputs = features[..., :WIDTH[name]]
    probabilities = np.column_stack(
        [expit(((inputs[:, index] - fit['center']) / fit['scale']) @ fit['weight'] + fit['bias'])
         for index, fit in enumerate(model)]
    )
    losses = action_losses(stage.roster_candidates, probabilities, stage.roster_inverse, len(stage.image_ids))
    return losses[:, :1] - losses[:, 1:]


def predicted_bins(stage, predicted):
    summary = {}
    for column, name in enumerate(ACTIONS[1:]):
        eligible = np.arange(len(predicted)) if column == 0 else np.flatnonzero(stage.face_scored)
        score = predicted[eligible, column]
        actual = stage.benefits[eligible, column]
        ranks = np.argsort(-score, kind='stable')
        def summarize(part):
            return dict(images=len(part), predicted_gain=float(score[part].mean()), actual_gain=float(actual[part].mean()),
                        actual_positive_rate=float((actual[part] > 0).mean()))

        summary[name] = dict(quintiles_high_first=[summarize(part) for part in np.array_split(ranks, 5) if len(part)],
                             top_decile=summarize(ranks[:max(1, int(np.ceil(len(ranks) / 10)))]) if len(ranks) else None)
    return summary


def score(stage, predicted):
    actions = selected_actions(predicted, stage.availability)
    return actions, {**evaluate(stage, actions, predicted), 'predicted_gain_bins': predicted_bins(stage, predicted)}


def train(stage):
    size = len(stage.image_ids)
    if size < FOLD_COUNT:
        raise ValueError('Too few TRAIN original images')
    permutation = np.random.default_rng(SEED).permutation(size)
    folds = np.empty(size, dtype=np.int64)
    folds[permutation] = np.arange(size) % FOLD_COUNT
    oof = {name: np.empty((size, 2), dtype=np.float64) for name in WIDTH}
    for k in range(FOLD_COUNT):
        held_out = folds == k
        for name, model in fit_models(stage, np.flatnonzero(~held_out)).items():
            oof[name][held_out] = predict(stage, name, model)[held_out]
    oof_metrics = {name: score(stage, gains)[1] for name, gains in oof.items()}
    return fit_models(stage, np.arange(size)), oof_metrics, folds, oof


def compatible_images(stage):
    starts = np.r_[0, np.cumsum(stage.counts)]
    grouped = {}
    for index, (begin, end) in enumerate(zip(starts[:-1], starts[1:])):
        key = tuple(stage.roster_reliable[begin:end])
        grouped.setdefault(key, []).append(index)
    return starts, [np.asarray(images) for images in grouped.values() if len(images) > 1]


def summarize_permutations(rows, matched):
    summary_keys = ('mAP', 'image_bce', 'mean_realized_gain')
    return dict(repeats=len(rows), movable_images=sum(len(group) for group in matched),
                mean={key: float(np.mean([row[key] for row in rows])) for key in summary_keys}, rows=rows)


def permutation_metrics(stage, model, stage_actions):
    # Keep the recipient's original scores and reliability. Within a roster
    # pattern, exchange either the whole flip observation or the final action.
    starts, groups = compatible_images(stage)
    matched_rows = [np.stack([np.arange(starts[i], starts[i + 1]) for i in group]) for group in groups]
    rng = np.random.default_rng(SEED)
    features = stage.features.copy()
    permuted_actions = {name: actions.copy() for name, actions in stage_actions.items()}
    rows = {name: [] for name in ('signed_flip_shuffled', *stage_actions)}
    for _ in range(SHUFFLES):
        for images, person_rows in zip(groups, matched_rows):
            receiver = rng.permutation(len(images))
            donor = np.roll(receiver, 1)
            features[person_rows[receiver], :, WIDTH['signed']:] = stage.features[person_rows[donor], :, WIDTH['signed']:]
            for name, actions in stage_actions.items():
                permuted_actions[name][images[receiver]] = actions[images[donor]]
        predicted = predict(stage, 'signed_flip', model, features)
        rows['signed_flip_shuffled'].append(evaluate(stage, selected_actions(predicted, stage.availability), predicted))
        for name, actions in permuted_actions.items():
            rows[name].append(evaluate(stage, actions))
    return {name: summarize_permutations(permuted, groups) for name, permuted in rows.items()}


def report(directory, split, stage, models):
    size = len(stage.image_ids)
    metrics = {'fixed': evaluate(stage, np.zeros(size, dtype=np.int64))}
    prediction_archive = dict(image_ids=stage.image_ids, availability=stage.availability, face_scored=stage.face_scored,
                              action_benefits=stage.benefits)
    stage_actions = {}
    for name, model in models.items():
        predicted = predict(stage, name, model)
        actions, metrics[name] = score(stage, predicted)
        stage_actions[f'{name}_actions_shuffled'] = actions
        prediction_archive[f'{name}_gain'] = predicted
        prediction_archive[f'{name}_action'] = actions
    metrics.update(permutation_metrics(stage, models['signed_flip'], stage_actions))
    save_npz(directory / f'{split}_predictions.npz', **prediction_archive)
    result = dict(images=size, people=len(stage.sample_ids), roster_people=len(stage.roster_inverse),
                  face_scored_images=int(stage.face_scored.sum()), metrics=metrics)
    write_json(directory / f'{split}_metrics.json', result)
    return {name: row.get('mAP', row.get('mean')) for name, row in metrics.items()}


def verify_seal(directory):
    seal = read(directory / 'validation_seal.json')
    if seal['fit_code_sha256'] != sha256_file(Path(__file__)) or set(seal['files']) != set(SEALED_FILES):
        raise ValueError('Validation seal does not bind this fitting code and input set')
    for name, sha in seal['files'].items():
        require_digest(directory / name, sha)


def run(split, smoke):
    directory = OUT / ('smoke' if smoke else 'formal')
    seal_path = directory / 'validation_seal.json'
    if split == 'val':
        if seal_path.exists():
            verify_seal(directory)
            print('Validation already sealed', flush=True)
            return
        training, validation = (read_stage(directory, name, smoke) for name in ('train', 'val'))
        assert_same_source(training.identity, validation.identity)
        models, oof_metrics, folds, oof = train(training)
        save_npz(directory / 'train_oof.npz', image_ids=training.image_ids, fold=folds,
                 action_benefits=training.benefits, face_scored=training.face_scored, **oof)
        write_json(directory / 'fit.json', dict(seed=SEED, task=0, folds=FOLD_COUNT, ridge=RIDGE, actions=ACTIONS,
                                               ridge_divisor=WIDTH['signed'],
                                               features=FEATURES, model_width=WIDTH, models=models,
                                               train_oof_metrics=oof_metrics, train_identity=training.identity,
                                               smoke=smoke, base_triplets=dict(keep=[.64, .16, .20], person=[.59, .21, .20],
                                                                              face=[.60, .15, .25])))
        summary = report(directory, split, validation, models)
        write_json(seal_path, dict(fit_code_sha256=sha256_file(Path(__file__)),
                                   files={name: sha256_file(directory / name) for name in SEALED_FILES}))
    else:
        verify_seal(directory)
        fit = read(directory / 'fit.json')
        test = read_stage(directory, 'test', smoke, sha256_file(seal_path))
        assert_same_source(fit['train_identity'], test.identity)
        summary = report(directory, split, test, fit['models'])
    print(split, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.split, args.smoke)
