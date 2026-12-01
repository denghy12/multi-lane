"""Fit a Task 0 fusion action predictor on original images held out from the three branches."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits


OUT = Path('output/d9_box_attention_gain/seed1')
SEED = 1
FOLD_COUNT = 3
SHUFFLES = 50
RIDGE = 0.01
TRANSFER = np.float32(0.05)
AREA_TOLERANCE = 1e-12
ACTIONS = ('keep', 'person', 'face')
INPUTS = ('people', 'reliable_face_fraction', 'area', 'person_full_gap', 'face_full_gap', 'box_attention')
FEATURE_COUNTS = {'constant': 0, 'simple': 5, 'box_attention': 6}
SEALED_FILES = ('train.npz', 'train.json', 'train_oof.npz', 'val.npz', 'val.json', 'fit.json',
                'val_metrics.json', 'val_predictions.npz')


@dataclass
class Stage:
    image_ids: np.ndarray
    sample_ids: np.ndarray
    inverse: np.ndarray
    targets: np.ndarray
    features: np.ndarray
    availability: np.ndarray
    face_scored: np.ndarray
    candidates: np.ndarray
    losses: np.ndarray
    identity: dict

    @property
    def benefits(self):
        return self.losses[:, :1] - self.losses[:, 1:]


def image_mean(values, inverse, size):
    sums = np.bincount(inverse, weights=values, minlength=size)
    counts = np.bincount(inverse, minlength=size)
    return np.divide(sums, counts, out=np.zeros(size, dtype=np.float64), where=counts > 0)


def read_stage(directory, split, smoke, seal_sha=None):
    path = directory / f'{split}.npz'
    meta = read(path.with_suffix('.json'))
    identity = meta['identity']
    expected = dict(source='equal90', split=split, task=0, smoke=smoke, layer=10)
    if split == 'test':
        expected['validation_seal_sha256'] = seal_sha
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Unexpected capture identity: {path}')
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as data:
        ids, sample_ids, counts, face_counts, area, attention, gaps, targets, reliable, logits = (
            data[key] for key in ('image_ids', 'sample_ids', 'counts', 'reliable_counts', 'area',
                                  'box_attention', 'logit_gaps', 'targets', 'reliable', 'branch_logits')
        )

    size, people = len(ids), len(sample_ids)
    if (not size or not people or ids.shape != (size,) or sample_ids.shape != (people,)
            or ids.tolist() != sorted(set(ids.tolist())) or len(set(sample_ids.tolist())) != people
            or any(not key.startswith(split + ':') for key in ids)
            or counts.shape != (size,) or face_counts.shape != (size,)
            or counts.dtype.kind not in 'iu' or face_counts.dtype.kind not in 'iu'
            or np.any(counts < 1) or np.any(face_counts < 0) or np.any(face_counts > counts)
            or area.shape != (size,) or attention.shape != (size,)
            or not np.isfinite(area).all() or not np.isfinite(attention).all()
            or np.any((area < -AREA_TOLERANCE) | (area > 1 + AREA_TOLERANCE)) or np.any(np.abs(attention) > 1)
            or gaps.shape != (size, 2) or not np.isfinite(gaps).all()
            or np.any((gaps < 0) | (gaps > 1)) or np.any(gaps[face_counts == 0, 1] != 0)
            or targets.shape != (people, 5) or not np.isin(targets, (0, 1)).all()
            or reliable.shape != (people,) or reliable.dtype != np.bool_
            or logits.shape != (people, 5, 3) or logits.dtype != np.float32 or not np.isfinite(logits).all()):
        raise ValueError(f'Invalid image roster, targets, or logits: {path}')

    positions = {key: index for index, key in enumerate(ids)}
    keys = [group_key(person, split) for person in sample_ids]
    if set(keys) != set(positions):
        raise ValueError('Captured original images and scored people differ')
    inverse = np.asarray([positions[key] for key in keys], dtype=np.int64)
    scored_face = np.bincount(inverse[reliable], minlength=size)
    scored_other = np.bincount(inverse[~reliable], minlength=size)
    if np.any(scored_face > face_counts) or np.any(scored_other > counts - face_counts):
        raise ValueError('Scored subjects do not fit the complete original-image roster')

    full, person, face = (logits[..., view] for view in range(3))
    fixed = fuse_logits(*(torch.from_numpy(view) for view in (full, person, face)),
                        torch.from_numpy(reliable)).numpy()
    # The same base triplet (.59, .21, .20) applies to the whole image. Masking
    # Face renormalizes the five-point transfer by the retained mass of .80.
    person_transfer = np.where(reliable[:, None], TRANSFER, TRANSFER / np.float32(0.80))
    person_action = fixed + person_transfer * (person - full)
    # A reliable Face receives five points from Full and Person in their 4:1 ratio.
    # Once Face is masked, the resulting Full/Person weights are unchanged.
    face_action = np.where(reliable[:, None], fixed + TRANSFER * (face - (0.8 * full + 0.2 * person)), fixed)
    candidates = np.stack((fixed, person_action, face_action), axis=1)
    values = candidates.astype(np.float64)
    per_person = (np.logaddexp(0, values) - values * targets[:, None, :]).mean(axis=2)
    losses = np.column_stack([image_mean(per_person[:, action], inverse, size) for action in range(len(ACTIONS))])

    # Prefix-sum averaging can put a box that fills the crop just above one.
    features = np.column_stack((counts, face_counts / counts, np.clip(area, 0, 1), gaps, attention))
    availability = np.where(face_counts == 0, 0, np.where(face_counts == counts, 2, 1))
    return Stage(ids, sample_ids, inverse, targets, features, availability, scored_face > 0, candidates, losses, identity)


def regress(features, target):
    """Minimize mean squared residuals plus 0.01 times mean squared standardized slopes."""
    width = features.shape[1]
    center = features.mean(axis=0) if len(target) else np.zeros(width)
    spread = features.std(axis=0) if len(target) else np.ones(width)
    scale = np.where(spread > 1e-12, spread, 1.)
    bias = float(target.mean()) if len(target) else 0.
    weight = np.zeros(width)
    if width and len(target):
        x = (features - center) / scale
        system = x.T @ x / len(target) + (RIDGE / width) * np.eye(width)
        weight = np.linalg.solve(system, x.T @ (target - bias) / len(target))
    return dict(center=center.tolist(), scale=scale.tolist(), bias=bias, weight=weight.tolist(), images=len(target))


def fit_models(stage, indices):
    targets = stage.benefits
    face_indices = indices[stage.face_scored[indices]]
    return {name: [regress(stage.features[rows, :width], targets[rows, action])
                   for action, rows in enumerate((indices, face_indices))]
            for name, width in FEATURE_COUNTS.items()}


def predict(features, name, model):
    inputs = features[:, :FEATURE_COUNTS[name]]
    return np.column_stack([((inputs - fit['center']) / fit['scale']) @ fit['weight'] + fit['bias'] for fit in model])


def correlation(prediction, target):
    if len(prediction) < 2 or np.ptp(prediction) <= 1e-12 or np.ptp(target) <= 1e-12:
        return None
    return float(np.corrcoef(prediction, target)[0, 1])


def selected_actions(predicted, availability):
    scores = np.column_stack((np.zeros(len(predicted)), predicted))
    scores[availability == 0, 2] = -np.inf
    return scores.argmax(axis=1)


def evaluate(stage, actions, predicted=None):
    losses = stage.losses[np.arange(len(actions)), actions]
    logits = stage.candidates[np.arange(len(stage.sample_ids)), actions[stage.inverse]]
    result = dict(mAP=float(batch_map(logits[None], stage.targets)[0]), image_bce=float(losses.mean()),
                  mean_realized_gain=float((stage.losses[:, 0] - losses).mean()),
                  action_counts=dict(zip(ACTIONS, np.bincount(actions, minlength=len(ACTIONS)).tolist())))
    if predicted is not None:
        benefits = stage.benefits
        result['action_gain_correlation'] = dict(person=correlation(predicted[:, 0], benefits[:, 0]),
                                                 face=correlation(predicted[stage.face_scored, 1], benefits[stage.face_scored, 1]))
    return result


def train(stage):
    count = len(stage.image_ids)
    if count < FOLD_COUNT:
        raise ValueError('Too few original images for the TRAIN folds')
    order = np.random.default_rng(SEED).permutation(count)
    fold = np.empty(count, dtype=np.int64)
    fold[order] = np.arange(count) % FOLD_COUNT
    oof = {name: np.empty((count, 2)) for name in FEATURE_COUNTS}
    for k in range(FOLD_COUNT):
        models = fit_models(stage, np.flatnonzero(fold != k))
        for name, model in models.items():
            oof[name][fold == k] = predict(stage.features[fold == k], name, model)
    metrics = {name: evaluate(stage, selected_actions(predicted, stage.availability), predicted)
               for name, predicted in oof.items()}
    return fit_models(stage, np.arange(count)), metrics, fold, oof


def shuffled_metrics(stage, model):
    rng = np.random.default_rng(SEED)
    features = stage.features.copy()
    groups = [np.flatnonzero(stage.availability == group) for group in range(3)]
    rows = []
    for _ in range(SHUFFLES):
        for group in groups:
            cycle = rng.permutation(group)
            features[cycle, -1] = stage.features[np.roll(cycle, 1), -1]
        predicted = predict(features, 'box_attention', model)
        rows.append(evaluate(stage, selected_actions(predicted, stage.availability), predicted))
    keys = ('mAP', 'image_bce', 'mean_realized_gain')
    return dict(repeats=SHUFFLES, mean={key: float(np.mean([row[key] for row in rows])) for key in keys}, rows=rows)


def report(directory, split, stage, models):
    metrics = {'fixed': evaluate(stage, np.zeros(len(stage.image_ids), dtype=np.int64))}
    predictions = dict(image_ids=stage.image_ids, availability=stage.availability, face_scored=stage.face_scored,
                       action_benefits=stage.benefits)
    for name, model in models.items():
        predicted = predict(stage.features, name, model)
        actions = selected_actions(predicted, stage.availability)
        metrics[name] = evaluate(stage, actions, predicted)
        predictions[f'{name}_gain'] = predicted
        predictions[f'{name}_action'] = actions
    metrics['box_attention_shuffled'] = shuffled_metrics(stage, models['box_attention'])
    save_npz(directory / f'{split}_predictions.npz', **predictions)
    result = dict(images=len(stage.image_ids), people=len(stage.sample_ids), face_scored_images=int(stage.face_scored.sum()),
                  metrics=metrics)
    write_json(directory / f'{split}_metrics.json', result)
    return {name: row.get('mAP', row.get('mean')) for name, row in metrics.items()}


def assert_same_source(reference, other):
    keys = ('source', 'source_path', 'checkpoint_sha256', 'config_sha256', 'code_sha256')
    if any(reference.get(k) != other.get(k) for k in keys):
        raise ValueError('Capture splits do not share the same frozen branches and extraction code')


def verify_seal(directory):
    seal = read(directory / 'validation_seal.json')
    if (seal['fit_code_sha256'] != sha256_file(Path(__file__)) or set(seal['files']) != set(SEALED_FILES)):
        raise ValueError('Validation seal does not bind this fitting code and input set')
    for name, sha in seal['files'].items():
        require_digest(directory / name, sha)
    return seal


def run(split, smoke):
    directory = OUT / ('smoke' if smoke else 'formal')
    seal_path = directory / 'validation_seal.json'
    if split == 'val':
        if seal_path.exists():
            verify_seal(directory)
            print('Validation already sealed', flush=True)
            return
        training = read_stage(directory, 'train', smoke)
        validation = read_stage(directory, 'val', smoke)
        assert_same_source(training.identity, validation.identity)
        models, oof_metrics, fold, oof = train(training)
        save_npz(directory / 'train_oof.npz', image_ids=training.image_ids, fold=fold,
                 action_benefits=training.benefits, face_scored=training.face_scored, **oof)
        write_json(directory / 'fit.json', dict(seed=SEED, task=0, folds=FOLD_COUNT, ridge=RIDGE, actions=ACTIONS,
                                               features=INPUTS, models=models, train_oof_metrics=oof_metrics,
                                               train_identity=training.identity, smoke=smoke,
                                               transfer=float(TRANSFER),
                                               base_triplets=dict(keep=[.64, .16, .20], person=[.59, .21, .20],
                                                                  face=[.60, .15, .25]),
                                               objective='mean squared gain error + ridge times mean squared standardized slopes',
                                               face_fit='at least one scored reliable Face; average over all scored people'))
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
