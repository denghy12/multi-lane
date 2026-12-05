"""Evaluate full-TRAIN exposure arms on a common production Task 0 endpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as anchor
from scripts.emotic import d9_full_train_oof_capture as capture
from scripts.emotic import d9_full_train_oof_fit as fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_classwise_gate_audit import replay_metrics
from scripts.emotic.d9_classwise_gate_eval import complete_original_check, metrics
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_full_train_oof_partition import FOLDS
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_swap import REPEATS, SEED, paired_donors
from scripts.emotic.evaluate_d9_relation import write_json


ARMS = ('full_seen', 'fold_seen', 'oof')
FIXED = 'fixed_anchor'
OWN = (FIXED, *ARMS, *(f'{name}_train_mean' for name in ARMS))
CONTRASTS = (
    ('oof', 'full_seen'), ('oof', 'fold_seen'), ('fold_seen', 'full_seen'),
    *((name, FIXED) for name in ARMS),
    *((name, f'{name}_train_mean') for name in ARMS),
    *((name, f'{name}_swap') for name in ARMS),
)


def validation_identity(anchored, out, mode):
    named = ('folds.json', 'val_metrics.json', 'val_predictions.npz', 'val_swap_predictions.npz',
             *(f'capture/fold{fold}/{split}.{suffix}'
               for fold in range(FOLDS) for split in ('train', 'val') for suffix in ('npz', 'json')))
    files = [*(out / name for name in named), *fit.fit_paths(out)]
    modules = (Path(__file__), Path(capture.__file__), Path(fit.__file__))
    return dict(mode=mode, anchored_seal_sha256=sha256_file(anchored / 'validation_seal.json'),
                files={str(path.relative_to(out)): sha256_file(path) for path in files},
                code_sha256={path.name: sha256_file(path) for path in modules})


def cohort_metadata(stage):
    return dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids, inverse=stage.inverse.numpy(),
                reliable=stage.reliable.numpy(), labels=stage.targets.numpy())


def match_cohort(reference, other):
    for field, target in cohort_metadata(reference).items():
        np.testing.assert_array_equal(cohort_metadata(other)[field], target)
    for field in ('counts', 'roster_ids', 'roster_reliable', 'roster_inverse', 'score_rows'):
        np.testing.assert_array_equal(np.asarray(getattr(reference, field)), np.asarray(getattr(other, field)))


def predict(stage, heads, gates, train_means, donors, production=False):
    gate = gates['full_seen']
    prepared = fit.prepare_for_model(stage, gate, heads)
    fixed = AnchorGate('fixed', gate.head_weights, gate.head_biases).eval()
    fixed_logits, _ = fixed.forward_prepared(prepared)
    torch.testing.assert_close(fixed_logits, prepared.reference, rtol=0, atol=1e-9)
    scores, swapped, diagnostics = {FIXED: fixed_logits.numpy()}, {}, {}
    patterns = anchor.face_patterns(stage)
    for name, gate in gates.items():
        logits, weights = gate.forward_prepared(prepared)
        scores[name] = logits.numpy()
        means, usage = anchor.pooled_train_gates(patterns, train_means[name])
        scores[f'{name}_train_mean'] = gate.forward_prepared(prepared, gate_override=means)[0].numpy()
        if production:
            replay = complete_original_check(gate, stage, prepared, weights, logits)
            diagnostics[name] = dict(original_replay=replay, train_pool_fallback=usage)
        borrowed = []
        for donor in donors:
            current, _ = gate.forward_prepared(prepared, gate_override=weights[donor])
            borrowed.append(current.float().numpy())
        swapped[name] = np.stack(borrowed)
    return scores, swapped, diagnostics


def point_values(map_values, loss_values):
    offset = len(OWN)
    output = {}
    for metric, vector in zip(('mAP', 'image_bce'), (map_values, loss_values)):
        values = dict(zip(OWN, vector[:offset]))
        for i, arm in enumerate(ARMS):
            values[f'{arm}_swap'] = float(vector[offset + i * REPEATS:offset + (i + 1) * REPEATS].mean())
        output[metric] = values
    return output


def bootstrap(stage, scores, swapped, draws):
    combined = np.concatenate([np.stack([scores[name].astype(np.float32) for name in OWN]),
                               *(swapped[name] for name in ARMS)], axis=0)
    y, owners = stage.targets.numpy(), stage.inverse.numpy()
    counts = np.bincount(owners)
    groups = np.split(np.argsort(owners, kind='stable'), counts.cumsum()[:-1])
    loss = np.stack([per_image_bce(stage, torch.from_numpy(logits)) for logits in combined])
    actual = point_values(batch_map(combined, y), loss.mean(axis=1))
    rng = np.random.default_rng(SEED)
    changes = {metric: [] for metric in actual}
    for _ in range(draws):
        sample = rng.integers(len(groups), size=len(groups))
        rows = np.concatenate([groups[i] for i in sample])
        values = point_values(batch_map(combined[:, rows], y[rows]), loss[:, sample].mean(axis=1))
        for metric, points in values.items():
            changes[metric].append([points[left] - points[right] for left, right in CONTRASTS])
    contrasts = {}
    for metric, values in actual.items():
        bounds = np.quantile(changes[metric], [.025, .975], axis=0).T
        contrasts[metric] = {f'{left}_minus_{right}': dict(delta=float(values[left] - values[right]),
                                                         interval_95=ci.tolist())
                             for (left, right), ci in zip(CONTRASTS, bounds)}
    return contrasts


def verified_metrics(stage, scores, swapped):
    results = {name: metrics(stage, logits) for name, logits in scores.items()}
    metadata = cohort_metadata(stage)
    for name, logits in scores.items():
        replay = replay_metrics(logits, metadata['labels'], metadata['inverse'])
        for key in ('mAP', 'image_bce'):
            np.testing.assert_allclose(replay[key], results[name][key], atol=2e-8, rtol=0)
    swaps = {}
    for name, logits in swapped.items():
        assert len(logits) == REPEATS
        rows = [replay_metrics(row, metadata['labels'], metadata['inverse']) for row in logits]
        swaps[name] = {metric: [row[metric] for row in rows] for metric in ('mAP', 'image_bce')}
    return results, swaps


def compare_archive(anchored, archived, stage, split, fixed, bce, mode):
    if mode == 'smoke':
        # Smoke follows the original anchor capture's roster, which differs
        # from the eight-task smoke subset used by the archived BCE.
        path = anchored / f'{split}_predictions.npz'
        if split == 'val':
            require_digest(path, read(anchored / 'validation_seal.json')['files'][path.name])
        with np.load(path, allow_pickle=False) as old:
            np.testing.assert_array_equal(old['sample_ids'], stage.sample_ids)
            error = float(np.max(np.abs(old['fixed_anchor_logits'] - fixed)))
        np.testing.assert_allclose(error, 0, atol=1e-9, rtol=0)
        return {'fixed_anchor': error}
    saved = read(archived / f'{split}_metrics.json')
    path = archived / f'{split}_predictions/task0.npz'
    require_digest(path, saved['stages'][0]['prediction_sha256'])
    with np.load(path, allow_pickle=False) as old:
        for key, values in cohort_metadata(stage).items():
            np.testing.assert_array_equal(old[key], values)
        errors = {'fixed_anchor': float(np.max(np.abs(old[FIXED] - fixed))),
                  'bce': float(np.max(np.abs(old['bce'] - bce)))}
    np.testing.assert_allclose(errors['fixed_anchor'], 0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(errors['bce'], 0, atol=1e-8, rtol=0)
    return errors


@torch.inference_mode()
def run(args):
    out, anchored = args.out, args.anchored
    split, mode = args.split, args.mode
    seal = out / 'validation_seal.json'
    if split == 'test' or seal.exists():
        if read(seal) != validation_identity(anchored, out, mode):
            raise ValueError('Validation seal no longer matches the locked models, cohorts and code')
        if split == 'val':
            print('Validation already sealed', flush=True)
            return
    anchored_seal = anchored / 'validation_seal.json'
    if split == 'val':
        for name in ('val.npz', 'val.json'):
            require_digest(anchored / name, read(anchored_seal)['files'][name])
    stage = anchor.read_stage(anchored, split, mode == 'smoke',
                              sha256_file(anchored_seal) if split == 'test' else None)
    gates, details = fit.load_fit(out)
    patterns = details['train_mean_gates']
    donors, _, movable = paired_donors(stage)
    donors = torch.from_numpy(donors[1:])
    scores, swapped, checks = predict(stage, anchor.load_heads(stage), gates, patterns, donors, production=True)
    actual, swaps = verified_metrics(stage, scores, swapped)
    archive = compare_archive(anchored, args.baseline, stage, split, scores[FIXED], scores['full_seen'], mode)
    draws = 12 if mode == 'smoke' else 400
    comparisons = bootstrap(stage, scores, swapped, draws)
    reference = gates['full_seen']
    full_prepared = fit.prepare_for_model(stage, reference, anchor.load_heads(stage))
    fold_metrics, fold_predictions = [], {}
    for fold in range(FOLDS):
        same, heads = capture.load_capture(out, fold, split)
        match_cohort(stage, same)
        folded, shifted, _ = predict(same, heads, gates, patterns, donors)
        measured, diagnostic = verified_metrics(same, folded, shifted)
        drift = fit.frame_drift(full_prepared, fit.prepare_for_model(same, reference, heads),
                                reference.pca_basis, reference.pca_center)
        fold_metrics.append(dict(fold=fold, metrics=measured, swaps=diagnostic, frame_drift=drift))
        fold_predictions.update({f'fold{fold}_{key}': value for key, value in folded.items()})
        print(f'{split} fold {fold} reference / cyclic / OOF mAP: '
              f'{measured[FIXED]["mAP"]:.4f} / {measured["fold_seen"]["mAP"]:.4f} / {measured["oof"]["mAP"]:.4f}',
              flush=True)
    metadata = cohort_metadata(stage)
    predictions = out / f'{split}_predictions.npz'
    swaps_path = out / f'{split}_swap_predictions.npz'
    save_npz(predictions, **metadata, **scores, **fold_predictions)
    save_npz(swaps_path, **metadata, **swapped)
    if split == 'test':
        expected = sha256_file(seal)
    else:
        expected = None
    write_json(out / f'{split}_metrics.json',
               dict(split=split, mode=mode, images=len(stage.image_ids), people=len(stage.sample_ids),
                    roster_people=len(stage.roster_ids), swapped_images=movable, swap_repeats=REPEATS,
                    metrics=actual, swaps=swaps, comparisons=comparisons, fold_metrics=fold_metrics,
                    gate_checks=checks, archived_logit_max_abs_error=archive, bootstrap_draws=draws,
                    predictions_sha256=sha256_file(predictions), swap_predictions_sha256=sha256_file(swaps_path),
                    validation_seal_sha256=expected))
    if split == 'val':
        write_json(seal, validation_identity(anchored, out, mode))
    print(split, {name: round(row['mAP'], 4) for name, row in actual.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--anchored', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(parser.parse_args())
