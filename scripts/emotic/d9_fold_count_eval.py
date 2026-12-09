"""Compare Task 0 three-, five-, and seven-fold training of the same B gate."""

import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as anchor
from scripts.emotic import d9_full_train_oof_capture as capture
from scripts.emotic import d9_full_train_oof_fit as fold_fit
from scripts.emotic import d9_oof_shrink_model as gate
from scripts.emotic import d9_pca_width_fit as pca
from scripts.emotic import d9_unrestricted_gate_model as free_gate
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_classwise_gate_eval import complete_original_check, metrics
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_full_train_loss_eight_fit import state_parity
from scripts.emotic.d9_full_train_oof_eval import cohort_metadata
from scripts.emotic.d9_oof_shrink_fit import archive_cwd
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_swap import REPEATS, SEED, paired_donors
from scripts.emotic.evaluate_d9_relation import write_json


FOLDS = (3, 5, 7)
ROOT = Path('output/d9_fold_count/seed1')
COMPARISON = ROOT / 'compare_3_5_7'
ANCHOR = Path('../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1')
LEGACY_REPO = Path('../multi-lane-main-d9-full-train-oof-cls')
LEGACY_OUTPUT = Path('output/d9_full_train_oof_cls/seed1')
ARCHIVED_B = Path('../multi-lane-main-d9-oof-shrink-gate/output/d9_oof_shrink/seed1')
STEPS = {'smoke': 5, 'formal': 100}


def legacy_capture():
    """Use the archived reader so its code signature remains verifiable."""
    path = (LEGACY_REPO / 'scripts/emotic/d9_full_train_oof_capture.py').resolve()
    spec = importlib.util.spec_from_file_location('archived_task0_capture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fold_directory(k, mode):
    if k == 5:
        return LEGACY_REPO / LEGACY_OUTPUT / mode
    return ROOT / f'k{k}' / mode


def code_digests():
    modules = (Path(__file__), Path(capture.__file__), Path(fold_fit.__file__),
               Path(gate.__file__), Path(free_gate.__file__), Path(pca.__file__),
               Path(anchor.__file__))
    result = {path.name: sha256_file(path) for path in modules}
    result['legacy_capture'] = sha256_file(
        LEGACY_REPO / 'scripts/emotic/d9_full_train_oof_capture.py')
    return result


def fit_identity(mode):
    paths = [ANCHOR / mode / name for name in ('validation_seal.json', 'train.npz', 'train.json')]
    for k in FOLDS:
        directory = fold_directory(k, mode)
        paths.append(directory / 'folds.json')
        for fold in range(k):
            paths.extend(capture.capture_paths(directory, fold, 'train'))
    paths.extend(ARCHIVED_B / mode / 'fit' / f'task0.{suffix}' for suffix in ('pt', 'json'))
    return dict(mode=mode, task=0, folds=list(FOLDS), seed=SEED, steps=STEPS[mode],
                method='B_full_one_free_gate', objective='image_equal_bce',
                pca='shared_full_seen_train_32', lr=free_gate.LEARNING_RATE,
                weight_decay=free_gate.WEIGHT_DECAY,
                source_files={str(path): sha256_file(path) for path in paths}, code=code_digests())


def collect(mode, k, stage, model, loader):
    directory = fold_directory(k, mode)
    partition = read(directory / 'folds.json')
    if (partition['n_folds'] != k or partition['mode'] != mode or partition['task'] != 0
            or partition['all_image_ids'] != stage.image_ids.tolist()
            or partition['all_score_ids'] != stage.sample_ids.tolist()
            or partition['source_seal_sha256'] != sha256_file(ANCHOR / mode / 'validation_seal.json')):
        raise ValueError(f'K={k} does not use the same Task 0 TRAIN originals and labels')
    if k == 5:
        with archive_cwd(LEGACY_REPO):
            assembled = fold_fit.collect_train(LEGACY_OUTPUT / mode, stage, model, partition,
                                               capture_loader=loader.load_capture)
    else:
        assembled = fold_fit.collect_train(directory, stage, model, partition)
    return assembled['oof'], partition


def fit(mode):
    out = COMPARISON / mode
    out.mkdir(parents=True, exist_ok=True)
    identity = fit_identity(mode)
    weights, sidecar = out / 'fit.pt', out / 'fit.json'
    if sidecar.exists():
        previous = read(sidecar)
        if previous['identity'] != identity:
            raise ValueError('Existing fold-count fit has different inputs or code')
        require_digest(weights, previous['weights_sha256'])
        print('Existing fit verified', flush=True)
        return
    if (out / 'validation_seal.json').exists():
        raise ValueError('Cannot refit after Validation has been sealed')
    source = ANCHOR / mode
    seal = read(source / 'validation_seal.json')
    for name in ('train.npz', 'train.json'):
        require_digest(source / name, seal['files'][name])
    stage = anchor.read_stage(source, 'train', mode == 'smoke')
    heads = anchor.load_heads(stage)
    template = gate.build(*heads, 1.)
    center, basis, _ = pca.shared_pca(template.prepare(stage))
    loader = legacy_capture()
    models, means, reports = {}, {}, {}
    patterns = anchor.face_patterns(stage)
    for k in FOLDS:
        model = gate.build(*heads, 1.)
        model.pca_center.copy_(center)
        model.pca_basis.copy_(basis[:, :model.pca_basis.shape[1]])
        prepared, partition = collect(mode, k, stage, model, loader)
        history = gate.train_prepared(prepared, model, stage.targets, STEPS[mode])
        with torch.no_grad():
            logits, raw = model.forward_prepared(prepared)
            anchor.checked_gates(raw, len(patterns))
            means[f'k{k}'] = anchor.training_mean_gates(patterns, raw)
        reports[f'k{k}'] = dict(history=history, train_metrics=metrics(stage, logits.numpy()),
                                 fold_training_images=[p['train_images'] for p in partition['folds']],
                                 fold_held_images=[len(p['holdout_images']) for p in partition['folds']])
        models[f'k{k}'] = model.state_dict()
        print(f'K={k}: {len(stage.image_ids)} TRAIN originals, '
              f'final BCE {history["final_bce"]:.6f}', flush=True)
    archived = ARCHIVED_B / mode / 'fit/task0.pt'
    archived_meta = read(archived.with_suffix('.json'))
    require_digest(archived, archived_meta['weights_sha256'])
    original = torch.load(archived, map_location='cpu', weights_only=True)
    parity = state_parity(models['k5'], original['models']['B'], 'five-fold archived B gate')
    temporary = weights.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(models=models, means=means), temporary)
    temporary.replace(weights)
    write_json(sidecar, dict(identity=identity, weights_sha256=sha256_file(weights), reports=reports,
                            train_images=len(stage.image_ids), train_people=len(stage.sample_ids),
                            archived_B_state_max_abs_error=parity))


def load_models(mode, heads):
    out = COMPARISON / mode
    info = read(out / 'fit.json')
    if info['identity'] != fit_identity(mode):
        raise ValueError('Fit inputs or code changed before evaluation')
    require_digest(out / 'fit.pt', info['weights_sha256'])
    payload = torch.load(out / 'fit.pt', map_location='cpu', weights_only=True)
    models = {}
    for k in FOLDS:
        name = f'k{k}'
        model = gate.build(*heads, 1.)
        model.load_state_dict(payload['models'][name])
        for stored, current in zip((model.head_weights, model.head_biases), heads):
            torch.testing.assert_close(stored, current.double(), rtol=0, atol=0)
        models[name] = model.eval()
    return models, payload['means']


def validation_identity(mode):
    out = COMPARISON / mode
    files = ('fit.pt', 'fit.json', 'val_metrics.json', 'val_predictions.npz',
             'val_swap_predictions.npz', 'val_donors.npz', 'selection.json')
    return dict(mode=mode, folds=list(FOLDS), code=code_digests(),
                source_seal_sha256=sha256_file(ANCHOR / mode / 'validation_seal.json'),
                files={name: sha256_file(out / name) for name in files})


def comparisons(stage, scores, swapped, draws):
    names = list(scores)
    combined = np.concatenate([np.stack([scores[name] for name in names]),
                               *(swapped[f'k{k}'] for k in FOLDS)])
    counts = np.bincount(stage.inverse.numpy())
    groups = np.split(np.argsort(stage.inverse.numpy(), kind='stable'), counts.cumsum()[:-1])
    losses = np.stack([per_image_bce(stage, torch.from_numpy(row)) for row in combined])

    def values(vector):
        result = dict(zip(names, vector[:len(names)]))
        for index, k in enumerate(FOLDS):
            start = len(names) + index * REPEATS
            result[f'k{k}_swap'] = float(vector[start:start + REPEATS].mean())
        return result

    contrasts = [(f'k{k}', 'k5') for k in FOLDS if k != 5]
    for k in FOLDS:
        contrasts.extend((f'k{k}', other) for other in ('fixed', f'k{k}_train_mean', f'k{k}_swap'))
    actual = dict(mAP=values(batch_map(combined, stage.targets.numpy())),
                  image_bce=values(losses.mean(axis=1)))
    random = np.random.default_rng(SEED)
    sampled_deltas = {metric: [] for metric in actual}
    for _ in range(draws):
        sample = random.integers(len(groups), size=len(groups))
        rows = np.concatenate([groups[index] for index in sample])
        resampled = dict(mAP=values(batch_map(combined[:, rows], stage.targets.numpy()[rows])),
                         image_bce=values(losses[:, sample].mean(axis=1)))
        for metric, vector in resampled.items():
            sampled_deltas[metric].append([vector[left] - vector[right] for left, right in contrasts])
    results = {}
    for metric, vector in actual.items():
        intervals = np.quantile(sampled_deltas[metric], [.025, .975], axis=0).T
        results[metric] = {f'{left}_minus_{right}': dict(delta=float(vector[left] - vector[right]),
                                                       interval_95=bounds.tolist())
                           for (left, right), bounds in zip(contrasts, intervals)}
    return results


@torch.inference_mode()
def evaluate(mode, split):
    out, source = COMPARISON / mode, ANCHOR / mode
    lock = out / 'validation_seal.json'
    if split == 'test' or lock.exists():
        if read(lock) != validation_identity(mode):
            raise ValueError('Validation seal differs from this fitted comparison')
        if split == 'val':
            print('Existing Validation seal verified', flush=True)
            return
    source_lock = source / 'validation_seal.json'
    if split == 'val':
        for name in ('val.npz', 'val.json'):
            require_digest(source / name, read(source_lock)['files'][name])
    stage = anchor.read_stage(source, split, mode == 'smoke',
                              sha256_file(source_lock) if split == 'test' else None)
    heads = anchor.load_heads(stage)
    models, means = load_models(mode, heads)
    first = models[f'k{FOLDS[0]}']
    prepared = first.prepare(stage)
    donor_indices, _, movable = paired_donors(stage)
    donors = torch.from_numpy(donor_indices[1:])
    patterns = anchor.face_patterns(stage)
    scores, swapped, checks = {'fixed': prepared.reference.numpy()}, {}, {}
    for name, model in models.items():
        logits, raw = model.forward_prepared(prepared)
        anchor.checked_gates(raw, len(patterns))
        mean, usage = anchor.pooled_train_gates(patterns, means[name])
        scores[name] = logits.numpy()
        scores[name + '_train_mean'] = model._readout(prepared, mean).numpy()
        swapped[name] = np.stack([model._readout(prepared, raw[index]).numpy() for index in donors])
        checks[name] = dict(replay=complete_original_check(model, stage, prepared, raw, logits),
                            train_mean_fallback=usage)
    actual = {name: metrics(stage, logits) for name, logits in scores.items()}
    swaps = {name: dict(mean_mAP=float(batch_map(logits, stage.targets.numpy()).mean()),
                       mean_image_bce=float(np.mean([per_image_bce(stage, torch.from_numpy(row)).mean()
                                                    for row in logits]))) for name, logits in swapped.items()}
    draws = 12 if mode == 'smoke' else 400
    contrasts = comparisons(stage, scores, swapped, draws)
    metadata = cohort_metadata(stage)
    save_npz(out / f'{split}_predictions.npz', **metadata, **scores)
    save_npz(out / f'{split}_swap_predictions.npz', **metadata, **swapped)
    save_npz(out / f'{split}_donors.npz', image_ids=stage.image_ids, donor_indices=donor_indices[1:])
    write_json(out / f'{split}_metrics.json', dict(mode=mode, split=split, task=0,
        images=len(stage.image_ids), people=len(stage.sample_ids), metrics=actual, swaps=swaps,
        comparisons=contrasts, gate_checks=checks, bootstrap_draws=draws, swap_repeats=REPEATS,
        movable_images=int(movable), input_sha256=sha256_file(source / f'{split}.npz'),
        validation_seal_sha256=sha256_file(lock) if split == 'test' else None))
    if split == 'val':
        chosen = max(FOLDS, key=lambda k: actual[f'k{k}']['mAP'])
        write_json(out / 'selection.json', dict(selected_k=chosen, criterion='Validation mAP, smaller K on exact tie',
            candidates=list(FOLDS), validation_mAP={str(k): actual[f'k{k}']['mAP'] for k in FOLDS},
            scope='Task 0, seed 1, B gate, equal stage-one update budget'))
        write_json(lock, validation_identity(mode))
    print(split, {name: round(result['mAP'], 4) for name, result in actual.items()}, flush=True)


def report(mode):
    out = COMPARISON / mode
    if read(out / 'validation_seal.json') != validation_identity(mode):
        raise ValueError('Report requires matching Validation seal')
    validation, test = (read(out / f'{split}_metrics.json') for split in ('val', 'test'))
    if test['validation_seal_sha256'] != sha256_file(out / 'validation_seal.json'):
        raise ValueError('Test was evaluated under a different Validation seal')
    selection = read(out / 'selection.json')
    rows = []
    for name in ('fixed', *(f'k{k}' for k in FOLDS)):
        rows.append(dict(method=name, validation_mAP=validation['metrics'][name]['mAP'],
                         test_mAP=test['metrics'][name]['mAP'], test_image_bce=test['metrics'][name]['image_bce']))
    write_json(out / 'summary.json', dict(selection=selection, results=rows,
        test_comparisons=test['comparisons'], model_count={str(k): k for k in FOLDS},
        shared_full_train_model_sets=1, five_fold_models_reused=True))
    lines = ['# Task 0 折数对照', '', '三组共享同一套全量 TRAIN 三路、投影、旧 Full 头及 PCA。',
             '每套分折三路使用相同的训练更新次数，第二阶段使用全部 4,817 张 TRAIN 原图。' if mode == 'formal'
             else '本文件为真实小批量预检结果。', '',
             '| 方法 | Validation mAP | Test mAP | Test 图均 BCE |', '|---|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["method"]} | {row["validation_mAP"]:.4f} | {row["test_mAP"]:.4f} | '
                     f'{row["test_image_bce"]:.6f} |')
    lines.extend(['', f'Validation 选中 {selection["selected_k"]} 折。Test 同时报出预先指定的全部折数。',
                  '结果范围为 Task 0、seed 1，以及每折相同训练更新预算的当前 B 门控。',
                  'summary.json 包含按原图配对抽样的差值区间，另报 TRAIN 共用均值及同条件换图。', ''])
    (out / 'summary.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit', 'val', 'test', 'report'))
    parser.add_argument('--mode', required=True, choices=tuple(STEPS))
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    if args.command == 'fit':
        fit(args.mode)
    elif args.command == 'report':
        report(args.mode)
    else:
        evaluate(args.mode, args.command)
