"""Fit TRAIN-only reliability predictors and CLS gates; evaluate all incremental prefixes."""
import argparse
from dataclasses import replace
from pathlib import Path
import os

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, task_indices
from scripts.emotic import d9_cls_anchored_gate_eval as first
from scripts.emotic import d9_cls_gate_eight_eval as previous
from scripts.emotic import d9_viewclip_model as model
from scripts.emotic import d9_viewclip_capture as capture
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_gate_eight_model import make_task_folds
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json

TASKS = range(len(TASK_SIZES))
MODES = ('score_only', 'with_clip')


def code_signature():
    return {Path(p).name: sha256_file(Path(p)) for p in (__file__, model.__file__, capture.__file__)}


def clip_table(args, split):
    path = args.clip_dir / f'{split}_clip.npz'
    metadata = read(path.with_suffix('.json'))
    require_digest(path, metadata['sha256'])
    with np.load(path, allow_pickle=False) as data:
        ids, reliable, scores = (data[k] for k in ('roster_ids', 'roster_reliable', 'scores'))
        if tuple(data['classes']) != CLASS_ORDER or tuple(data['view_order']) != VIEWS:
            raise ValueError(f'CLIP score order differs: {path}')
    offsets = {person: i for i, person in enumerate(ids)}
    if (len(offsets) != len(ids) or scores.shape != (len(ids), 3, len(CLASS_ORDER))
            or not np.isfinite(scores).all() or reliable.dtype != bool
            or reliable.shape != (len(ids),) or np.any(scores[~reliable, 2] != 0)):
        raise ValueError(f'Invalid CLIP table: {path}')
    return offsets, reliable, scores


def matching_clip(table, stage, task):
    offsets, reliable, scores = table
    positions = np.asarray([offsets[k] for k in stage.roster_ids])
    np.testing.assert_array_equal(stage.roster_reliable.numpy(), reliable[positions])
    return scores[positions][:, :, list(task_indices(task))]


def source_heads(args, task):
    files = read(args.source / 'validation_seal.json')['files']
    name = f'fit/task{task}.pt'
    require_digest(args.source / name, files[name])
    state = torch.load(args.source / name, map_location='cpu', weights_only=True)
    return state['head_weights'], state['head_biases']


def fit_files(task):
    return (f'fit/task{task}.pt', f'fit/task{task}_oof.npz', f'fit/task{task}.json')


def fit(args, task, table):
    output, oof_path, meta = (args.out / name for name in fit_files(task))
    train_path = (args.task0_source / 'train.npz' if task == 0
                  else args.source / 'train' / f'task{task}.npz')
    prior_seal = args.task0_source if task == 0 else args.source
    expected_sha = read(prior_seal / 'validation_seal.json')['files'][str(train_path.relative_to(prior_seal))]
    require_digest(train_path, expected_sha)
    identity = dict(task=task, mode=args.mode, code=code_signature(),
                    source_seal=sha256_file(args.source / 'validation_seal.json'),
                    train_sha256=expected_sha, clip_sha256=read(args.clip_dir / 'train_clip.json')['sha256'])
    if meta.is_file():
        saved = read(meta)
        if identity != saved['identity']:
            raise ValueError(f'Stale task fit: {meta}')
        require_digest(output, saved['model_sha256'])
        require_digest(oof_path, saved['oof_sha256'])
        return
    if (args.out / 'validation_seal.json').exists():
        raise ValueError('Cannot refit a sealed study')
    output.parent.mkdir(parents=True, exist_ok=True)
    if task == 0:
        stage = first.read_stage(args.task0_source, 'train', args.smoke)
    else:
        _, stage = previous.read_capture(args.source, 'train', task, args.smoke)
    heads = source_heads(args, task)
    clip = matching_clip(table, stage, task)
    folds = make_task_folds(stage, task, smoke=args.smoke)
    states, histories = {}, {}
    arrays = dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids,
                  inverse=stage.inverse.numpy(), image_folds=folds)
    for mode in MODES:
        fitted, histories[mode], oof = model.fit_task(
            stage, *heads, task, clip, mode, smoke=args.smoke, folds=folds)
        for key, head in zip(('head_weights', 'head_biases'), heads):
            torch.testing.assert_close(getattr(fitted, key), head.double(), rtol=0, atol=0)
        states[mode] = fitted.state_dict()
        arrays.update({f'{mode}_{k}': np.asarray(value) for k, value in oof.items()})
    temporary = output.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(states, temporary)
    temporary.replace(output)
    save_npz(oof_path, **arrays)
    write_json(meta, dict(identity=identity, model_sha256=sha256_file(output),
                          oof_sha256=sha256_file(oof_path), histories=histories,
                          images=len(stage.image_ids), people=len(stage.sample_ids)))
    print(f'fit Task {task} complete: {len(stage.image_ids)} originals', flush=True)


def load_models(args):
    pairs = []
    for task in TASKS:
        path, _, meta = (args.out / n for n in fit_files(task))
        record = read(meta)
        if record['identity']['code'] != code_signature() or record['identity']['mode'] != args.mode:
            raise ValueError(f'Fit code or mode changed: {meta}')
        require_digest(path, record['model_sha256'])
        states = torch.load(path, map_location='cpu', weights_only=True)
        heads = source_heads(args, task)
        models = {}
        for mode in MODES:
            fitted = model.ReliabilityGate(*heads, mode)
            fitted.load_state_dict(states[mode], strict=True)
            models[mode] = fitted.eval()
        pairs.append(models)
    return pairs


def budget_row(predicted, actual, labels, owners, eligible):
    """Select the same person count across methods; average selected people within each original."""
    rows = np.flatnonzero(eligible)
    budget = (len(rows) + 4) // 5
    # Stable sort preserves official person order on ties, identically for both methods.
    selected = rows[np.argsort(-predicted[rows], kind='stable')[:budget]]
    values = actual[selected]
    groups, inverse, counts = np.unique(owners[selected], return_inverse=True, return_counts=True)
    image_mean = (float(np.mean(np.bincount(inverse, weights=values) / counts))
                  if budget else None)
    return dict(eligible_people=len(rows), selected_people=budget, selected_images=len(groups),
                selected_unmarked=int((labels[selected] == 0).sum()),
                helped=int((values > 0).sum()), harmed=int((values < 0).sum()),
                image_mean_actual_gain=image_mean, sum_actual_gain=float(values.sum()))


def diagnostics(arrays):
    branches = arrays['branches']
    actual = arrays['actual_gain']
    face = arrays['reliable']
    owners = arrays['inverse']
    result = {}
    for c in range(branches.shape[1]):
        y = arrays['labels'][:, c]
        high_face = face & (branches[:, c, 2] >= 0) & (branches[:, c, :2] < 0).all(axis=1)
        rows = {}
        for index, view in enumerate(VIEWS):
            valid = face if index == 2 else np.ones(len(y), dtype=bool)
            masks = {view: valid}
            if index == 2:
                masks['face_high_others_low'] = high_face
            for name, mask in masks.items():
                rows[name] = {mode: budget_row(arrays[f'{mode}_gain'][:, c, index],
                                               actual[:, c, index], y, owners, mask) for mode in MODES}
        result[CLASS_ORDER[c]] = rows
    return result


@torch.inference_mode()
def evaluate(args, split, table):
    models = load_models(args)
    old_lock = args.source / 'validation_seal.json'
    if split == 'val':
        require_digest(args.source / 'val.npz', read(old_lock)['files']['val.npz'])
    block, final = previous.read_capture(args.source, split, max(TASKS), args.smoke,
                                          sha256_file(old_lock) if split == 'test' else None)
    by_id = {person: i for i, person in enumerate(final.sample_ids)}
    stages = []
    # Each gate sees the full annotated roster of each original. Its inputs do not depend
    # on which other images or which persons will be scored at an earlier prefix.
    heads = []
    for task in TASKS:
        cols = list(task_indices(task))
        stage = replace(final, cls=final.cls[:, task], targets=final.targets[:, cols],
                        branch_logits=final.branch_logits[:, cols])
        clip = matching_clip(table, stage, task)
        scores = {}
        for mode in MODES:
            inferred = models[task][mode].evaluate(stage, clip)
            scores[mode] = inferred['logits'].numpy()
            scores[f'{mode}_gain'] = inferred['gain'].numpy()
            if mode == MODES[0]:
                branches = inferred['branches']
                scores.update(fixed_anchor=inferred['fixed'].numpy(), branches=branches.numpy(),
                              actual_gain=model.action_gains(branches, stage.reliable, stage.targets).numpy())
            else:
                np.testing.assert_allclose(inferred['fixed'].numpy(), scores['fixed_anchor'], rtol=0, atol=1e-9)
        heads.append(scores)

    for task in TASKS:
        native, _ = previous.capture.read_native(split, task)
        _, stage = previous.select_stage(block, native, split, args.smoke)
        ix = np.asarray([by_id[k] for k in stage.sample_ids])
        width = sum(TASK_SIZES[:task + 1])
        np.testing.assert_array_equal(final.targets[ix, :width].numpy(), stage.targets.numpy())
        np.testing.assert_array_equal(final.reliable[ix].numpy(), stage.reliable.numpy())
        arrays = {k: np.concatenate([h[k][ix] for h in heads[:task + 1]], axis=1) for k in heads[0]}
        arrays.update(sample_ids=stage.sample_ids, image_ids=stage.image_ids, inverse=stage.inverse.numpy(),
                      reliable=stage.reliable.numpy(), labels=stage.targets.numpy())
        old_path = args.source / f'{split}_predictions' / f'task{task}.npz'
        with np.load(old_path, allow_pickle=False) as old:
            for k in ('sample_ids', 'image_ids', 'inverse', 'reliable', 'labels'):
                np.testing.assert_array_equal(arrays[k], old[k])
            np.testing.assert_allclose(arrays['fixed_anchor'], old['fixed_anchor'], atol=1e-9, rtol=0)
        pred = args.out / f'{split}_predictions' / f'task{task}.npz'
        save_npz(pred, **arrays)
        scores = {m: previous.prefix_metrics(stage, torch.from_numpy(arrays[m])) for m in ('fixed_anchor', *MODES)}
        stages.append(dict(task=task, images=len(stage.image_ids), people=len(ix), prefix_width=width,
                           prediction_sha256=sha256_file(pred), metrics=scores, actions=diagnostics(arrays)))
        print(split, task, {m: round(s['mAP'], 3) for m, s in scores.items()}, flush=True)
    aggregate = {m: dict(final_mAP=stages[-1]['metrics'][m]['mAP'],
                         average_mAP=float(np.mean([s['metrics'][m]['mAP'] for s in stages])))
                 for m in ('fixed_anchor', *MODES)}
    write_json(args.out / f'{split}_metrics.json', dict(split=split, smoke=args.smoke, stages=stages,
                                                       aggregate=aggregate))


def validation_identity(args):
    files = [name for t in TASKS for name in fit_files(t)]
    files.extend(f'val_predictions/task{t}.npz' for t in TASKS)
    files.append('val_metrics.json')
    return dict(code_sha256=code_signature(), mode=args.mode,
                files={name: sha256_file(args.out / name) for name in files},
                train_clip_sha256=sha256_file(args.clip_dir / 'train_clip.npz'),
                val_clip_sha256=sha256_file(args.clip_dir / 'val_clip.npz'),
                source_seal_sha256=sha256_file(args.source / 'validation_seal.json'),
                task0_source_seal_sha256=sha256_file(args.task0_source / 'validation_seal.json'))


def run(args):
    args.smoke = args.mode == 'smoke'
    seal = args.out / 'validation_seal.json'
    if args.phase == 'fit':
        table = clip_table(args, 'train')
        for task in TASKS if args.task is None else (args.task,):
            fit(args, task, table)
        return
    if seal.exists():
        if validation_identity(args) != read(seal):
            raise ValueError('Validation seal differs from current inputs, models or predictions')
        if args.phase == 'val':
            return
    elif args.phase == 'test':
        raise ValueError('Complete and seal Validation before Test')
    evaluate(args, args.phase, clip_table(args, args.phase))
    if args.phase == 'val':
        write_json(seal, validation_identity(args))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('fit', 'val', 'test'))
    parser.add_argument('--mode', choices=('formal', 'smoke'), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--task0-source', type=Path, required=True)
    parser.add_argument('--clip-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--task', type=int, choices=TASKS)
    args = parser.parse_args()
    if args.task is not None and args.phase != 'fit':
        parser.error('--task applies only to fit')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args)
