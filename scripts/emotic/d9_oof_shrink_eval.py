"""Evaluate trained gates on official person rosters with the common full-TRAIN branches."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision
from scripts.emotic import d9_cls_anchored_gate_eval as anchor
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_oof_shrink_model as model
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchor_eval import per_image_bce
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_full_train_oof_eight_eval import lane
from scripts.emotic.d9_full_train_oof_eval import cohort_metadata
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_swap import paired_donors
from scripts.emotic.evaluate_d9_relation import write_json


ROOT = Path('output/d9_oof_shrink/seed1')
SOURCE = Path('../multi-lane-main-d9-cls-gate-eight') / eight.capture.OUT
ARMS = tuple(model.ARMS)
LIMITS = np.r_[0, np.cumsum(TASK_SIZES)]


def fit_paths(run, task):
    name = run / 'fit' / f'task{task}'
    return name.with_suffix('.pt'), name.with_suffix('.json')


def identity(run, out, source, tasks):
    files = [out / 'val_metrics.json', out / 'val_donors.npz']
    for task in tasks:
        files.extend(fit_paths(run, task))
        files.append(out / 'val_predictions' / f'task{task}.npz')
    return dict(phase=run.name, scope=out.name, tasks=list(tasks),
                inputs={str(path.relative_to(run)): sha256_file(path) for path in files},
                source_sha256=sha256_file(source / 'validation_seal.json'),
                code={p.name: sha256_file(p) for p in
                      (Path(__file__), Path(model.__file__), Path(__file__).with_name('d9_oof_shrink_fit.py'),
                       Path(__file__).with_name('d9_unrestricted_gate_model.py'), Path(eight.base_gate.__file__),
                       Path(anchor.__file__), Path(eight.__file__))})


def head_predictions(current, heads, run, task, donors):
    path, sidecar = fit_paths(run, task)
    info = read(sidecar)
    if info['task'] != task or info['phase'] != run.name:
        raise ValueError(f'Task {task} fit identity changed')
    require_digest(path, info['weights_sha256'])
    fit = torch.load(path, map_location='cpu', weights_only=True)
    patterns = anchor.face_patterns(current)
    scores, weights = {}, {}
    fixed_raw = torch.tensor([1., 0., 0.], dtype=torch.float64).softmax(0)
    for arm in ARMS:
        gate = model.build(*heads, alpha=model.ARMS[arm][1])
        gate.load_state_dict(fit['models'][arm])
        gate.eval()
        for buf, native in zip((gate.head_weights, gate.head_biases), heads):
            torch.testing.assert_close(buf, native.double(), rtol=0, atol=0)
        if arm == ARMS[0]:
            prepared = gate.prepare(current)
            raw = current.cls[current.score_rows].double()
            branches = torch.einsum('nvd,vcd->nvc', raw, gate.head_weights) + gate.head_biases
            numerator = np.e * branches[:, 0] + branches[:, 1]
            reference = torch.where(current.reliable[:, None], (numerator + branches[:, 2]) / (np.e + 2.),
                                    numerator / (np.e + 1.))
            fixed = gate._readout(prepared, fixed_raw.view(1, 3, 1).expand(len(patterns), 3, 512))
            torch.testing.assert_close(fixed, reference, rtol=0, atol=1e-9)
            scores['fixed'] = fixed.numpy()
        own, raw_gate = gate.forward_prepared(prepared)
        anchor.checked_gates(raw_gate, len(patterns))
        mean, usage = anchor.pooled_train_gates(patterns, fit['means'][arm])
        anchor.checked_gates(mean, len(patterns))
        scores[arm] = own.numpy()
        scores[arm + '_train_mean'] = gate._readout(prepared, mean).numpy()
        scores[arm + '_swap'] = np.stack([gate._readout(prepared, raw_gate[index]).float().numpy()
                                          for index in donors])
        effective = gate.effective(raw_gate[current.inverse], current.reliable)
        torch.testing.assert_close(effective.sum(1), torch.ones_like(effective[:, 0]), rtol=0, atol=1e-10)
        if torch.count_nonzero(effective[~current.reliable, 2]):
            raise ValueError('Unavailable Face contributes to a scored person')
        pooled = effective.new_zeros((len(patterns), 3)).index_add_(0, current.inverse, effective.mean(2))
        pooled /= torch.bincount(current.inverse, minlength=len(patterns)).unsqueeze(-1)
        present = gate.effective(raw_gate, torch.ones(len(raw_gate), dtype=torch.bool))
        weights[arm] = dict(raw_view_mean=raw_gate.mean((0, 2)).tolist(),
                            reliable_face_view_mean=present.mean((0, 2)).tolist(),
                            effective_image_view_mean=pooled.mean(0).tolist(), train_mean_fallback=usage)
    return scores, weights


def matched_rows(terminal, stage):
    reference = {pid: row for row, pid in enumerate(terminal.sample_ids)}
    rows = np.asarray([reference[pid] for pid in stage.sample_ids])
    np.testing.assert_array_equal(terminal.targets[rows, :stage.targets.shape[1]], stage.targets)
    np.testing.assert_array_equal(terminal.reliable[rows], stage.reliable)
    np.testing.assert_array_equal(terminal.image_ids[terminal.inverse[rows]], stage.image_ids[stage.inverse])
    return rows


def current_task_groups(y, logits, probabilities, owners, classes):
    losses = (np.logaddexp(0., logits) - logits * y).mean(1)
    result = {}
    for group, keep in (('any_marked', y.any(1)), ('none_marked', ~y.any(1))):
        high = (probabilities[keep] >= .9).any(1)
        images, inverse = np.unique(owners[keep], return_inverse=True)
        bce = (np.bincount(inverse, weights=losses[keep]) / np.bincount(inverse)).mean() if len(images) else None
        result[group] = dict(people=int(keep.sum()), images=len(images), image_bce=None if bce is None else float(bce),
                             any_p90_people=int(high.sum()), any_p90_rate=float(high.mean()) if len(high) else None)
    if 'Sadness' in classes:
        c = classes.index('Sadness')
        n = min(100, len(y))
        # Official per-class AP ranks sigmoid(float32) with this sort.
        order = probabilities[:, c].argsort()[::-1]
        result['Sadness_top100'] = dict(k=n, marked=int(y[order[:n], c].sum()),
                                        positives_total=int(y[:, c].sum()))
    return result


def summarize(stage, predictions, classes, task_columns):
    y = stage.targets.numpy()
    metrics, swaps = {}, {}
    current = list(classes[task_columns])
    for name, values in predictions.items():
        if name.endswith('_swap'):
            maps = batch_map(values, y)
            losses = [float(per_image_bce(stage, torch.from_numpy(z)).mean()) for z in values]
            swaps[name[:-5]] = dict(mean_mAP=float(maps.mean()), mean_image_bce=float(np.mean(losses)),
                                    per_repeat_mAP=maps.tolist(), per_repeat_image_bce=losses)
            continue
        logits = torch.from_numpy(values)
        prob = logits.float().sigmoid().numpy()
        aps = {name: 100 * average_precision(p, t) for name, p, t in zip(classes, prob.T, y.T)}
        metrics[name] = dict(mAP=float(np.mean(list(aps.values()))),
                             image_bce=float(per_image_bce(stage, logits).mean()), class_AP=aps,
                             current_task_diagnostics=current_task_groups(
                                 y[:, task_columns].astype(bool), values[:, task_columns].astype(np.float64),
                                 prob[:, task_columns], stage.inverse.numpy(), current))
    return metrics, swaps


@torch.inference_mode()
def evaluate(run, out, source, tasks, split):
    smoke = run.name == 'smoke'
    source_seal = source / 'validation_seal.json'
    if split == 'val':
        signed = read(source_seal)['files']
        for name in ('val.json', 'val.npz'):
            require_digest(source / name, signed[name])
    block, final = eight.read_capture(source, split, len(TASK_SIZES) - 1, smoke,
                                      sha256_file(source_seal) if split == 'test' else None)
    checkpoint = eight.checkpoint_state(block.identity)
    donors, _, movable = paired_donors(final)
    donors = donors[1:]
    save_npz(out / f'{split}_donors.npz', image_ids=final.image_ids, donor_indices=donors,
             counts=final.counts, roster_reliable=final.roster_reliable.numpy())
    all_scores, summaries, stages = {}, {}, []
    for task in tasks:
        heads = eight.head_rows(checkpoint, task)
        all_scores[task], summaries[task] = head_predictions(lane(final, task), heads, run, task, donors)
        native, _ = eight.capture.read_native(split, task)
        _, stage = eight.select_stage(block, native, split, smoke)
        rows = matched_rows(final, stage)
        current = slice(int(LIMITS[task]), int(LIMITS[task + 1]))
        if out.name == 'eight':
            columns, parts = slice(0, current.stop), range(task + 1)
            task_columns = current
        else:
            columns, parts = current, (task,)
            task_columns = slice(None)
        stage = replace(stage, targets=stage.targets[:, columns])
        arrays = {k: np.concatenate([all_scores[h][k][..., rows, :] for h in parts], axis=-1)
                  for k in all_scores[task]}
        classes = list(CLASS_ORDER[columns])
        metrics, swaps = summarize(stage, arrays, classes, task_columns)
        pred = out / f'{split}_predictions/task{task}.npz'
        save_npz(pred, **cohort_metadata(stage), **arrays)
        stages.append(dict(task=task, people=len(stage.sample_ids), images=len(stage.image_ids), classes=classes,
                           target_scope='cumulative_seen' if out.name == 'eight' else 'current_head',
                           metrics=metrics, swaps=swaps, prediction_sha256=sha256_file(pred)))
        print(split, task, {k: round(metrics[k]['mAP'], 4) for k in ('fixed', *ARMS)}, flush=True)
    report = dict(phase=run.name, scope=out.name, split=split, stages=stages,
                  final_roster_head_weights=summaries, movable_final_images=int(movable),
                  swap_repeats=len(donors), input_sha256=sha256_file(source / f'{split}.npz'))
    if out.name == 'eight':
        report['aggregate'] = {name: dict(final_mAP=stats['mAP'], final_image_bce=stats['image_bce'],
                                           average_mAP=float(np.mean([s['metrics'][name]['mAP'] for s in stages])))
                               for name, stats in stages[-1]['metrics'].items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'formal'))
    parser.add_argument('scope', choices=('pilot', 'eight'))
    parser.add_argument('split', choices=('val', 'test'))
    args = parser.parse_args()
    run, source = ROOT / args.phase, SOURCE / args.phase
    out = run / args.scope
    tasks = (0, 6) if args.scope == 'pilot' else tuple(range(len(TASK_SIZES)))
    lock = out / 'validation_seal.json'
    if args.split == 'test' or lock.exists():
        if read(lock) != identity(run, out, source, tasks):
            raise ValueError('Validation seal no longer matches models, results, source, or code')
        if args.split == 'val':
            return
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    report = evaluate(run, out, source, tasks, args.split)
    if args.split == 'test':
        report['validation_seal_sha256'] = sha256_file(lock)
    write_json(out / f'{args.split}_metrics.json', report)
    if args.split == 'val':
        write_json(lock, identity(run, out, source, tasks))


if __name__ == '__main__':
    main()
