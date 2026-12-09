"""Fit and evaluate the original five-fold B gate on three independently trained native views."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, average_precision
from scripts.emotic import d9_cls_anchored_gate_eval as anchor
from scripts.emotic import d9_oof_no_cva_capture as capture
from scripts.emotic import d9_oof_shrink_model as gate
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_linear_capture import source_path
from scripts.emotic.d9_full_train_oof_eight_eval import lane
from scripts.emotic.d9_full_train_oof_fit import STEPS, blank_capture, capture_rows, prepare_for_model
from scripts.emotic.d9_oof_shrink_eval import summarize
from scripts.emotic.d9_pca_width_fit import shared_pca
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_viewclip_swap import paired_donors
from scripts.emotic.evaluate_d9_relation import write_json


TASKS = tuple(range(len(TASK_SIZES)))
LIMITS = np.r_[0, np.cumsum(TASK_SIZES)]
OWN = ('full', 'fixed', 'B', 'B_train_mean')
CVA = Path('../multi-lane-main-d9-oof-shrink-gate/output/d9_oof_shrink/seed1/formal/eight')


def fingerprints(out, paths):
    return {str(p.relative_to(out)): sha256_file(p) for p in paths}


def fit_files(out, task):
    stem = out / 'fit' / f'task{task}'
    return stem.with_suffix('.pt'), stem.with_suffix('.json')


def fit(out, task):
    pt, sidecar = fit_files(out, task)
    manifest = read(out / 'folds.json')
    if (manifest['n_folds'] != 5 or manifest['mode'] != out.name or
            [r['fold'] for r in manifest['folds']] != list(range(5))):
        raise ValueError('Unexpected five-fold TRAIN partition')
    owners = ['deploy', *[f'fold{i}' for i in range(5)]]
    meta = [capture.capture_paths(out, o, 'train', task)[1] for o in owners]
    provenance = dict(task=task, sources=fingerprints(out, [out / 'folds.json', *meta]),
                      mode=out.name, steps=STEPS[out.name], model='B_oof_free',
                      fusion_sha256=sha256_file(Path(__file__)))
    if sidecar.exists():
        info = read(sidecar)
        if info['identity'] != provenance:
            raise ValueError('Existing task fit has different training sources or code')
        require_digest(pt, info['weights_sha256'])
        return
    if (out / 'validation_seal.json').exists():
        raise ValueError('Cannot change a gate after Validation')
    stage, heads = capture.load_capture(out, 'deploy', 'train', task)
    spec = manifest['tasks'][str(task)]
    np.testing.assert_array_equal(stage.image_ids, spec['all_image_ids'])
    np.testing.assert_array_equal(stage.sample_ids, spec['all_score_ids'])
    model = gate.build(*heads, alpha=1.)
    full = model.prepare(stage)
    center, basis, _ = shared_pca(full)
    model.pca_center.copy_(center)
    model.pca_basis.copy_(basis[:, :model.pca_basis.shape[1]])
    oof = blank_capture(full)
    del full
    seen = np.zeros(len(stage.image_ids), dtype=bool)
    for record in manifest['folds']:
        fold = record['fold']
        held = record['task_holdouts'][str(task)]
        part, part_heads = capture.load_capture(out, f'fold{fold}', 'train', task)
        if set(part.image_ids) != set(held['holdout_images']) or set(part.sample_ids) != set(held['holdout_score_ids']):
            raise ValueError(f'Fold {fold} Task {task}: capture differs from the held-out roster')
        master = np.flatnonzero(np.isin(stage.image_ids, part.image_ids))
        own, master_people, part_people = capture_rows(stage, part, master)
        fitted = prepare_for_model(part, model, part_heads)
        if seen[master].any() or not torch.equal(oof.face_fraction[master], fitted.face_fraction[own]):
            raise ValueError('Duplicate TRAIN original or mismatched Face availability')
        seen[master] = True
        oof.image_means[master] = fitted.image_means[own]
        oof.aligned[master_people] = fitted.aligned[part_people]
        oof.reference[master_people] = fitted.reference[part_people]
    if not seen.all():
        raise ValueError('Missing TRAIN originals from the OOF assembly')
    history = gate.train_prepared(oof, model, stage.targets, STEPS[out.name])
    with torch.no_grad():
        _, raw = model.forward_prepared(oof)
        anchor.checked_gates(raw, len(stage.image_ids))
        means = anchor.training_mean_gates(anchor.face_patterns(stage), raw)
    pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = pt.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(model=model.state_dict(), means=means), tmp)
    tmp.replace(pt)
    write_json(sidecar, dict(identity=provenance, weights_sha256=sha256_file(pt), history=history,
                             images=len(stage.image_ids), scored_people=len(stage.sample_ids),
                             roster_people=len(stage.roster_ids), pca='deployment_full_train_32'))
    print(f'Task {task}: B fit on {len(stage.image_ids)} out-of-fold originals', flush=True)


@torch.inference_mode()
def predict(out, task, current, heads, donors):
    pt, meta = fit_files(out, task)
    require_digest(pt, read(meta)['weights_sha256'])
    state = torch.load(pt, weights_only=True, map_location='cpu')
    model = gate.build(*heads, alpha=1.)
    model.load_state_dict(state['model'])
    for saved, deployed in zip((model.head_weights, model.head_biases), heads):
        torch.testing.assert_close(saved, torch.as_tensor(deployed).double(), rtol=0, atol=0)
    model.eval()
    data = model.prepare(current)
    own, raw = model.forward_prepared(data)
    anchor.checked_gates(raw, len(current.image_ids))
    mean, _ = anchor.pooled_train_gates(anchor.face_patterns(current), state['means'])
    fixed_raw = raw.new_tensor([1., 0., 0.]).softmax(0)
    fixed = model._readout(data, fixed_raw.view(1, 3, 1).expand_as(raw))
    torch.testing.assert_close(fixed, data.reference, rtol=0, atol=1e-9)
    return dict(full=current.branch_logits[:, :, 0].numpy(), fixed=fixed.numpy(), B=own.numpy(),
                B_train_mean=model._readout(data, mean).numpy(),
                B_swap=np.stack([model._readout(data, raw[idx]).float().numpy() for idx in donors]))


def official_rows(final, task, split, smoke):
    path = source_path('full') / 'evaluation' / split / f'task{task}.npz'
    src = read(path.with_suffix('.json'))
    if src['protocol']['smoke'] or src['protocol']['split'] != split or src['protocol']['task'] != task:
        raise ValueError('Incorrect official roster')
    require_digest(path, src['scores_sha256'])
    with np.load(path, allow_pickle=False) as archive:
        ids, targets, reliable = (archive[k] for k in ('sample_ids', 'targets', 'reliable'))
    if smoke:
        keep = np.isin(ids, final.sample_ids)
        ids, targets, reliable = ids[keep], targets[keep], reliable[keep]
    if not len(ids):
        raise ValueError(f'Empty official Task {task} score roster')
    index = {v: i for i, v in enumerate(final.sample_ids)}
    rows = np.array([index[v] for v in ids], dtype=np.int64)
    derived = np.flatnonzero(final.targets[:, :LIMITS[task+1]].numpy().any(axis=1))
    np.testing.assert_array_equal(np.sort(rows), derived)
    np.testing.assert_array_equal(final.targets[rows, :LIMITS[task+1]].numpy(), targets)
    np.testing.assert_array_equal(final.reliable[rows].numpy(), reliable)
    image_ids, owners = np.unique(final.image_ids[final.inverse[rows].numpy()], return_inverse=True)
    stage = SimpleNamespace(image_ids=image_ids, targets=torch.from_numpy(targets), inverse=torch.from_numpy(owners),
                            sample_ids=ids, reliable=reliable)
    return rows, stage


def validation_identity(out):
    files = [out / 'folds.json', out / 'val_metrics.json', out / 'val_donors.npz']
    files.extend(capture.capture_paths(out, 'deploy', 'val'))
    for task in TASKS:
        files.extend(fit_files(out, task))
        files.append(out / 'val_predictions' / f'task{task}.npz')
    return dict(mode=out.name, tasks=list(TASKS), files=fingerprints(out, files),
                fusion_sha256=sha256_file(Path(__file__)), capture_sha256=sha256_file(Path(capture.__file__)))


def final_intervals(out, split, stage, predictions):
    comparators = {k: predictions[k] for k in ('B', 'fixed', 'B_train_mean')}
    source = None
    if out.name == 'formal':
        path = CVA / f'{split}_predictions' / 'task7.npz'
        score = read(CVA / f'{split}_metrics.json')['stages'][-1]
        require_digest(path, score['prediction_sha256'])
        with np.load(path, allow_pickle=False) as archive:
            for key, v in [('sample_ids', stage.sample_ids), ('image_ids', stage.image_ids),
                           ('inverse', stage.inverse.numpy()), ('reliable', stage.reliable), ('labels', stage.targets.numpy())]:
                np.testing.assert_array_equal(archive[key], v)
            comparators['CVA_B'] = archive['B']
        source = dict(path=str(path), sha256=score['prediction_sha256'])
    probs = {k: torch.from_numpy(z).float().sigmoid().numpy() for k, z in comparators.items()}
    labels = stage.targets.numpy()
    def map_score(p, y):
        return 100 * float(np.mean([average_precision(scores, target) for scores, target in zip(p.T, y.T)]))
    goals = tuple(k for k in comparators if k != 'B')
    observed = {k: map_score(probs['B'], labels) - map_score(probs[k], labels) for k in goals}
    rng = np.random.default_rng(1)
    repeats = 400 if out.name == 'formal' else 12
    diffs = {k: [] for k in goals}
    n = len(stage.image_ids)
    for _ in range(repeats):
        copies = np.bincount(rng.integers(n, size=n), minlength=n)
        rows = np.repeat(np.arange(len(labels)), copies[stage.inverse.numpy()])
        y = labels[rows]
        b = map_score(probs['B'][rows], y)
        for k in goals:
            diffs[k].append(b - map_score(probs[k][rows], y))
    return dict(seed=1, repeats=repeats, unit='original_image', cva_source=source,
                B_minus={k: dict(delta_mAP=observed[k], percentile95=np.percentile(diffs[k], [2.5, 97.5]).tolist())
                         for k in goals})


@torch.inference_mode()
def evaluate(out, split):
    lock = out / 'validation_seal.json'
    if split == 'test' or lock.exists():
        if read(lock) != validation_identity(out):
            raise ValueError('Sealed Validation sources or gates changed')
        if split == 'val':
            return
    _, final, heads = capture.load_capture(out, 'deploy', split)
    if len(heads) != len(TASKS):
        raise ValueError('Deployment must provide every task head')
    donor_ids, _, movable = paired_donors(final)
    donors = donor_ids[1:]
    save_npz(out / f'{split}_donors.npz', image_ids=final.image_ids, donor_indices=donors,
             counts=final.counts, roster_reliable=final.roster_reliable.numpy())
    lanes = [predict(out, t, lane(final, t), heads[t], donors) for t in TASKS]
    stages = []
    for task in TASKS:
        rows, stage = official_rows(final, task, split, out.name == 'smoke')
        pred = {k: np.concatenate([source[k][..., rows, :] for source in lanes[:task+1]], axis=-1)
                for k in lanes[task]}
        classes = list(CLASS_ORDER[:LIMITS[task+1]])
        metrics, swaps = summarize(stage, pred, classes, slice(int(LIMITS[task]), int(LIMITS[task+1])))
        path = out / f'{split}_predictions' / f'task{task}.npz'
        save_npz(path, image_ids=stage.image_ids, sample_ids=stage.sample_ids, labels=stage.targets.numpy(),
                 reliable=stage.reliable, inverse=stage.inverse.numpy(), **pred)
        stages.append(dict(task=task, people=len(rows), images=len(stage.image_ids), classes=classes,
                           metrics=metrics, swaps=swaps, prediction_sha256=sha256_file(path)))
        print(f"{split} Task {task}: Full {metrics['full']['mAP']:.4f}, fixed {metrics['fixed']['mAP']:.4f}, "
              f"B {metrics['B']['mAP']:.4f}, TRAIN mean {metrics['B_train_mean']['mAP']:.4f}", flush=True)
    aggregate = {k: dict(final_mAP=stages[-1]['metrics'][k]['mAP'],
                         average_mAP=float(np.mean([s['metrics'][k]['mAP'] for s in stages])),
                         final_image_bce=stages[-1]['metrics'][k]['image_bce']) for k in OWN}
    report = dict(mode=out.name, split=split, stages=stages, aggregate=aggregate,
                  final_intervals=final_intervals(out, split, stage, pred), swaps=len(donors), movable_images=int(movable))
    if split == 'test':
        report['validation_seal_sha256'] = sha256_file(lock)
    write_json(out / f'{split}_metrics.json', report)
    if split == 'val':
        write_json(lock, validation_identity(out))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    sub = p.add_subparsers(dest='op', required=True)
    sub.add_parser('fit').add_argument('--task', type=int, choices=TASKS, required=True)
    sub.add_parser('eval').add_argument('--split', choices=('val','test'), required=True)
    args = p.parse_args()
    if args.out.name not in STEPS:
        p.error('--out must identify the smoke or formal run')
    torch.set_num_threads(2 if args.op == 'fit' else 3)
    torch.use_deterministic_algorithms(True)
    if args.op == 'fit':
        fit(args.out, args.task)
    else:
        evaluate(args.out, args.split)
