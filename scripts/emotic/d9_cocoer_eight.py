"""Eight frozen EMOTIC heads with a fixed, per-person CocoER feature update."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight_capture import capture_stage
from scripts.emotic.d9_cocoer_eight_fit import as_stage, policy_block, train_task
from scripts.emotic.d9_cocoer_eight_metrics import summarize
from scripts.emotic.d9_cocoer_eight_update import affine_logits, shuffled_teacher_indices
from scripts.emotic.d9_cocoer_targets import _cosines, _features
from scripts.emotic.d9_pca_width_fit import WidthGate
from scripts.emotic.d9_prob_channel_policy import _label_logits, apply_policy
from scripts.emotic.d9_residual_fit import prepare_features
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


ROOT = Path('output/d9_cocoer_eight/seed1')
BRANCHES = Path('../multi-lane-main-d9-holdout-equal-updates/output/d9_equal_updates/seed1_20261119/formal')
CLIP = Path('../multi-lane-main-d9-viewclip-eight/output/d9_viewclip_eight/seed1/formal')
TASK0 = Path('../multi-lane-main-d9-cocoer-workspace/output/d9_cocoer_workspace/seed1/formal')
TASKS = range(len(TASK_SIZES))


def fit(args):
    root, task = args.out, args.task
    lock = root/'fit'/f'task{task}.json'
    weights = lock.with_suffix('.pt')
    if lock.exists():
        require_digest(weights, read(lock)['weights_sha256'])
        return
    if (root/'validation_seal.json').exists():
        raise ValueError('Refusing to refit a sealed evaluation')
    arrays, identity = capture_stage(args.branches, task, 'train', smoke=args.smoke)
    model, report = train_task(task, arrays, identity, args.clip, args.smoke)
    lock.parent.mkdir(parents=True, exist_ok=True)
    temporary = weights.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(model.state_dict(), temporary)
    temporary.replace(weights)
    report.update(weights_sha256=sha256_file(weights),
                  train_clip_sha256=read(args.clip/'train_clip.json')['sha256'])
    write_json(lock, report)
    print('fit', task, report['support_images'], report['selector_images'], flush=True)


def sealed_files(root):
    names = ([f'fit/task{t}.{ext}' for t in TASKS for ext in ('json','pt')]
             + [f'val/task{t}.{ext}' for t in TASKS for ext in ('npz','json')] + ['val_summary.json'])
    return {n: sha256_file(root/n) for n in names}


def evaluate_head(args):
    root, task, split = args.out, args.task, args.phase
    lock = root/'fit'/f'task{task}.json'
    report = read(lock)
    weights = lock.with_suffix('.pt')
    require_digest(weights, report['weights_sha256'])
    seal_sha = None
    if split == 'test':
        seal = root/'validation_seal.json'
        for name, digest in read(seal).items():
            require_digest(root/name, digest)
        seal_sha = sha256_file(seal)
    result = root/split/f'task{task}.npz'
    sidecar = result.with_suffix('.json')
    if sidecar.exists():
        old = read(sidecar)
        if old['fit_sha256'] != sha256_file(lock) or old['seal_sha256'] != seal_sha:
            raise ValueError('Different fit or validation seal for existing predictions')
        require_digest(result, old['sha256'])
        return
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model = WidthGate(128, state['head_weights'], state['head_biases'])
    model.load_state_dict(state)
    model.requires_grad_(False).eval()
    arrays, identity = capture_stage(args.branches, task, split, smoke=args.smoke)
    stage, heads = as_stage(arrays, identity)
    for w, fit_w in zip(heads, (model.head_weights, model.head_biases)):
        torch.testing.assert_close(w.double(), fit_w, atol=0, rtol=0)
    with torch.no_grad():
        data = policy_block(model, stage, supervised=False)
        selection = apply_policy(report['policy'], data)
        features = prepare_features(model, data, selection['switched'])
    face = stage.roster_reliable.numpy()
    cos, _ = _cosines(args.clip, split, stage.roster_ids, face, task)
    teacher = report['teacher']
    features_text = _features(cos, face, np.asarray(teacher['face_fill']))
    q = expit(_label_logits(teacher['models'], features_text))
    donors = shuffled_teacher_indices(arrays['image_ids'], face, seed=1)
    update = (features.aligned, features.weights, model.head_weights[0], model.head_biases[0])
    off, own = affine_logits(*update, q, face)
    _, shuffled = affine_logits(*update, q[donors], face)
    _, weighted = affine_logits(*update, q, face, class_gain=np.asarray(teacher['class_gain']))
    np.testing.assert_allclose(off, features.baseline.numpy(), atol=1e-9, rtol=0)
    parity = None
    if task == 0 and not args.smoke:
        prior = TASK0/f'{split}_predictions.npz'
        require_digest(prior, read(TASK0/f'{split}_summary.json')['prediction_sha256'])
        lookup = {s: i for i, s in enumerate(stage.roster_ids)}
        with np.load(prior, allow_pickle=False) as archived:
            rows = [lookup[s] for s in archived['sample_ids']]
            old = archived['affine_off_logits']
            small = old + .001 * (archived['affine_on_logits'] - old)
            parity = dict(off=float(np.abs(off[rows] - old).max()), own=float(np.abs(own[rows] - small).max()),
                          teacher=float(np.abs(q[rows]-archived['teacher_prob']).max()))
            # Independent batches can change mixed-precision CLS at pixel forward.
            # Report numerical drift and require the Task 0 mAP control to replay.
            from scripts.emotic.d9_direction_permutation import batch_map
            historical = batch_map(np.stack((old, small)), archived['labels'])
            current = batch_map(np.stack((off[rows], own[rows])), archived['labels'])
            parity['mAP_drift'] = (current-historical).tolist()
            if np.max(np.abs(current-historical)) > .10 or parity['teacher'] > 1e-10:
                raise ValueError(f'Task 0 feature update does not replay: {parity}')
    result.parent.mkdir(parents=True, exist_ok=True)
    save_npz(result, roster_ids=stage.roster_ids, image_ids=arrays['image_ids'], row_ids=arrays['row_ids'],
             targets26=arrays['targets26'], teacher_prob=q, off=off, own=own, shuffled=shuffled,
             weighted=weighted, donor=donors, original_actions=selection['switched'])
    write_json(sidecar, dict(task=task, split=split, fit_sha256=sha256_file(lock), seal_sha256=seal_sha,
                              identity=identity, sha256=sha256_file(result), task0_replay=parity))
    print(split, task, len(off), 'visible people; Task 0 replay', parity, flush=True)


def summarize_split(args):
    root, split = args.out, args.phase.split('_')[1]
    heads = []
    for task in TASKS:
        path = root/split/f'task{task}.npz'
        require_digest(path, read(path.with_suffix('.json'))['sha256'])
        with np.load(path, allow_pickle=False) as a:
            heads.append({name: a[name] for name in a.files})
    report = summarize(heads, draws=10 if args.smoke else 400)
    write_json(root/f'{split}_summary.json', report)
    if split == 'val':
        write_json(root/'validation_seal.json', sealed_files(root))
    print(split, 'summary complete', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=('fit','val','test','summary_val','summary_test'))
    p.add_argument('--task', type=int, choices=TASKS)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--branches', type=Path, default=BRANCHES)
    p.add_argument('--clip', type=Path, default=CLIP)
    p.add_argument('--out', type=Path, default=ROOT)
    args = p.parse_args()
    args.out = args.out / ('smoke' if args.smoke else 'formal')
    if args.task is None and not args.phase.startswith('summary'):
        p.error('--task is required for an individual head')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    if args.phase.startswith('summary'):
        summarize_split(args)
    elif args.phase == 'fit':
        fit(args)
    else:
        evaluate_head(args)


if __name__ == '__main__':
    main()
