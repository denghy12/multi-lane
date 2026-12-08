"""Evaluate a newly trained Full lane with the same signed seed-1 auxiliary logits."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.continual_datasets.continual_datasets import EMOTIC
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, TaskMetrics, build_transforms, compute_metrics, summarize_tasks
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_gate_eight_capture import read_native
from scripts.emotic.d9_cls_linear_capture import source_path
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import stage_loader, write_json
from scripts.emotic.r1_asymmetric_forward import fuse_logits
from scripts.emotic.run_r1_frozen_cross_view import input_paths


def evaluation_identity(root, last_task, smoke):
    files = [root / 'config.json', *(root / 'compact_checkpoints' / f'task{task}.pth'
                                      for task in range(last_task + 1))]
    config = read(files[0])
    if bool(config['smoke']) != smoke:
        raise ValueError(f'{root}: training/evaluation smoke flags differ')
    return dict(files={str(path.relative_to(root)): sha256_file(path) for path in files},
                code_sha256=sha256_file(Path(__file__)), seed=config['seed'], mode=config['mode'],
                smoke=smoke, last_task=last_task, auxiliary_seed=1)


@torch.inference_mode()
def full_scores(model, loader):
    scores, labels, names = [], [], []
    for images, target, ids in loader:
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model.seen_logits(images.cuda(non_blocking=True))
        scores.append(logits.float().cpu())
        labels.append(target)
        names.extend(ids)
    result = torch.cat(scores)
    if not torch.isfinite(result).all():
        raise FloatingPointError('Full produced nonfinite evaluation logits')
    return np.asarray(names), torch.cat(labels), result


def seal_contents(root, identity):
    directory = root / 'evaluation' / 'val'
    files = [directory / 'result.json', *(directory / f'task{task}.npz'
                                          for task in range(identity['last_task'] + 1))]
    return dict(identity=identity, val_files={str(path.relative_to(root)): sha256_file(path) for path in files})


def signed_roster(split, task):
    source = source_path('full')
    path = source / 'evaluation' / split / f'task{task}.npz'
    meta = read(path.with_suffix('.json'))
    sig = meta['scores_sha256']
    protocol = meta['protocol']
    if protocol['task'] != task or protocol['split'] != split or protocol['smoke']:
        raise ValueError(f'Evaluation roster identity differs for {path}')
    require_digest(path, sig)
    with np.load(path, allow_pickle=False) as archive:
        if tuple(archive['task_sizes']) != TASK_SIZES[:task + 1]:
            raise ValueError(f'Unexpected task order for {path}')
        return {key: archive[key] for key in ('sample_ids', 'targets')}, sig


def evaluate(root, split, last_task, smoke, workers, batch_size, full_only=False):
    # Replay the historical CPU sigmoid on contiguous all-person rows with two threads.
    torch.set_num_threads(2)
    from scripts.emotic.d9_balanced_full_train import load_full
    identity = evaluation_identity(root, last_task, smoke)
    identity['batch_size'] = batch_size
    if full_only:
        identity.pop('auxiliary_seed')
        identity['readout'] = 'full_only'
    lock = root / 'validation_seal.json'
    if split == 'test' or lock.is_file():
        if read(lock) != seal_contents(root, identity):
            raise ValueError('The Validation seal differs from the fitted checkpoints or evaluated artifacts')
        if split == 'val':
            return

    _, transform = build_transforms('clip', input_mode='full')
    source = EMOTIC(str(input_paths().data_root.parent), train=False, eval_splits=(split,),
                    input_mode='full', transform=transform)
    directory = root / 'evaluation' / split
    directory.mkdir(parents=True, exist_ok=True)
    stages = []
    for task in range(last_task + 1):
        if full_only:
            native, roster_sha = signed_roster(split, task)
        else:
            native, native_id = read_native(split, task)
        loader = stage_loader(source, task, smoke, batch_size, workers)
        model = load_full(root, task).requires_grad_(False).eval()
        ids, targets, full = full_scores(model, loader)
        del model
        count = len(ids)
        if count != (min(32, len(native['sample_ids'])) if smoke else len(native['sample_ids'])):
            raise ValueError(f'{split} task {task} official evaluation cohort size differs')
        np.testing.assert_array_equal(ids, native['sample_ids'][:count])
        np.testing.assert_array_equal(targets.numpy(), native['targets'][:count])
        if full.shape != targets.shape:
            raise ValueError(f'{split} task {task}: Full logits and labels disagree')
        predictions = {'full': full}
        extra_arrays = {}
        if full_only:
            provenance = dict(roster_sha256=roster_sha)
        else:
            reliable = torch.from_numpy(native['reliable'][:count])
            branches = torch.from_numpy(native['branch_logits'][:count])
            fixed = fuse_logits(full, branches[..., 1], branches[..., 2], reliable)
            reference_full = branches[..., 0]
            reference_fixed = fuse_logits(reference_full, branches[..., 1], branches[..., 2], reliable)
            predictions.update(fixed=fixed, historical_full=reference_full, historical_fixed=reference_fixed)
            extra_arrays = dict(fixed=fixed.numpy(), historical_branch_logits=branches.numpy(), reliable=reliable.numpy())
            provenance = dict(auxiliary_identity=native_id)
        all_people = torch.ones(count, dtype=torch.bool)
        metrics = {key: asdict(compute_metrics(task, logits[all_people].sigmoid(), targets[all_people], .5))
                   for key, logits in predictions.items()}
        if not smoke and not full_only:
            original = read(Path(native_id['source_path']) / 'evaluation' / split / f'task{task}.json')
            for key, source_key in [('historical_full', 'full'), ('historical_fixed', 'fixed')]:
                np.testing.assert_allclose(metrics[key]['mAP'], original['metrics'][source_key]['all']['mAP'],
                                           rtol=0, atol=1e-8)
        file = directory / f'task{task}.npz'
        save_npz(file, sample_ids=ids, targets=targets.numpy(), full=full.numpy(), **extra_arrays)
        stages.append(dict(task=task, metrics=metrics, people=count, classes=list(CLASS_ORDER[:targets.shape[1]]),
                           scores_sha256=sha256_file(file), **provenance))
        line = f"{split} task {task} Full {metrics['full']['mAP']:.4f}"
        if not full_only:
            line += f" fixed {metrics['fixed']['mAP']:.4f}"
        print(line, flush=True)
    for name, digest in identity['files'].items():
        require_digest(root / name, digest)
    summary = {key: summarize_tasks([TaskMetrics(**stage['metrics'][key]) for stage in stages])
               for key in stages[-1]['metrics']}
    write_json(directory / 'result.json', dict(identity=identity, split=split, summary=summary, stages=stages))
    if split == 'val':
        write_json(lock, seal_contents(root, identity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--last-task', type=int, choices=range(len(TASK_SIZES)), default=7)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--full-only', action='store_true', help='Read official IDs and targets, and score Full only')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error('Invalid loader settings')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    evaluate(args.root, args.split, args.last_task, args.smoke, args.workers, args.batch_size, args.full_only)
