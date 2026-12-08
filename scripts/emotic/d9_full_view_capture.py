"""Replay protected Full on official Validation people and six deterministic crops."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from multi_lane.continual_datasets.continual_datasets import EMOTIC
from multi_lane.track_a import d9_validation_perturbations as views
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import model_from_config, read, single_thread_worker
from multi_lane.track_a.runner import TASK_SIZES, compute_metrics, dataset_view, seen_indices, set_seed, task_indices, validate_classes
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import read_state
from scripts.emotic.run_r1_frozen_cross_view import input_paths

SOURCE = Path('../multi-lane-main-d9-protected-fixed-20261117/output/d9_protected_fixed/seed1_20261117/fixed')
BATCH = 64


def verified_reference(task):
    stem = SOURCE / 'evaluation' / 'val' / f'task{task}'
    score_file = stem.with_suffix('.npz')
    metadata = read(stem.with_suffix('.json'))
    config_file = SOURCE / 'config.json'
    checkpoint = SOURCE / 'compact_checkpoints' / f'task{task}.pth'
    identity = dict(split='val', task=task, smoke=False, batch_size=BATCH,
                    config_sha256=sha256_file(config_file), checkpoint_sha256=sha256_file(checkpoint))
    if any(metadata['protocol'].get(k) != v for k, v in identity.items()):
        raise ValueError('Full score protocol/checkpoint does not match')
    if sha256_file(score_file) != metadata['scores_sha256']:
        raise ValueError('Historical Validation scores do not match their recorded digest')
    config = read(config_file)
    if config['seed'] != 1 or config['mode'] != 'fixed' or not config['protect_branches']:
        raise ValueError('Expected protected fixed seed 1')
    with np.load(score_file, allow_pickle=False) as data:
        if list(data['view_order']) != list(VIEWS) or tuple(data['task_sizes']) != tuple(TASK_SIZES[:task + 1]):
            raise ValueError('Invalid historical view or class order')
        targets = data['targets']
        ids = data['sample_ids']
        full = data['branch_logits'][:, :, list(VIEWS).index('full')]
    if (len(set(ids.tolist())) != len(ids) or full.shape != (len(ids), len(seen_indices(task)))
            or targets.shape != full.shape or not np.isfinite(full).all() or not np.isin(targets, (0, 1)).all()):
        raise ValueError('Invalid historical Full logits, targets or person indices')
    official = metadata['metrics']['full']['all']
    return checkpoint, config, ids, targets, full, official, dict(**identity, scores_sha256=metadata['scores_sha256'])


def load_native(config, checkpoint, task):
    state = read_state(checkpoint, config, task)
    branch = config['branches']['full']
    if branch['r1_kind'] != 'native':
        raise ValueError('Expected native Full without cross-view inputs')
    model = model_from_config(branch, Path(config['clip_checkpoint']))
    weights = state['branches']['full']
    mismatch = model.load_state_dict(weights, strict=False)
    if mismatch.unexpected_keys or any(not k.startswith('visual_encoder.') for k in mismatch.missing_keys):
        raise ValueError('Unexpected Full checkpoint keys')
    model.restore_task(task)
    return model.eval()


@torch.inference_mode()
def collect(model, loader, task):
    names, targets, eligible = [], [], []
    chunks = [[] for _ in views.VIEW_NAMES]
    for batch in loader:
        # Keep each historical person batch intact; forward each crop separately.
        for v, outputs in enumerate(chunks):
            pixels = views.normalize_views(batch['views'][:, v].contiguous()).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                lanes = model.lane_logits(pixels, all_seen_lanes=True)
            scores = [lanes[:, i, list(task_indices(i))] for i in range(task + 1)]
            outputs.append(torch.cat(scores, dim=1).float().cpu())
        names.extend(batch['sample_id'])
        targets.append(batch['target'][:, list(seen_indices(task))])
        eligible.append(batch['eligible'].bool())
    return (np.asarray(names), torch.cat(targets).numpy(), torch.cat(eligible).numpy(),
            torch.stack([torch.cat(parts) for parts in chunks]).numpy())


def run(root, task, smoke, workers):
    checkpoint, config, ids, labels, full, official, identity = verified_reference(task)
    source = EMOTIC(str(input_paths().data_root.parent), train=False, eval_splits=('val',), input_mode='full')
    validate_classes(source)
    rows = dataset_view(source, seen_indices(task)).indices
    roster = np.asarray([source.sample_ids[i] for i in rows])
    np.testing.assert_array_equal(roster, ids)
    if smoke:
        rows = rows[:BATCH]
    data = views.ValidationPerturbations(source, indices=rows, uint8=True)
    loader = DataLoader(data, batch_size=BATCH, shuffle=False, num_workers=workers,
                        worker_init_fn=single_thread_worker, generator=torch.Generator().manual_seed(77191 + task),
                        **({'prefetch_factor': 1} if workers else {}))
    names, targets, eligible, logits = collect(load_native(config, checkpoint, task), loader, task)
    n = len(rows)
    np.testing.assert_array_equal(names, ids[:n])
    np.testing.assert_array_equal(targets, labels[:n])
    if logits.shape != (len(views.VIEW_NAMES), n, len(seen_indices(task))) or not np.isfinite(logits).all():
        raise ValueError('Nonfinite or misshapen view predictions')
    center = logits[views.VIEW_NAMES.index('center')]
    max_diff = float(np.abs(center - full[:n]).max())
    if max_diff != 0.:
        raise RuntimeError(f'Task {task} original Full center logits differ from archive: max abs {max_diff:g}')
    center_metrics = compute_metrics(task, torch.from_numpy(center).sigmoid(), torch.from_numpy(targets), .5)
    if not smoke:
        np.testing.assert_allclose(center_metrics.mAP, official['mAP'], rtol=0, atol=1e-8)
        np.testing.assert_allclose(center_metrics.per_class_ap, official['per_class_ap'], rtol=0, atol=1e-8)
    root.mkdir(parents=True, exist_ok=True)
    out = root / f'task{task}.npz'
    save_npz(out, sample_ids=names, targets=targets, view_names=np.asarray(views.VIEW_NAMES),
             logits=logits, eligible=eligible)
    write_json(out.with_suffix('.json'), dict(
        task=task, split='val', smoke=smoke, people=n, classes=logits.shape[2], eligible_people=int(eligible.sum()),
        source=str(SOURCE), source_identity=identity, center_max_abs_logit_error=max_diff,
        center_mAP=center_metrics.mAP, scores_sha256=sha256_file(out),
        transform_sha256=sha256_file(Path(views.__file__)), capture_sha256=sha256_file(Path(__file__))))
    print(f'Task {task}: {n} people, {eligible.sum()} eligible, Full center {center_metrics.mAP:.4f}, '
          f'max abs error {max_diff:g}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--task', type=int, choices=range(len(TASK_SIZES)), required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error('workers must be nonnegative')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    set_seed(1, True)
    run(args.root, args.task, args.smoke, args.workers)
