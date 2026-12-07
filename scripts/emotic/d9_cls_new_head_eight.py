"""Fit a fresh three-projector MLP readout per task and score accumulated classes."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_cls_anchored_gate_eval as first
from scripts.emotic import d9_cls_channel_model as fusion
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json

CACHE = Path('../multi-lane-main-d9-cls-gate-eight') / eight.capture.OUT
OUT = Path('output/d9_cls_new_head_eight/seed1')
ARMS = ('feature_fixed', 'image_channel')
TASKS = range(len(TASK_SIZES))


def train_task(out, phase, task):
    smoke = phase == 'smoke'
    if (out / 'validation_seal.json').exists():
        raise ValueError('Training is already sealed')
    if task == 0:
        stage = first.read_stage(eight.PREVIOUS_OUT / phase, 'train', smoke)
        identity = stage.identity
    else:
        block, stage = eight.read_capture(CACHE / phase, 'train', task, smoke)
        identity = block.identity
    if stage.targets.shape[1] != TASK_SIZES[task]:
        raise ValueError(f'Task {task} supervision width differs from its new label count')
    histories, weights = {}, {}
    for arm in ARMS:
        model, histories[arm] = fusion.fit(arm, stage, smoke=smoke)
        weights[arm] = model.state_dict()
    path = out / f'task{task}.pt'
    temp = path.with_suffix('.pt.tmp')
    torch.save(weights, temp)
    temp.replace(path)
    write_json(out / f'task{task}.json', dict(task=task, phase=phase, train_identity=identity,
               model_sha256=sha256_file(path), images=len(stage.image_ids), people=len(stage.targets),
               histories=histories))
    print(f'Task {task}: both fits complete on {len(stage.image_ids)} images', flush=True)


def fitted_models(out, phase):
    fitted = []
    for task in TASKS:
        path = out / f'task{task}.pt'
        meta = read(out / f'task{task}.json')
        if meta['phase'] != phase or meta['task'] != task:
            raise ValueError('Fit identity mismatch')
        require_digest(path, meta['model_sha256'])
        state = torch.load(path, map_location='cpu', weights_only=True)
        models = {}
        for arm in ARMS:
            model = fusion.Fusion(arm, TASK_SIZES[task])
            model.load_state_dict(state[arm])
            models[arm] = model.eval()
        fitted.append(models)
    return fitted


def validation_artifacts(out):
    paths = [out / 'val_metrics.json', Path(__file__), Path(fusion.__file__)]
    for task in TASKS:
        paths.extend((out / f'task{task}.pt', out / f'task{task}.json',
                      out / 'val_predictions' / f'task{task}.npz'))
    return {str(path.resolve().relative_to(Path.cwd())): sha256_file(path) for path in paths}


@torch.inference_mode()
def evaluate(out, phase, split):
    smoke = phase == 'smoke'
    lock = out / 'validation_seal.json'
    if split == 'test' and read(lock) != validation_artifacts(out):
        raise ValueError('Validation or fitted weights have changed')
    cache = CACHE / phase
    prior_seal = sha256_file(cache / 'validation_seal.json') if split == 'test' else None
    fitted = fitted_models(out, phase)
    block, _ = eight.read_capture(cache, split, TASKS[-1], smoke, prior_seal)
    stages = []
    for task in TASKS:
        native, identity = eight.capture.read_native(split, task)
        train_id = read(out / f'task{task}.json')['train_identity']
        for key in ('source', 'source_path', 'config_sha256', 'checkpoint_sha256'):
            if train_id[key] != identity[key]:
                raise ValueError(f'Task {task}: {key} mismatch between TRAIN and evaluation')
        _, stage = eight.select_stage(block, native, split, smoke)
        predictions = {arm: [] for arm in ARMS}
        for lane in range(task + 1):
            inputs = replace(stage, cls=stage.cls[:, lane])
            for arm in ARMS:
                logits, _ = fitted[lane][arm](inputs)
                predictions[arm].append(logits[stage.score_rows])
        metrics, arrays = {}, {}
        for arm in ARMS:
            scores = torch.cat(predictions[arm], dim=1)
            if scores.shape != stage.targets.shape or not scores.isfinite().all():
                raise ValueError(f'Task {task}: invalid cumulative predictions')
            metrics[arm] = eight.prefix_metrics(stage, scores)
            arrays[arm] = scores.numpy()
        save_npz(out / f'{split}_predictions' / f'task{task}.npz', sample_ids=stage.sample_ids,
                 image_ids=stage.image_ids, inverse=stage.inverse.numpy(), labels=stage.targets.numpy(), **arrays)
        stages.append(dict(task=task, images=len(stage.image_ids), people=len(stage.sample_ids),
                           classes=stage.targets.shape[1], metrics=metrics))
    aggregate = {arm: dict(final_mAP=stages[-1]['metrics'][arm]['mAP'],
                           average_mAP=float(np.mean([row['metrics'][arm]['mAP'] for row in stages])),
                           final_image_bce=stages[-1]['metrics'][arm]['image_bce']) for arm in ARMS}
    write_json(out / f'{split}_metrics.json', dict(phase=phase, split=split, stages=stages, aggregate=aggregate))
    if split == 'val':
        write_json(lock, validation_artifacts(out))
    print(split, aggregate, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('formal', 'smoke'))
    parser.add_argument('action', choices=('fit', 'val', 'test'))
    parser.add_argument('--task', type=int, choices=TASKS)
    args = parser.parse_args()
    out = OUT / args.phase
    out.mkdir(exist_ok=True, parents=True)
    if args.action == 'fit':
        if args.task is None:
            parser.error('fit requires --task')
        train_task(out, args.phase, args.task)
    else:
        evaluate(out, args.phase, args.action)
