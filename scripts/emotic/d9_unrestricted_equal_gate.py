"""Train one unrestricted gate per EMOTIC task and evaluate all seen classes."""
import argparse
from pathlib import Path

import torch

from scripts.emotic import d9_cls_anchored_gate_eval as first
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_unrestricted_gate_model as model
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json

CACHE = Path('../multi-lane-main-d9-cls-gate-eight') / eight.capture.OUT
OUT = Path('output/d9_unrestricted_equal_gate/seed1')
OUTPUTS = {'equal': OUT, 'full_one': Path('output/d9_full_one_gate/seed1')}


def train(out, phase, task, variant='equal'):
    if (out / 'validation_seal.json').exists():
        raise ValueError('Training has already been sealed')
    smoke = phase == 'smoke'
    if task == 0:
        stage = first.read_stage(eight.PREVIOUS_OUT / phase, 'train', smoke)
        identity = stage.identity
    else:
        block, stage = eight.read_capture(CACHE / phase, 'train', task, smoke)
        identity = block.identity
    original = read(CACHE / phase / 'fit' / f'task{task}.json')['train_identity']
    for key in ('checkpoint_sha256', 'config_sha256', 'native_sha256', 'roles_sha256'):
        if identity[key] != original[key]:
            raise ValueError(f'Task {task} source differs from the archived full-TRAIN run: {key}')
    heads = eight.head_rows(eight.checkpoint_state(identity), task)
    if stage.targets.shape[1] != eight.TASK_SIZES[task]:
        raise ValueError(f'Unexpected supervision width at task {task}')
    gate, history = model.fit(stage, *heads, smoke=smoke, variant=variant)
    with torch.no_grad():
        prepared = gate.prepare(stage)
        weights, _ = gate._gate(gate._input(prepared), len(stage.image_ids))
        mean = weights.mean(dim=0)
        torch.testing.assert_close(mean.sum(0), torch.ones_like(mean[0]))
    for key, ref in zip(('head_weights', 'head_biases'), heads):
        if not torch.equal(gate.state_dict()[key], ref.double()):
            raise ValueError('Frozen readout changed')
    dest = out / f'task{task}.pt'
    temp = dest.with_suffix('.pt.tmp')
    torch.save(dict(state=gate.state_dict(), mean_gate=mean), temp)
    temp.replace(dest)
    write_json(out / f'task{task}.json', dict(task=task, phase=phase, variant=variant, train_identity=identity,
               images=len(stage.image_ids), people=len(stage.targets), history=history,
               model_sha256=eight.sha256_file(dest)))
    print(f'Task {task}: fitted on {len(stage.image_ids)} TRAIN images', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke','formal'))
    parser.add_argument('action', choices=('fit','val','test'))
    parser.add_argument('--task', type=int, choices=eight.TASKS)
    parser.add_argument('--variant', choices=model.VARIANTS, default='equal')
    args = parser.parse_args()
    out = OUTPUTS[args.variant] / args.phase
    out.mkdir(parents=True, exist_ok=True)
    if args.action == 'fit':
        if args.task is None:
            parser.error('fit requires --task')
        train(out, args.phase, args.task, variant=args.variant)
    else:
        from scripts.emotic.d9_unrestricted_gate_eval import evaluate
        evaluate(out, args.phase, args.action, variant=args.variant)
