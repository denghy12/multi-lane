"""One explicit-device, one-fold smoke check. No formal paths or evaluation metrics."""
import fcntl
import json
import math
import os
import subprocess
from types import SimpleNamespace

from scripts.emotic.d9_class_order import ROOT, locked, native_map, relabel
from scripts.emotic.d9_order_worker import install


def check_idle():
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not device.isdecimal() or os.getenv('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        raise ValueError('Select exactly one physical GPU with PCI_BUS_ID')
    prefix = ['nvidia-smi', '-i', device, '--format=csv,noheader,nounits']
    free, util = map(int, subprocess.check_output(
        prefix + ['--query-gpu=memory.free,utilization.gpu'], text=True).strip().split(','))
    running = subprocess.check_output(prefix + ['--query-compute-apps=pid'], text=True).strip()
    if running or free < 20000 or util > 5:
        raise SystemExit('GPU busy, smoke deferred')
    print('Idle device', device, free, 'MiB free', util, '% utilization', flush=True)


def run(root):
    check_idle()
    spec = install('b10c4', 'R1')
    _, formal = locked(spec)
    from scripts.emotic import d9_stack_protocol_train as visual
    from scripts.emotic.d9_full_train_oof_eight_capture import check_frozen_heads, fold_heads
    import torch

    inputs = visual.input_paths()
    source = relabel(visual.build_joint_source(inputs, 'train'), spec)
    assignment = native_map(formal, 'b10c4')
    subset = visual.make_manifest(source, 'b10c4', 'smoke', assignment=assignment)
    subset['class_order'] = spec
    for row in subset['folds']:
        if any(assignment[image] != row['fold'] for image in row['holdout_images']):
            raise ValueError('Smoke changed the original image split')
    visual.write_identity(root / 'folds.json', subset)
    args = SimpleNamespace(protocol='b10c4', mode='smoke', arm='fold0', root=root, workers=0)
    check_idle()
    torch.use_deterministic_algorithms(True)
    visual.train(args, source, inputs)
    arm = root / 'branches/fold0'
    cfg = visual.read(arm / 'config.json')
    last = len(spec['tasks']) - 1
    recovery = visual.training.read_state(arm / 'epoch_recovery/latest.pth', cfg, last)
    model = visual.training.load_evaluation_model(arm, last)
    _, _, optimizer, scheduler = visual.training.optimizer_for_task(model, cfg, last)
    optimizer.load_state_dict(recovery['optimizer'])
    scheduler.load_state_dict(recovery['scheduler'])
    if not optimizer.state or scheduler.last_epoch != 1:
        raise ValueError('Incomplete recovery')
    for view, branch in model.branches.items():
        saved = recovery['branches'][view]
        for key, tensor in saved.items():
            if not torch.equal(branch.state_dict()[key].cpu(), tensor.cpu()):
                raise ValueError(f'{view}/{key} checkpoint differs from recovery state')
    weights, biases = fold_heads(model, [t['slots'] for t in spec['tasks']])
    check_frozen_heads(arm, weights.numpy(), biases.numpy())
    epochs = []
    for t in range(last + 1):
        history = visual.read(arm / 'history' / f'task{t}.json')
        row, = history['epochs']
        if (row['skipped'] or not all(math.isfinite(x) for x in row['mean_batch_losses'].values())
                or row['updates'] != cfg['equal_updates']['tasks'][str(t)]['updates']):
            raise ValueError('Invalid smoke epoch')
        epochs.append(dict(stage=t+1, train=history['coverage']['count'], updates=row['updates'],
                           peak_mib=row['peak_allocated_mib'], retries=row['fp32_retries']))
    report = dict(status='PASS', order='R1', protocol='b10c4', fold=0, seed=1, epochs=epochs,
                  verified=['visual updates', 'frozen classifier rows', 'checkpoint', 'optimizer', 'scheduler'])
    visual.write_identity(root / 'smoke.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    output = ROOT / 'smoke/R1/b10c4'
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'smoke.lock').open('a') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(output)
