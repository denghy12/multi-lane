"""Finish the existing K3/K7 run: remaining training on GPU1, ready captures on GPU0."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('output/d9_fold_count_eight/seed1')
LOGS = Path('logs/d9_fold_count_eight/seed1')
TRAIN_GPU = int(os.environ.get('D9_TRAIN_GPU', '1'))
assert TRAIN_GPU in (0, 1)
PAIRS = [(k, f) for k in (3, 7) for f in range(k)]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def branch(k, f):
    return ROOT / f'k{k}/formal/branches/fold{f}'


def complete(k, f):
    p = branch(k, f) / 'training_complete.json'
    try:
        return json.loads(p.read_text())['tasks'] == list(range(8))
    except (OSError, ValueError, KeyError):
        return False


def markers(k, f):
    return [ROOT / f'k{k}/formal/capture/fold{f}/train/task{t}.json' for t in range(1, 8)]


def signature(k, f):
    return tuple(p.stat().st_mtime_ns if p.exists() else None for p in markers(k, f))


def command(action, k, **kwargs):
    cmd = [sys.executable, '-u', '-m', 'scripts.emotic.d9_fold_count_eight', action,
           '--mode', 'formal', '--k', str(k)]
    for key, value in kwargs.items():
        cmd += ['--' + key, str(value)]
    return cmd



def free_memory(gpu):
    try:
        return int(subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                   '--format=csv,noheader,nounits'], text=True).strip())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print('GPU query deferred', gpu, str(error), flush=True)
        return 0


def start(action, k, f, gpu):
    name = f'formal_{action}_k{k}_fold{f}_gpu{gpu}'
    handle = (LOGS / (name + '.log')).open('a')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    initial = signature(k, f)
    process = subprocess.Popen(command(action, k, fold=f), env=env,
                               stdout=handle, stderr=subprocess.STDOUT)
    print('START', name, process.pid, flush=True)
    return dict(action=action, k=k, fold=f, gpu=gpu, process=process,
                handle=handle, initial=initial, name=name)


def reserve(entry):
    return 512 if signature(entry['k'], entry['fold']) != entry['initial'] else 6144


def run():
    LOGS.mkdir(parents=True, exist_ok=True)
    status_path = ROOT / 'queue/formal/run_status.json'
    running, done, failures = [], set(), []
    initial_remaining = [(k, f) for k, f in PAIRS if not complete(k, f)]
    write(ROOT/'dual_gpu_plan.json', dict(time=time.time(),remaining_training=initial_remaining,
          train_gpu=TRAIN_GPU,capture_gpu=0,capture_limit=4,job_memory_mib=6144,headroom_mib=1024))
    while len(done) < len(PAIRS) or running:
        for e in running[:]:
            code = e['process'].poll()
            if code is None:
                continue
            e['handle'].close()
            running.remove(e)
            if code:
                failures.append(dict(name=e['name'], exit_code=code))
            elif e['action'] == 'capture':
                assert all(p.exists() for p in markers(e['k'], e['fold']))
                done.add((e['k'], e['fold']))
        if failures:
            # Let active jobs finish before returning a failure; never orphan them.
            if running:
                time.sleep(5)
                continue
            raise RuntimeError(f'GPU jobs failed: {failures}')
        if not any(e['action'] == 'train' for e in running):
            pending = [(k, f) for k, f in PAIRS if not complete(k, f)]
            if pending:
                free = free_memory(TRAIN_GPU)
                if free >= 8192:
                    running.append(start('train', *pending[0], TRAIN_GPU))
        captures = [e for e in running if e['action'] == 'capture']
        active = {(e['k'], e['fold']) for e in running}
        candidates = [(k, f) for k, f in PAIRS if complete(k, f) and (k, f) not in active | done]
        if candidates and len(captures) < 4:
            free = free_memory(0)
            if free - sum(reserve(e) for e in captures) >= 7168:
                running.append(start('capture', *candidates[0], 0))
        state = dict(status='running', time=time.time(), train_gpu=TRAIN_GPU,capture_gpu=0,
                     running=[dict(name=e['name'],pid=e['process'].pid,gpu=e['gpu']) for e in running],
                     captured=sorted(done), remaining_training=[p for p in PAIRS if not complete(*p)])
        write(ROOT/'queue/formal/queue_dual_gpu.json', state)
        write(status_path, dict(state, phase='train_and_capture'))
        if len(done) < len(PAIRS) or running:
            time.sleep(5)
    write(status_path, dict(status='running',phase='fusion_and_evaluation',time=time.time()))
    for k in (3,7):
        for task in range(8):
            subprocess.run(command('fit',k,task=task),check=True)
    for split in ('val','test'):
        for k in (3,7):
            subprocess.run(command('eval',k,split=split),check=True)
    write(status_path,dict(status='complete',finished_at=time.time(),folds=[3,7],gpus=[0,1]))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan-only',action='store_true');args=p.parse_args()
    if args.plan_only:
        print(json.dumps(dict(remaining_training=[p for p in PAIRS if not complete(*p)],
              ready_captures=[p for p in PAIRS if complete(*p)])))
    else:
        try:
            run()
        except Exception as error:
            write(ROOT/'queue/formal/run_status.json',dict(status='failed',error=repr(error),time=time.time()))
            raise
