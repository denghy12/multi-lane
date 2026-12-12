"""Bounded, resumable GPU 0-3 and 6-7 queue for three native EMOTIC schedules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from scripts.emotic.d9_stack_protocol import SCHEDULES

ROOT = Path('output/d9_seven_benchmark/seed1')
LOG = Path('logs/d9_seven_benchmark/seed1')
GPU = (7, 0, 1, 2, 3, 6)
active = dict.fromkeys(GPU, 0)
last = dict.fromkeys(GPU, 0.)
mutex = threading.Lock()


@contextmanager
def slot(mode):
    while True:
        with mutex:
            free = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free',
                                            '--format=csv,noheader,nounits'], text=True).splitlines()
            eligible = [g for g in GPU if active[g] < 3 and int(free[g]) >= (8550 if mode == 'formal' else 6000)
                        and time.monotonic() - last[g] > (24 if mode == 'formal' else 2)]
            if eligible:
                g = min(eligible, key=lambda j: (active[j], last[j]))
                last[g] = time.monotonic()
                active[g] += 1
                break
        time.sleep(3)
    try:
        yield g
    finally:
        with mutex:
            active[g] -= 1


def run(protocol, mode, label, gpu, *args):
    log = LOG/mode/f'{protocol}_{label}.log'
    cmd = [sys.executable, '-u', '-m', 'scripts.emotic.d9_stack_protocol', protocol, *map(str, args)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', PYTHONHASHSEED='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    print(time.strftime('%F %T'), mode, protocol, label, gpu, args[:2], flush=True)
    with log.open('a') as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)


def branch(protocol, mode, arm, train_only=False):
    out = ROOT/protocol/mode
    name = 'full' if arm is None else f'fold{arm}'
    with slot(mode) as gpu:
        if not (out/'branches'/name/'training_complete.json').exists():
            for attempt, depth in enumerate((3, 0, 0, 0) if mode == 'formal' else (0,)):
                try:
                    run(protocol, mode, name, gpu, 'train', 'train', '--arm', name, '--mode', mode,
                        '--root', out, '--prefetch', depth)
                    break
                except subprocess.CalledProcessError as exc:
                    if mode != 'formal' or exc.returncode != 75 or attempt == 3:
                        raise
                    print('GPU memory retry from epoch checkpoint', protocol, name, gpu, flush=True)
                    time.sleep(20 + 30 * attempt)
        if train_only:
            return
        extra = [] if arm is None else ['--fold', arm]
        run(protocol, mode, name, gpu, 'io', '--out', out, '--phase', 'train', *extra)


def finish(protocol, mode):
    out = ROOT/protocol/mode
    run(protocol, mode, 'gate', '', 'fusion', '--out', out, '--phase', 'fit')
    for phase in ('val', 'test'):
        with slot(mode) as gpu:
            run(protocol, mode, phase, gpu, 'io', '--out', out, '--phase', phase)
        run(protocol, mode, phase, '', 'fusion', '--out', out, '--phase', phase)
    print(time.strftime('%F %T'), mode, protocol, 'complete', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke','formal'))
    helper = parser.add_mutually_exclusive_group()
    for gpu in (4, 5):
        helper.add_argument(f'--assist-gpu{gpu}', dest='helper', action='store_const', const=gpu,
                            help=f'Train fold{gpu+1} only. The main queue owns capture, fitting and evaluation.')
    args = parser.parse_args()
    mode = args.mode
    if args.helper is not None:
        global GPU
        if mode != 'formal' or not all((ROOT/p/mode/'folds.json').is_file() and
                                       (ROOT/p/'smoke/test_metrics.json').is_file() for p in SCHEDULES):
            parser.error('Requires the running formal experiment and completed smoke checks')
        gpu = args.helper
        GPU = (gpu,)
        active[gpu] = last[gpu] = 0
        with (LOG/f'assist{gpu}.lock').open('a') as lock, ThreadPoolExecutor(max_workers=3) as pool:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            jobs = [pool.submit(branch, p, mode, gpu + 1, train_only=True) for p in SCHEDULES]
            for job in jobs:
                job.result()
        print(f'GPU {gpu} training complete', flush=True)
        return
    (LOG/mode).mkdir(parents=True, exist_ok=True)
    with (LOG/'queue.lock').open('a') as lock, ThreadPoolExecutor(max_workers=3*len(GPU)) as pool:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'formal' and not all((ROOT/p/'smoke/test_metrics.json').exists() for p in SCHEDULES):
            raise ValueError('Complete smoke checks before formal training')
        starts = [pool.submit(run, p, mode, 'partition', '', 'train', 'partition',
                              '--mode', mode, '--root', ROOT/p/mode) for p in SCHEDULES]
        for job in starts:
            job.result()
        tasks = [(p, pool.submit(branch, p, mode, arm)) for arm in (None, *range(7)) for p in SCHEDULES]
        remaining = dict.fromkeys(SCHEDULES, 8)
        ends = []
        while tasks:
            for p, job in list(tasks):
                if job.done():
                    job.result()
                    tasks.remove((p, job))
                    remaining[p] -= 1
                    if not remaining[p]:
                        ends.append(pool.submit(finish, p, mode))
            time.sleep(2)
        for job in ends:
            job.result()
    print(time.strftime('%F %T'), mode, 'all complete', flush=True)


if __name__ == '__main__':
    main()
