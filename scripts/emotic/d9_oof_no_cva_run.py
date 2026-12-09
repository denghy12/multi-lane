"""GPU-0-only, memory-aware six-member no-CVA ablation coordinator."""

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def free_memory():
    result = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=memory.free',
                             '--format=csv,noheader,nounits'], check=True,
                            text=True, capture_output=True)
    return int(result.stdout.strip())


def env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1',
                MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONUNBUFFERED='1')


def command(module, *args):
    return [sys.executable, '-u', '-m', 'scripts.emotic.' + module, *map(str, args)]


def child(cmd):
    print(json.dumps(dict(event='command', time=stamp(), cmd=cmd)), flush=True)
    subprocess.run(cmd, env=env(), check=True)


def member(args):
    """One sequential training trajectory followed by its original-level CLS."""
    child(command('d9_oof_no_cva_train', '--out', args.out, '--reference', args.reference,
                  '--fold', args.owner.removeprefix('fold'), '--mode', args.mode,
                  '--workers', args.workers))
    for task in range(8):
        child(command('d9_oof_no_cva_capture', '--out', args.out, '--owner', args.owner,
                      '--split', 'train', '--task', task, '--mode', args.mode))


def phase(args, mode):
    out = args.output / mode
    logs = args.logs / mode
    logs.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'launcher.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    reference = args.reference / mode
    manifest = reference / 'folds.json'
    target = out / 'folds.json'
    if target.exists() and target.read_bytes() != manifest.read_bytes():
        raise ValueError('Existing five-fold partition differs from the locked CVA reference')
    if not target.exists():
        temporary = target.with_suffix('.tmp')
        temporary.write_bytes(manifest.read_bytes())
        temporary.replace(target)
    state = dict(mode=mode, started=stamp(), pid=os.getpid(), gpu=0,
                 concurrency=args.concurrency, min_free_mib=args.min_free_mib,
                 status='running', stage='stage_one_and_train_cls', completed=[], active={})
    active = {}
    pending = ['deploy'] + [f'fold{i}' for i in range(5)]
    next_launch = 0.
    last_wait = 0.
    try:
        while pending or active:
            for owner, (proc, handle) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                handle.close()
                del active[owner]
                detail = state['active'].pop(owner)
                detail.update(finished=stamp(), returncode=code)
                state['completed'].append(detail)
                print(json.dumps(dict(event='member_finished', **detail)), flush=True)
                if code:
                    raise RuntimeError(f'{owner} failed with {code}; see {logs / (owner + ".log")}')
            if pending and len(active) < args.concurrency and time.monotonic() >= next_launch:
                available = free_memory()
                if available >= args.min_free_mib:
                    owner = pending.pop(0)
                    log = logs / f'{owner}.log'
                    handle = log.open('a')
                    cmd = command('d9_oof_no_cva_run', 'member', '--mode', mode,
                                  '--out', out, '--reference', reference, '--owner', owner,
                                  '--workers', args.workers)
                    proc = subprocess.Popen(cmd, env=env(), stdout=handle,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                    active[owner] = (proc, handle)
                    detail = dict(owner=owner, pid=proc.pid, started=stamp(), log=str(log),
                                  free_mib_at_launch=available)
                    state['active'][owner] = detail
                    print(json.dumps(dict(event='member_started', **detail)), flush=True)
                    next_launch = time.monotonic() + args.launch_gap
                elif time.monotonic() - last_wait > 60:
                    print(json.dumps(dict(event='waiting_for_gpu0_memory', free_mib=available,
                                          required_mib=args.min_free_mib, time=stamp())), flush=True)
                    last_wait = time.monotonic()
            state.update(pending=pending, updated=stamp())
            write(out / 'run_state.json', state)
            if pending or active:
                time.sleep(2)
        state['stage'] = 'fit_eight_fusion_heads'
        write(out / 'run_state.json', state)
        for task in range(8):
            with (logs / f'fit_task{task}.log').open('a') as handle:
                subprocess.run(command('d9_oof_no_cva_fusion', '--out', out, 'fit', '--task', task),
                               env=env(), check=True, stdout=handle, stderr=subprocess.STDOUT)
        for split in ('val', 'test'):
            state.update(stage=f'capture_and_evaluate_{split}', updated=stamp())
            write(out / 'run_state.json', state)
            # All members have finished; never contend with our own training here.
            while free_memory() < args.min_free_mib:
                time.sleep(10)
            with (logs / f'{split}.log').open('a') as handle:
                for cmd in (command('d9_oof_no_cva_capture', '--out', out, '--owner', 'deploy',
                                    '--split', split, '--mode', mode),
                            command('d9_oof_no_cva_fusion', '--out', out, 'eval', '--split', split)):
                    subprocess.run(cmd, env=env(), check=True, stdout=handle, stderr=subprocess.STDOUT)
        state.update(status='complete', stage='complete', finished=stamp())
    except BaseException as exc:
        state.update(status='failed', error=repr(exc), finished=stamp())
        for proc, handle in active.values():
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            handle.close()
        raise
    finally:
        write(out / 'run_state.json', state)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    run = sub.add_parser('run')
    run.add_argument('--phase', choices=['smoke', 'formal', 'all'], default='all')
    run.add_argument('--output', type=Path, default=Path('output/d9_oof_no_cva/seed1'))
    run.add_argument('--logs', type=Path, default=Path('logs/d9_oof_no_cva/seed1'))
    run.add_argument('--reference', type=Path, default=Path(
        '../multi-lane-main-d9-full-train-oof-eight/output/d9_full_train_oof_eight/seed1'))
    run.add_argument('--concurrency', type=int, default=3)
    run.add_argument('--min-free-mib', type=int, default=6500)
    run.add_argument('--launch-gap', type=float, default=45.)
    run.add_argument('--workers', type=int, default=2)
    worker = sub.add_parser('member')
    worker.add_argument('--mode', choices=['smoke', 'formal'], required=True)
    worker.add_argument('--out', type=Path, required=True)
    worker.add_argument('--reference', type=Path, required=True)
    worker.add_argument('--owner', choices=['deploy'] + [f'fold{i}' for i in range(5)], required=True)
    worker.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.action == 'member':
        member(args)
    else:
        if not 1 <= args.concurrency <= 3 or args.min_free_mib < 5000:
            parser.error('Use at most three jobs on GPU 0 and retain an admission memory margin.')
        for mode in (['smoke', 'formal'] if args.phase == 'all' else [args.phase]):
            phase(args, mode)


if __name__ == '__main__':
    main()
