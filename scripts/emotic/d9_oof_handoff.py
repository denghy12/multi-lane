"""Resume the two official trailing OOF workers on a parity-verified loader (Linux)."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import tempfile
import time

LAUNCHER = 'scripts/emotic/run_d9_oof_cocoer_protocol.sh'
ARMS = ('fold3', 'fold4')
DDP = '/opt/conda/envs/ddp/bin/python'


def args_for(pid):
    return Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').decode().split('\0')


def verify_supervisor(args):
    pid = args.supervisor
    if (Path(f'/proc/{pid}/cwd').resolve() != args.old
            or args_for(pid)[1:] != [LAUNCHER, args.protocol]):
        raise RuntimeError('Original supervisor identity changed')


def worker(args, arm, branch):
    lock = (branch/'stage1.lock').stat()
    for line in Path('/proc/locks').read_text().splitlines():
        fields = line.split()
        if fields[1:4] != ['FLOCK', 'ADVISORY', 'WRITE']:
            continue
        major, minor, inode = fields[5].split(':')
        if (int(major, 16), int(minor, 16), int(inode)) != (os.major(lock.st_dev), os.minor(lock.st_dev), lock.st_ino):
            continue
        pid = int(fields[4])
        proc = Path(f'/proc/{pid}')
        command = args_for(pid)
        expected = ['-u', '-m', 'scripts.emotic.d9_stack_protocol', args.protocol, 'train', 'train',
                    '--root', f'output/d9_oof_cocoer_protocols/{args.protocol}/seed1/formal',
                    '--mode', 'formal', '--arm', arm, '--workers', '1']
        if proc.joinpath('cwd').resolve() != args.old or command[1:] != expected:
            raise ValueError(f'Unexpected lock holder for {arm}: {pid}')
        ancestor = pid
        while ancestor != args.supervisor:
            if ancestor <= 1:
                raise ValueError(f'{arm} is outside the official process tree')
            ancestor = int(Path(f'/proc/{ancestor}/stat').read_text().rsplit(')', 1)[1].split()[1])
        return pid
    raise RuntimeError(f'No active original lock for {arm}')


def snapshot(recovery, dest, config):
    os.link(recovery, dest)  # Trainer writes via a new inode and atomic rename each epoch.
    check = """import json, sys, torch
state = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
cfg = json.load(open(sys.argv[2]))
if state['config'] != cfg or not all(k in state for k in ('branches','rng','optimizer','scheduler','coverage')):
    raise ValueError('Incomplete or incompatible recovery')
t, hist = state['task'], state['history']
if not hist or not 0 <= t < cfg['tasks'] or [r['epoch'] for r in hist] != list(range(1,len(hist)+1)):
    raise ValueError('Invalid recovery epoch sequence')
if any(r['task'] != t or r['skipped'] for r in hist):
    raise ValueError('Recovery contains an invalid task or skipped update')
print(t,len(hist),flush=True)
"""
    info = subprocess.check_output([DDP, '-c', check, str(dest), str(config)], text=True).strip()
    print(dest.name, 'verified task/epoch:', info, flush=True)
    return dest.stat().st_ino


def next_boundary(args, arm, branch, audit, first):
    recovery = branch/'epoch_recovery/latest.pth'
    deadline = time.monotonic() + args.boundary_timeout
    while time.monotonic() < deadline:
        if (branch/'training_complete.json').is_file():
            return None
        if recovery.stat().st_ino != first:
            return snapshot(recovery, audit/f'{arm}-boundary.pth', branch/'config.json')
        time.sleep(.5)
    raise TimeoutError(f'No new {arm} epoch recovery within timeout')


def wait_for_exit(fd):
    event = select.poll()
    event.register(fd, select.POLLIN)
    while not event.poll(1000):
        pass


def run_launcher(root, args, audit, fast):
    env = dict(os.environ)
    if fast:
        env.update(D9_RESUME_FORMAL_TAIL='1', D9_TRANSFORM_THREADS='8')
    else:
        env.pop('D9_RESUME_FORMAL_TAIL', None)
        env.pop('D9_TRANSFORM_THREADS', None)
        # Legacy fall-back redirects some completed preflight logs with >.
        shutil.copytree(args.old/args.rellog, audit/'logs-before-original-restart')
    name = 'fast' if fast else 'original-fallback'
    with (audit/f'{name}.log').open('x') as log:
        p = subprocess.Popen(['bash', LAUNCHER, args.protocol], cwd=root, env=env, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(name, 'supervisor pid', p.pid, flush=True)
    return p.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old', required=True, type=Path)
    parser.add_argument('--fast', required=True, type=Path)
    parser.add_argument('--protocol', choices=['b10c4','b4c2'], required=True)
    parser.add_argument('--supervisor', required=True, type=int)
    parser.add_argument('--pilot-report', required=True, type=Path)
    parser.add_argument('--boundary-timeout', default=900, type=int)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    args.old, args.fast = args.old.resolve(), args.fast.resolve()
    args.relout = Path('output/d9_oof_cocoer_protocols')/args.protocol/'seed1'
    args.rellog = Path('logs/d9_oof_cocoer_protocols')/args.protocol/'seed1'
    root = args.old/args.relout
    if args.fast == args.old or any(not (args.fast/p).samefile(args.old/p) for p in (args.relout,args.rellog)):
        raise ValueError('The two independent worktrees must share the official output and log directories')
    if 'D9_RESUME_FORMAL_TAIL' not in (args.fast/LAUNCHER).read_text():
        raise ValueError('Fast launcher does not support formal tail resumption')
    if not (root/'pipeline.status').read_text().strip().endswith(' formal stage1'):
        raise ValueError('The official pipeline is not in formal stage1')
    pilot = json.loads(args.pilot_report.read_text())
    checks = ('sequence_equal', 'loss_equal', 'model_equal', 'optimizer_equal', 'rng_equal',
              'scheduler_equal', 'coverage_equal')
    epochs = pilot['epochs']
    if (not pilot['all_equal'] or len(epochs) < 2
            or any(not all(r[k] is True for k in checks) or not r['model_tensors']
                   or not r['optimizer_tensors'] for r in epochs)
            or sum(r['fast_seconds'] for r in epochs) >= sum(r['original_seconds'] for r in epochs)):
        raise ValueError('Pilot did not demonstrate full parity and improved elapsed time')
    verify_supervisor(args)
    supervisor_fd = os.pidfd_open(args.supervisor)
    verify_supervisor(args)
    branches = root/'formal/branches'
    for arm in ('full','fold0','fold1','fold2'):
        if json.loads((branches/arm/'training_complete.json').read_text())['status'] != 'complete':
            raise ValueError(f'Expected completed {arm}')
    handles = {}
    for arm in ARMS:
        pid = worker(args, arm, branches/arm)
        fd = os.pidfd_open(pid)
        if worker(args, arm, branches/arm) != pid:
            raise RuntimeError('Pid identity changed during inspection')
        handles[arm] = (pid,fd)
    print('Original supervisor and verified workers', args.supervisor,
          {a:p for a,(p,fd) in handles.items()}, flush=True)
    if not args.apply:
        return

    audit_parent = root/'speed-handoff'
    audit_parent.mkdir(exist_ok=True)
    lockfile = (audit_parent/'handoff.lock').open('a')
    fcntl.flock(lockfile.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit = Path(tempfile.mkdtemp(prefix='handoff-', dir=audit_parent))
    print('Handoff audit:', audit, flush=True)
    shutil.copyfile(args.pilot_report, audit/'pilot-report')
    shutil.copyfile(root/'pipeline.status', audit/'original-status')
    shutil.copyfile(args.old/args.rellog/'pipeline.log', audit/'original-pipeline.log')
    first = {}
    for arm in ARMS:
        branch = branches/arm
        first[arm] = snapshot(branch/'epoch_recovery/latest.pth', audit/f'{arm}-before.pth', branch/'config.json')
    sent = False
    fallback = False
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(next_boundary, args, a, branches/a, audit, first[a]): a for a in ARMS}
            for f in concurrent.futures.as_completed(futures):
                arm = futures[f]
                if f.result() is None or (branches/arm/'training_complete.json').is_file():
                    continue
                pid,fd = handles[arm]
                verify_supervisor(args)
                if worker(args, arm, branches/arm) != pid:
                    raise RuntimeError('Worker changed before handoff')
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                sent = True
                print('Stopped verified original worker at checkpoint', arm, pid, flush=True)
    except Exception:
        if not sent:
            raise
        import traceback
        traceback.print_exc()
        fallback = True
    if not sent:
        print('Both tails completed naturally; existing pipeline retained', flush=True)
        return
    wait_for_exit(supervisor_fd)
    # Shell exits after workers; DataLoader children may release inherited fds shortly afterwards.
    # If another pipeline already claimed the lock, do not interrupt it.
    with (root/'.pipeline.lock').open('r') as p:
        for _ in range(60):
            try:
                fcntl.flock(p.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not (root/'pipeline.status').read_text().strip().endswith('formal stage1'):
                    if 'failed: formal stage1' not in (root/'pipeline.status').read_text():
                        raise RuntimeError('Another pipeline already owns the protocol')
                time.sleep(1)
        else:
            raise TimeoutError('Original pipeline lock did not release')
    if not fallback:
        rc = run_launcher(args.fast, args, audit, True)
        if rc == 0:
            return
        if 'failed: formal stage1' not in (root/'pipeline.status').read_text():
            raise RuntimeError(f'Fast launcher exited outside stage1 (exit {rc}); inspect original logs')
    rc = run_launcher(args.old, args, audit, False)
    if rc:
        raise RuntimeError(f'Original fallback exited with {rc}')


if __name__ == '__main__':
    main()
