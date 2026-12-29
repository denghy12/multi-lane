"""Work ahead on existing phase-2 TRAIN arms. Run from the original experiment root.

The original dispatcher owns every capture, seal, gate and evaluation. This process
never edits its queue, never changes a running job, and only starts native workers.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SOURCE = 'cfa45674af8b982040f0da099d4bbbd5ba6b6f6f'
OUT = Path('output/emotic_order')
LOG = Path('logs/emotic_order')
DEST = LOG / 'parallel'
SCHEDULE = {
    'b5c3_R1': ('b5c3_R2', 'b6c5_R1'),
    'b6c5_R2': ('b8c6_R1', 'b8c6_R2'),
}
ARMS = ['full'] + [f'fold{n}' for n in range(7)]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return time.strftime('%Y-%m-%d %H:%M:%S %z')


def root(group):
    protocol, order = group.split('_')
    return OUT / order / protocol / 'formal'


def branch(group, arm):
    return root(group) / 'branches' / arm


def identity(group, arm, job):
    path = root(group)
    if (sha(path / 'audit.json') != job['audit_sha256'] or
            sha(path / 'folds.json') != job['folds_sha256'] or
            group != job['protocol'] + '_' + job['order'] or job['train_seed'] != 1):
        raise ValueError('Changed plan for ' + group)
    cfg = branch(group, arm) / 'config.json'
    if cfg.exists():
        c = read(cfg)
        if (c['arm'] != arm or c['folds_sha256'] != job['folds_sha256'] or
                c['epochs'] != 30 or c['seed'] != 1 or c['workers'] != 2 or
                c['batch_size'] != 64 or c['smoke'] or c['precision'] != 'bf16'):
            raise ValueError('Incompatible worker ' + str(cfg))


def preflight():
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    ticket = read(LOG / 'phase2/armed.json')
    if (head != SOURCE or head != ticket['revision'] or
            sha(OUT / 'pending.json') != ticket['pending_sha256']):
        raise ValueError('Run from the pinned original phase-2 directory')
    if subprocess.check_output(['git', '--no-optional-locks', 'status', '--porcelain', '--', 'multi_lane', 'scripts']):
        raise ValueError('Unexpected changes to native training code')
    jobs = {j['protocol'] + '_' + j['order']: j for j in ticket['jobs']}
    for anchor, ahead in SCHEDULE.items():
        for group in (anchor, *ahead):
            for arm in ARMS:
                identity(group, arm, jobs[group])
    ids = read(LOG / 'phase2/dispatch.json')['uuids']
    if len(set(ids)) != 8:
        raise ValueError('Wrong number of devices')
    return jobs, ids


def running(group, arm):
    path = branch(group, arm) / 'stage1.lock'
    if not path.exists():
        return False
    with path.open('r') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def resources(ids):
    def query(option):
        return subprocess.check_output(['nvidia-smi', option, '--format=csv,noheader,nounits'],
                                       timeout=10, text=True).splitlines()
    free, count = {}, {k: 0 for k in range(8)}
    for line in query('--query-gpu=index,uuid,memory.free'):
        index, uid, amount = map(str.strip, line.split(','))
        if ids[int(index)] != uid:
            raise ValueError('Changed GPU ordering')
        free[int(index)] = int(amount)
    for line in query('--query-compute-apps=gpu_uuid,pid'):
        uid, pid = map(str.strip, line.split(','))
        if not pid.isdigit():
            raise ValueError('Unknown GPU process')
        count[ids.index(uid)] += 1
    return free, count


def can_start(slot, free, clients, shm_free):
    # A worker typically uses 6.7 GiB. Leave room for transient allocations
    # and do not add a client while an earlier worker is still initializing.
    return (1 <= slot <= 2 and clients == slot and free >= 9600 and
            free <= 24564 - 5500 * slot and shm_free >= 1536)


def start(group, index, device=None):
    if device is None:
        device = index
    arm = ARMS[index]
    protocol, tag = group.split('_')
    directory = DEST / group
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / (arm + '.log')
    cpus = '0-35,72-107' if device < 4 else '36-71,108-143'
    cmd = ['taskset', '-c', cpus, sys.executable, '-u', '-m', 'scripts.emotic.d9_order_worker',
           protocol, tag, 'train', '--arm', arm, '--workers', '2', '--prefetch', '3']
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(device),
               CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    # Exclusive create also recognizes the initial manually staged pilot workers.
    with log.open('x') as stream:
        print(stamp(), cmd, file=stream, flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    print(stamp(), 'START', group, arm, device, proc.pid, flush=True)
    return proc, log


def service(jobs, ids):
    children = {}
    last = None
    while True:
        for key, (proc, log) in list(children.items()):
            if proc.poll() is not None:
                log.with_suffix('.log.exit').write_text(str(proc.returncode) + '\n')
                print(stamp(), 'EXIT', key, proc.returncode, flush=True)
                # Incomplete branches are retried by the native queue under its lock.
                children.pop(key)
        status = read(OUT / 'phase2/status.json')
        group = status.get('current')
        if (status['status'], group) != last:
            last = (status['status'], group)
            print(stamp(), 'PRIMARY', last, flush=True)
        if status['status'] in ('FAILED', 'COMPLETE'):
            if not children:
                return
        elif group in SCHEDULE:
            todo = []
            for slot, future in enumerate(SCHEDULE[group], 1):
                if future not in status['pending']:
                    continue
                for i, arm in enumerate(ARMS):
                    marker = DEST / future / (arm + '.log')
                    if marker.exists() or (branch(future, arm) / 'training_complete.json').exists():
                        continue
                    primary = status['active'].get(arm, {})
                    if primary.get('gpu') != i or primary.get('phase') != 'running':
                        continue
                    if not running(group, arm) or running(future, arm):
                        continue
                    if slot == 2 and not running(SCHEDULE[group][0], arm):
                        continue
                    todo.append((slot, i, arm, future))
            if todo:
                try:
                    free, clients = resources(ids)
                except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
                    print(stamp(), 'DEFER', exc, flush=True)
                    time.sleep(30)
                    continue
                for slot, i, arm, future in todo:
                    shm_free = shutil.disk_usage('/dev/shm').free / 2**20
                    if not can_start(slot, free.get(i, 0), clients[i], shm_free):
                        continue
                    if (root(future) / 'validation_seal.json').exists():
                        continue
                    identity(future, arm, jobs[future])
                    children[future, arm] = start(future, i)
                    time.sleep(4)
                    break
                else:
                    time.sleep(8)
                continue
        time.sleep(25)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'start'])
    args = parser.parse_args()
    jobs, ids = preflight()
    print(stamp(), 'Admission check', resources(ids), flush=True)
    if args.mode == 'start':
        DEST.mkdir(parents=True, exist_ok=True)
        with (DEST / 'parallel.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            service(jobs, ids)
