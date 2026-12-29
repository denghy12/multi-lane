"""Resume the audited queue on a pool of 4090s. Run from the original queue root."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

if __package__:
    from . import d9_order_parallel as p
else:
    import d9_order_parallel as p
    sys.path.insert(0, str(Path.cwd()))
from scripts.emotic import d9_order_phase2 as q

ORDER = (4, 5, 6, 7, 0, 1, 2, 3)
CPU = threading.Semaphore(8)


def choose(free, clients, owned, reserved, shm, exclusive=False):
    if shm < 1536:
        return None
    # Prefer a free device. Break ties in favor of the second bank.
    for slot in range(1 if exclusive else 3):
        for device in ORDER:
            if device in reserved or clients[device] != slot or owned.get(device, 0) != slot:
                continue
            if (slot == 0 and free[device] >= 23900) or p.can_start(
                    slot, free[device], clients[device], shm):
                return device


def owners(groups):
    """Count workers by branch-lock inode and visibility, not host-namespace GPU PIDs."""
    inodes = set()
    for g in groups:
        for arm in p.ARMS:
            path = p.branch(g, arm) / 'stage1.lock'
            if path.exists():
                st = path.stat()
                inodes.add((os.major(st.st_dev), os.minor(st.st_dev), st.st_ino))
    count = Counter()
    for line in Path('/proc/locks').read_text().splitlines():
        fields = line.split()
        if fields[1:4] != ['FLOCK', 'ADVISORY', 'WRITE']:
            continue
        major, minor, inode = fields[5].split(':')
        if (int(major, 16), int(minor, 16), int(inode)) not in inodes:
            continue
        proc = Path('/proc') / fields[4]
        try:
            if (proc / 'cwd').resolve() != Path.cwd():
                continue
            args = (proc / 'cmdline').read_bytes().split(b'\0')
            if b'scripts.emotic.d9_order_worker' not in args or b'train' not in args:
                continue
            for item in (proc / 'environ').read_bytes().split(b'\0'):
                if item.startswith(b'CUDA_VISIBLE_DEVICES=') and item.split(b'=')[1].isdigit():
                    count[int(item.split(b'=')[1])] += 1
        except OSError:
            continue
    return count


class Pool:
    def __init__(self, ticket, ids, done):
        self.ticket, self.ids, self.done = ticket, ids, done
        self.jobs = {j['protocol']+'_'+j['order']: j for j in ticket['jobs']}
        self.groups = [g for g in self.jobs if g not in done]
        self.guard = threading.RLock()
        self.in_use, self.active, self.errors = set(), {}, {}
        self.poll_at = 0

    def publish(self):
        with self.guard:
            remaining = [g for g in self.groups if g not in self.done]
            status = 'FAILED' if self.errors else 'RUNNING' if remaining else 'COMPLETE'
            q.write(q.STATUS, dict(status=status, updated=q.stamp(), pid=os.getpid(),
                    revision=self.ticket['revision'], current=','.join(remaining) or None,
                    completed=[self.done[k] for k in self.jobs if k in self.done],
                    active=self.active, pending=[], errors=self.errors, flexible=True))

    def save(self):
        with self.guard:
            tmp = q.OUT / 'metrics.csv.tmp'
            with tmp.open('w', newline='') as fp:
                writer = csv.DictWriter(fp, fieldnames=list(next(iter(self.done.values()))))
                writer.writeheader()
                writer.writerows(self.done[k] for k in self.jobs if k in self.done)
            tmp.replace(q.OUT / 'metrics.csv')
            self.publish()

    def reserve(self, exclusive, training):
        while True:
            with self.guard:
                waiting = any(k.split('/')[-1] in p.ARMS and v['phase'] == 'waiting_for_any_gpu'
                              for k,v in self.active.items())
                if (training or not waiting) and time.monotonic() >= self.poll_at:
                    self.poll_at = time.monotonic() + 3
                    try:
                        free, clients = p.resources(self.ids)
                        device = choose(free, clients, owners(self.groups), self.in_use,
                                        shutil.disk_usage('/dev/shm').free / 2**20, exclusive)
                    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as exc:
                        print(q.stamp(), 'DEFER', exc, flush=True)
                    else:
                        if device is not None:
                            self.in_use.add(device)
                            return device
            time.sleep(2)


class Flexible(q.Queue):
    """Keep Queue.one's budget, seal, validation and test checks unchanged."""
    def __init__(self, pool):
        super().__init__(pool.ticket, dict(uuids=pool.ids))
        self.pool = pool
        self.guard = pool.guard

    def publish(self):
        with self.guard:
            prefix = self.group + '/'
            self.pool.active = {k:v for k,v in self.pool.active.items() if not k.startswith(prefix)}
            self.pool.active.update({prefix+k:dict(v) for k,v in self.active.items()})
            self.pool.publish()

    def state(self, label, **details):
        with self.guard:
            if details:
                self.active[label] = details
            else:
                self.active.pop(label, None)
            self.publish()

    def worker(self, label, cmd, gpu=None, retry_oom=False):
        if gpu is None:
            with CPU:
                return super().worker(label, cmd)
        training = label in p.ARMS
        if training:
            path = p.branch(self.group, label) / 'training_complete.json'
            self.state(label, phase='existing_or_pending')
            while p.running(self.group, label):
                time.sleep(6)
            if path.exists():
                self.state(label)
                return
        log = q.LOG / self.group / (label + '.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            self.state(label, phase='waiting_for_any_gpu', log=str(log))
            device = self.pool.reserve(exclusive=attempt > 0, training=training)
            reserved = True
            try:
                if training:
                    if path.exists():
                        return
                    p.identity(self.group, label, self.pool.jobs[self.group])
                args = cmd + (['--prefetch', '0' if attempt else '3'] if training else [])
                with log.open('a') as stream:
                    print(q.stamp(), 'GPU', device, args, file=stream, flush=True)
                    child = subprocess.Popen(args, env=q.env(device), stdout=stream,
                                             stderr=subprocess.STDOUT)
                    print(q.stamp(), 'START', self.group, label, device, child.pid, flush=True)
                    self.state(label, gpu=device, phase='running', pid=child.pid, log=str(log))
                    # Once the training lock identifies this worker, the normal
                    # memory and client checks can admit co-resident work.
                    if training and not attempt:
                        for _ in range(60):
                            if child.poll() is not None:
                                break
                            if p.running(self.group, label):
                                with self.guard:
                                    self.pool.in_use.remove(device)
                                    reserved = False
                                break
                            time.sleep(1)
                    code = child.wait()
                if not code:
                    return
                if code != 75 or attempt == 2:
                    raise RuntimeError(f'{label} exited {code}. See {log}')
            finally:
                with self.guard:
                    if reserved:
                        self.pool.in_use.remove(device)
                    self.state(label)


def prepare():
    jobs, ids = p.preflight()
    ticket = q.read(q.ARM)
    q.check(ticket['revision'] == p.SOURCE, 'Unexpected revision')
    dispatch = q.read(q.LOG / 'dispatch.json')
    q.check(dispatch['seconds'] >= q.IDLE_SECONDS and not dispatch['busy'] and
            dispatch['revision'] == ticket['revision'], 'Missing original launch')
    done = {}
    for group, job in jobs.items():
        if (q.BASE/job['order']/'reference'/job['protocol']/'test_metrics.json').exists():
            done[group] = q.summarize(job)
    q.check(len(done) >= 5 and 'b6c5_R1' in done, 'Finish GPU 7 test before takeover')
    return Pool(ticket, ids, done)


def execute(pool):
    pool.save()
    with ThreadPoolExecutor(3) as executor:
        tasks = {executor.submit(Flexible(pool).one, pool.jobs[g]):g for g in pool.groups}
        for task in as_completed(tasks):
            g = tasks[task]
            with pool.guard:
                try:
                    pool.done[g] = task.result()
                    print(q.stamp(), 'COMPLETE', g, pool.done[g], flush=True)
                except Exception as exc:
                    pool.errors[g] = repr(exc)
                    print(q.stamp(), 'ERROR', g, repr(exc), flush=True)
                pool.save()
    if pool.errors:
        raise RuntimeError(pool.errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'resume'])
    args = parser.parse_args()
    if args.action == 'check':
        pool = prepare()
        print('Verified', list(pool.done), 'remaining', pool.groups, 'clients', p.resources(pool.ids),
              'owned', owners(pool.groups))
    else:
        with (q.LOG / 'queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            execute(prepare())
