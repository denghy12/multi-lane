"""Use idle devices during the final B6-C5 R1 fold. Run from the pinned queue root."""
import argparse
import fcntl
import os
import shutil
import subprocess
import time

if __package__:
    from . import d9_order_parallel as p
else:
    import d9_order_parallel as p


PRIMARY = 'b6c5_R1'
NEXT = ('b6c5_R2', 'b8c6_R1', 'b8c6_R2')


def choose(status, free, clients, owned, pending, shm, idle):
    """Return (group, arm index, physical device). Never share an external client."""
    if (status.get('current') != PRIMARY or status.get('status') != 'RUNNING'
            or not set(NEXT).issubset(status['pending']) or shm < 1536):
        return
    # Keep GPU 0 available for io_test. A fold can release its GPU before its IO
    # worker starts, so check both the training and capture phases.
    reserved = {0} | {item['gpu'] for item in status['active'].values()}
    for i in range(1, 8):
        if i in reserved:
            continue
        ours = owned.get(i, [])
        if ours:
            if not p.can_start(len(ours), free[i], clients[i], shm):
                continue
        elif i not in idle or clients[i] or free[i] < 23900:
            continue
        candidates = [(group, i) for group in NEXT]
        # If three jobs have already left this device and the original card
        # is still occupied, use it for another pending arm. Keep a triplet
        # together on the same device when filling its remaining slots.
        if ours:
            candidates += [(group, ours[0][1]) for group in NEXT]
        elif not any(key in pending for key in candidates):
            candidates += [(group, j) for j in range(8) if j != i and clients[j]
                           and not owned.get(j) and j not in reserved - {0}
                           for group in NEXT]
        for key in candidates:
            if key in pending:
                return (*key, i)


def finished(key):
    group, index = key
    return (p.branch(group, p.ARMS[index]) / 'training_complete.json').exists()


def available(key):
    group, index = key
    arm = p.ARMS[index]
    return not (finished(key) or (p.DEST / group / (arm + '.log')).exists()
                or (p.root(group) / 'validation_seal.json').exists() or p.running(group, arm))


def dispatch(jobs, ids, dry):
    children = {}
    prev = set()
    while True:
        owned = {}
        for key, (proc, log, device) in list(children.items()):
            if proc.poll() is None:
                owned.setdefault(device, []).append(key)
            else:
                log.with_suffix('.log.exit').write_text(str(proc.returncode) + '\n')
                print(p.stamp(), 'EXIT', key, device, proc.returncode, flush=True)
                children.pop(key)
        status = p.read(p.OUT / 'phase2/status.json')
        todo = {(group, i) for group in NEXT for i in range(8) if available((group, i))}
        if not todo or status['current'] != PRIMARY or status['status'] != 'RUNNING':
            if dry or not children:
                return
            time.sleep(15)
            continue
        try:
            os.kill(status['pid'], 0)
            free, clients = p.resources(ids)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
            print(p.stamp(), 'DEFER', exc, flush=True)
            prev.clear()
            if dry:
                raise
            time.sleep(20)
            continue
        idle = {i for i in free if not clients[i] and free[i] >= 23900}
        plan = choose(status, free, clients, owned, todo, shutil.disk_usage('/dev/shm').free / 2**20,
                      idle & prev)
        prev = idle
        if dry:
            print(p.stamp(), 'Pending:', len(todo), 'Idle:', sorted(idle), 'Clients:', clients)
            return
        if plan:
            group, index, device = plan
            key = group, index
            p.identity(group, p.ARMS[index], jobs[group])
            # A new phase or a worker starting during the checks cancels admission.
            latest = p.read(p.OUT / 'phase2/status.json')
            if (latest == status and available(key)
                    and all(p.running(g, p.ARMS[j]) for g, j in owned.get(device, []))):
                try:
                    children[key] = (*p.start(group, index, device), device)
                except FileExistsError:
                    pass
        time.sleep(5 if plan else 12)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('check', 'start'))
    args = cli.parse_args()
    jobs, ids = p.preflight()
    if args.action == 'check':
        dispatch(jobs, ids, True)
    else:
        with (p.DEST / 'backfill.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            print(p.stamp(), 'Ready for', NEXT, flush=True)
            dispatch(jobs, ids, False)
