"""GPU admission for fold training without relying on host/container PID matches."""

import json
from pathlib import Path
import subprocess
import time


JOB_MEMORY_MIB = 7168
DEVICE_HEADROOM_MIB = 1024
WARM_JOB_HEADROOM_MIB = 512


def progress_epoch(path):
    try:
        row = json.loads(Path(path).read_text())
        return int(row.get('task', 0)) * 1000 + int(row['epoch'])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def reservation(job, initial_epoch):
    # Existing recovery progress is not proof that this new process has warmed up.
    warmed = progress_epoch(job['progress']) > initial_epoch
    return WARM_JOB_HEADROOM_MIB if warmed else job['memory_mib']


def can_admit(free_mib, reserved_mib, job):
    return free_mib - reserved_mib >= job['memory_mib'] + DEVICE_HEADROOM_MIB


def train_queue(jobs, logs, root, concurrency=3):
    pending, running, finished, failures = list(jobs), [], [], []
    logs, root = Path(logs), Path(root)
    while pending or running:
        for entry in running[:]:
            job, process, handle, initial_epoch = entry
            code = process.poll()
            if code is None:
                continue
            handle.close()
            running.remove(entry)
            record = dict(name=job['name'], exit_code=code)
            finished.append(record)
            if code:
                failures.append(record)
        if pending and len(running) < concurrency:
            free = int(subprocess.check_output([
                'nvidia-smi', '-i', '0', '--query-gpu=memory.free',
                '--format=csv,noheader,nounits'], text=True).strip())
            reserved = sum(reservation(job, epoch) for job, _, _, epoch in running)
            job = pending[0]
            if can_admit(free, reserved, job):
                initial_epoch = progress_epoch(job['progress'])
                handle = (logs / (job['name'] + '.log')).open('a')
                try:
                    process = subprocess.Popen(job['command'], stdout=handle,
                                               stderr=subprocess.STDOUT)
                except BaseException:
                    handle.close()
                    raise
                pending.pop(0)
                running.append((job, process, handle, initial_epoch))
                print('START train', job['name'], process.pid,
                      dict(free_mib=free, reserved_mib=reserved,
                           job_memory_mib=job['memory_mib'],
                           initial_epoch=initial_epoch), flush=True)
        status = dict(status='running' if pending or running else 'finished',
                      pending=[job['name'] for job in pending],
                      running=[dict(name=job['name'], pid=process.pid,
                                    initial_epoch=epoch,
                                    reserve_mib=reservation(job, epoch))
                               for job, process, _, epoch in running],
                      finished=finished, concurrency=concurrency,
                      device_headroom_mib=DEVICE_HEADROOM_MIB)
        (root / 'queue_train.json').write_text(json.dumps(status, indent=2) + '\n')
        if pending or running:
            time.sleep(5)
    if failures:
        (root / 'failures_train.json').write_text(json.dumps(failures, indent=2) + '\n')
        raise RuntimeError(f'train failed: {failures}')
