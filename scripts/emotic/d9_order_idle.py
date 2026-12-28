"""Continuously observe all eight GPUs. Dispatch the preflighted queue only once."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

LOG = Path('logs/emotic_order/phase2')
ARM = LOG / 'armed.json'
IDLE_SECONDS = 900
MAX_GAP = 4
DEVICES = set(range(8))


def stamp():
    return time.strftime('%Y-%m-%d %H:%M:%S %z')


def write(path, data):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def inspect(gpu, processes):
    rows = {}
    for line in gpu.strip().splitlines():
        i, uuid, mem, util = (v.strip() for v in line.split(','))
        if int(i) in rows or not uuid.startswith('GPU-'):
            raise ValueError('Bad GPU identity')
        rows[int(i)] = (uuid, int(mem), int(util))
    if set(rows) != DEVICES or len({v[0] for v in rows.values()}) != 8:
        raise ValueError('Expected eight distinct GPUs')
    owners = set()
    for line in processes.strip().splitlines():
        uuid, pid = (v.strip() for v in line.split(','))
        if uuid not in {v[0] for v in rows.values()} or not pid.isdecimal():
            raise ValueError('Unknown compute process')
        owners.add(uuid)
    # On this server idle usage is 15-41 MiB with no compute clients.
    busy = [i for i, (uuid, mem, util) in rows.items()
            if uuid in owners or not 0 <= mem < 256 or util != 0]
    return dict(uuids=[rows[i][0] for i in range(8)], busy=sorted(busy),
                used_mib=[rows[i][1] for i in range(8)], util=[rows[i][2] for i in range(8)])


def sample():
    def query(field):
        return subprocess.check_output(['nvidia-smi', '--format=csv,noheader,nounits', field],
                                       text=True, timeout=3, stderr=subprocess.STDOUT)
    try:
        return inspect(query('--query-gpu=index,uuid,memory.used,utilization.gpu'),
                       query('--query-compute-apps=gpu_uuid,pid'))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        return dict(busy=sorted(DEVICES), error=str(exc))


class Window:
    def __init__(self):
        self.start = self.last = self.ids = self.since = None

    def update(self, data, now):
        if (data['busy'] or data.get('uuids') != self.ids or self.last is None
                or now - self.last > MAX_GAP or now < self.last):
            self.start = self.since = None
        if not data['busy'] and self.start is None:
            self.start, self.since = now, stamp()
        self.last, self.ids = now, data.get('uuids')
        return int(now - self.start) if self.start is not None else 0


def wait():
    timer = Window()
    previous = None
    while True:
        before = time.monotonic()
        reading = sample()
        elapsed = timer.update(reading, time.monotonic())
        armed = ARM.is_file()
        state = dict(**reading, observed=stamp(), pid=os.getpid(), idle_since=timer.since,
                     seconds=elapsed, required=IDLE_SECONDS, armed=armed)
        write(LOG / 'idle.json', state)
        event = (armed, reading['busy'], timer.since, elapsed // 30, reading.get('error'))
        if event != previous:
            print(json.dumps(state), flush=True)
            previous = event
        if elapsed >= IDLE_SECONDS and armed:
            ticket = json.loads(ARM.read_text())
            head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
            if ticket['revision'] != head:
                raise RuntimeError('Source revision differs from armed queue')
            # Re-sample after reading the dispatch ticket, even at the exact boundary.
            final = sample()
            if timer.update(final, time.monotonic()) < IDLE_SECONDS:
                continue
            launch = dict(state, revision=head, dispatch=stamp(), final=final)
            write(LOG / 'dispatch.json', launch)
            print('DISPATCH', json.dumps(launch), flush=True)
            return subprocess.call([sys.executable, '-u', '-m', 'scripts.emotic.d9_order_phase2', 'run'])
        time.sleep(max(.05, 1 - (time.monotonic() - before)))


if __name__ == '__main__':
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG / 'observer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(wait())
