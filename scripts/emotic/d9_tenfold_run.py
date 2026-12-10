"""Parallel ten-fold eight-task run; independent folds never share model parameters."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('output/d9_tenfold_eight/seed1')
LOGS = Path('logs/d9_tenfold_eight/seed1')


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def command(action, mode, **kw):
    cmd = [sys.executable, '-u', '-m', 'scripts.emotic.d9_tenfold_eight', action, '--mode', mode]
    for key, value in kw.items():
        cmd += ['--' + key, str(value)]
    return cmd


def gpu_rows():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.total,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('gpu', 'total_mib', 'used_mib', 'utilization'), map(int, row.split(','))))
            for row in text.strip().splitlines()]


def parallel(action, mode, gpus, cpu=False):
    jobs = list(range(8 if cpu else 10))
    active, finished = [], []
    status = ROOT / 'queue' / mode
    try:
        while jobs or active:
            for entry in active[:]:
                code = entry['proc'].poll()
                if code is None:
                    continue
                entry['log'].close()
                active.remove(entry)
                if code:
                    raise RuntimeError(f"{entry['name']} failed with exit code {code}")
                finished.append(entry['job'])
            slots = 4 if cpu else len(gpus) * 2
            for job in jobs[:]:
                if len(active) >= slots:
                    break
                gpu = None if cpu else gpus[job % len(gpus)]
                assigned = sum(f % len(gpus) == job % len(gpus) for f in range(10)) if not cpu else 0
                if not cpu and sum(e['gpu'] == gpu for e in active) >= 2:
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if cpu else str(gpu),
                           CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED='1',
                           OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
                # Keep the original loader for maximum recipe parity and avoid
                # long initial lookahead; satisfy memory requests transparently
                # through reusable allocator reservation after each warm epoch.
                depth = 0
                env['D9_GPU_PREFETCH_BATCHES'] = str(depth)
                env['D9_ALLOCATOR_RESERVE_MIB'] = str(0 if mode=='smoke' else (10600 if assigned>1 else 21900))
                name = f'{mode}_{action}_{job}_gpu{gpu}'
                handle = (LOGS / (name + '.log')).open('a')
                args = {'task' if cpu else 'fold': job}
                proc = subprocess.Popen(command(action, mode, **args), env=env,
                                        stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                active.append(dict(job=job, gpu=gpu, name=name, proc=proc, log=handle, depth=depth))
                jobs.remove(job)
                print('START', name, proc.pid, 'prefetch', depth, flush=True)
            write(status / f'{action}.json', dict(time=time.time(), action=action, pending=jobs,
                  running=[dict(job=e['job'],gpu=e['gpu'],pid=e['proc'].pid,depth=e['depth']) for e in active],
                  finished=finished))
            with (status / 'gpu_usage.jsonl').open('a') as handle:
                handle.write(json.dumps(dict(time=time.time(),phase=action,devices=gpu_rows()))+'\n')
            if jobs or active:
                time.sleep(10)
    finally:
        for e in active:
            if e['proc'].poll() is None:
                os.killpg(e['proc'].pid, signal.SIGINT)
        for e in active:
            e['proc'].wait()
            e['log'].close()


def run(mode, gpus):
    LOGS.mkdir(parents=True, exist_ok=True)
    status = ROOT / 'queue' / mode
    status.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with (status / 'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(status/'run_status.json',dict(status='running',started_at=started,gpus=gpus,folds=10))
        try:
            subprocess.run(command('partition0',mode),check=True)
            parallel('train0',mode,gpus)
            parallel('capture0',mode,gpus)
            subprocess.run(command('prepare',mode),check=True)
            parallel('train',mode,gpus)
            parallel('capture',mode,gpus)
            parallel('fit',mode,gpus,cpu=True)
            for split in ('val','test'):
                subprocess.run(command('eval',mode,split=split),check=True)
        except BaseException as error:
            write(status/'run_status.json',dict(status='failed',started_at=started,stopped_at=time.time(),error=repr(error)))
            raise
        write(status/'run_status.json',dict(status='complete',started_at=started,finished_at=time.time(),gpus=gpus,folds=10))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['smoke','formal'])
    p.add_argument('--gpus',default='0,1,2,3,4,5,6,7')
    a=p.parse_args()
    gpus=list(map(int,a.gpus.split(',')))
    assert len(gpus)==len(set(gpus)) and 5<=len(gpus)<=8
    run(a.mode,gpus)
