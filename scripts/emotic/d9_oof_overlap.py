"""Precompute complete formal CLS captures on idle GPUs during the native Stage 1 jobs."""
import argparse
import concurrent.futures
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import threading
import time

STAGES = {'b10c4': 5, 'b4c2': 12}
ARMS = ('full', 'fold0', 'fold1', 'fold2')
STOPPING = threading.Event()


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def publish_once(source, target):
    """Publish an entire signed directory or leave the existing owner untouched."""
    target.parent.mkdir(parents=True, exist_ok=True)
    libc = ctypes.CDLL(None, use_errno=True)
    move = libc.renameat2
    move.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    move.restype = ctypes.c_int
    if move(-100, os.fsencode(source), -100, os.fsencode(target), 1) == 0:
        return True
    error = ctypes.get_errno()
    if error in (errno.EEXIST, errno.ENOTEMPTY):
        return False
    raise OSError(error, os.strerror(error), target)


def ensure_link(link, target):
    if not link.is_symlink():
        link.symlink_to(target)
    if link.resolve(strict=True) != target.resolve(strict=True):
        raise RuntimeError(f'Unexpected scratch link {link}')


def training_window(base, protocol):
    root = base / protocol / 'seed1'
    # Yield the device AND the destination well before the native capture jobs start.
    # Require at least one entire as-yet-unfinished penultimate stage. Training
    # must still run that stage and all 30 epochs of its final stage afterwards.
    return ('formal stage1' in (root/'pipeline.status').read_text()
            and not (root/'formal/validation_seal.json').exists()
            and any(not (root/'formal/branches'/f'fold{f}'/'compact_checkpoints'/
                         f'task{STAGES[protocol]-2}.pth').exists() for f in range(5)))


def verify(directory, repo, official, protocol, arm, split):
    stages = STAGES[protocol]
    fold = None if arm == 'full' else int(arm[4:])
    branches = official/'branches'/arm
    common = dict(protocol=protocol, split=split, fold=fold, config_sha256=sha(branches/'config.json'),
                  roles_sha256=sha(branches/'train_image_roles.json'), folds_sha256=sha(official/'folds.json'),
                  file_sha256=sha(repo/'scripts/emotic/d9_stack_protocol_io.py'), smoke=False,
                  batch_size=32, val_seal_sha256=None)
    expected_names = {f'task{k}.{extension}' for k in range(stages) for extension in ('npz','json')}
    if {p.name for p in directory.iterdir()} != expected_names:
        raise ValueError(f'Incomplete/unexpected staged captures in {directory}')
    sizes = read(official/'folds.json')['task_sizes']
    start = 0
    for task, width in enumerate(sizes):
        ckpt = task if split == 'train' else stages-1
        record = read(directory/f'task{task}.json')
        expected = dict(common, checkpoint_task=ckpt, checkpoint_sha256=sha(branches/'compact_checkpoints'/f'task{ckpt}.pth'))
        if (record['identity'] != expected or record['task'] != task
                or record['class_indices'] != list(range(start, start+width))
                or record['sha256'] != sha(directory/f'task{task}.npz')):
            raise ValueError(f'Input signature or capture digest changed: {directory}/task{task}')
        start += width


def device_busy(gpu):
    result = subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'], text=True)
    return any(line.strip().isdigit() for line in result.splitlines())


def stop(group):
    if group.poll() is None:
        os.killpg(group.pid, signal.SIGTERM)
        try:
            group.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(group.pid, signal.SIGKILL)
            group.wait()


def run_job(repo, base, scratch, gpu, job):
    protocol, arm, split = job
    gpu_owner = 'b10c4' if gpu < 4 else 'b4c2'
    def open_window():
        return not STOPPING.is_set() and training_window(base, protocol) and training_window(base, gpu_owner)
    official = base/protocol/'seed1/formal'
    rel = Path('capture')/arm/split
    target = official/rel
    if target.exists() or not open_window():
        return
    partial = scratch/protocol/arm/split
    partial.mkdir(parents=True, exist_ok=True)
    # An interrupted npz/json writer can leave a private PID-named temporary.
    # Quarantine those files before resuming so no leftover is published.
    for leftover in (partial/rel).glob('task*.*.tmp'):
        if leftover.name.split('.')[-2].isdigit():
            quarantine = partial/'interrupted'
            quarantine.mkdir(exist_ok=True)
            leftover.rename(quarantine/f'{time.time_ns()}-{leftover.name}')
    for name in ('branches','folds.json'):
        ensure_link(partial/name, official/name)
    cmd = [os.environ.get('D9_PYTHON','/opt/conda/envs/ddp/bin/python'), '-u', '-m',
           'scripts.emotic.d9_stack_protocol', protocol, 'io', split, '--out', str(partial),
           '--workers','1','--batch-size','32']
    if arm != 'full':
        cmd += ['--fold',arm[4:]]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUBLAS_WORKSPACE_CONFIG=':4096:8',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', PYTHONHASHSEED='1')
    log = repo/'logs/d9_oof_overlap'/f'{protocol}_{arm}_{split}.log'
    log.parent.mkdir(parents=True,exist_ok=True)
    print('start', gpu, protocol, arm, split, flush=True)
    with log.open('a') as stream:
        child = subprocess.Popen(cmd, cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            while child.poll() is None:
                if not open_window() or target.exists():
                    return
                time.sleep(3)
            if child.returncode != 0:
                raise RuntimeError(f'{job} child exited with status {child.returncode}; see {log}')
        finally:
            stop(child)
    verify(partial/rel, repo, official, protocol, arm, split)
    if open_window() and not target.exists():
        result = publish_once(partial/rel, target)
        print('published' if result else 'kept existing', gpu, protocol, arm, split, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, choices=(2,3,6), nargs='+', default=[2,3,6])
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if len(args.gpus) != len(set(args.gpus)):
        parser.error('Use distinct devices')
    base = Path('output/d9_oof_cocoer_protocols').resolve(strict=True)
    repo = base.parent.parent
    if not (repo/'scripts/emotic/d9_stack_protocol_io.py').is_file():
        raise RuntimeError('Expected the official experiment worktree and its native IO implementation')
    queue = Queue()
    # Cross protocols before starting a second arm, and handle full-roster TRAIN first.
    for arm, split in [('full','train'),('full','val'),*((arm,'train') for arm in ARMS[1:])]:
        for protocol in STAGES:
            official = base/protocol/'seed1/formal'
            done = official/'branches'/arm/'training_complete.json'
            if (training_window(base, protocol) and done.is_file() and read(done)['status'] == 'complete'
                    and not (official/'capture'/arm/split).exists()):
                print('eligible', protocol, arm, split, flush=True)
                queue.put((protocol,arm,split))
    if args.dry_run or queue.empty():
        return
    scratch = base/'.overlap'
    scratch.mkdir(exist_ok=True)
    with (scratch/'launcher.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: STOPPING.set())
        def worker(gpu):
            while not STOPPING.is_set() and not device_busy(gpu):
                try:
                    job = queue.get_nowait()
                except Empty:
                    return
                run_job(repo,base,scratch,gpu,job)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            futures = [pool.submit(worker,gpu) for gpu in args.gpus]
            for future in futures:
                future.result()
        if not queue.empty():
            print(f'{queue.qsize()} jobs left to the native pipeline', flush=True)


if __name__ == '__main__':
    main()
