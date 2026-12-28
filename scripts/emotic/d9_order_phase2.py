"""Phase 2 for the eight audited EMOTIC schedules. Only the idle observer dispatches runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback

from scripts.emotic.d9_order_idle import ARM, IDLE_SECONDS, LOG, sample, stamp, write

BASE = Path('output/emotic_order')
OUT = BASE / 'phase2'
PENDING = BASE / 'pending.json'
STATUS = OUT / 'status.json'
REFERENCE = Path('../multi-lane-main-d9-vi-schedules')
ARMS = ('full',) + tuple(f'fold{n}' for n in range(7))
WORKER = [sys.executable, '-u', '-m', 'scripts.emotic.d9_order_worker']
TEACHER = [sys.executable, '-u', 'scripts/emotic/d9_order_reference.py']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def git(*cmd, cwd='.'):
    return subprocess.check_output(['git', '--no-optional-locks', *cmd], cwd=cwd, text=True).strip()


def env(device=None):
    return dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                CUDA_VISIBLE_DEVICES='' if device is None else str(device), PYTHONHASHSEED='1',
                PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                OPENBLAS_NUM_THREADS='1')


def preflight():
    from multi_lane.track_a.runner import CLASS_ORDER
    from multi_lane.track_a.openai_clip_loader import OPENAI_VIT_B16_SHA256
    from scripts.emotic.d9_class_order import SIZES, ORDERS, locked, spec_for
    from scripts.emotic.run_r1_frozen_cross_view import input_paths
    from scripts.emotic.run_d9_relation_training import branch_configs

    check(not git('status', '--porcelain'), 'Use the clean experimental worktree')
    revision = git('rev-parse', 'HEAD')
    check(git('branch', '--show-current') == 'exp/emotic-random-class-order' and
          git('rev-parse', '@{upstream}') == revision, 'Unexpected branch/upstream')
    check(git('rev-parse', 'HEAD', cwd=REFERENCE) == '6453638871e372513f1a4e6c8b42322083691e0a'
          and not git('status', '--porcelain', '--', 'scripts', 'multi_lane', cwd=REFERENCE),
          'Changed teacher code')
    inputs = input_paths()
    branch_configs(inputs)
    check(sha(inputs.clip_checkpoint) == OPENAI_VIT_B16_SHA256, 'Wrong CLIP weights')
    check((inputs.data_root / 'CVPR17_Annotations.mat').is_file(), 'Missing annotations')
    for split in ('train', 'val', 'test'):
        check((inputs.face_manifest_root / 'manifests' / (split + '.jsonl')).is_file(), 'Missing faces')
        for cache in ('d9-cocoer-vi', 'd9-vi-repair'):
            fp = Path('../multi-lane-main-' + cache) / 'output' / cache.replace('-', '_') / 'seed1/features' / (split + '.npz')
            check(sha(fp) == read(fp.with_suffix('.json'))['sha256'], f'Changed cache {fp}')
    check(read(BASE / 'smoke/R1/b10c4/smoke.json')['status'] == 'PASS', 'Smoke missing')
    jobs = read(PENDING)['jobs']
    check([(j['protocol'], j['order']) for j in jobs] == [(p, o) for p in SIZES for o in ('R1', 'R2')],
          'Pending class orders changed')
    for job in jobs:
        p, o = job['protocol'], job['order']
        spec = spec_for(p, o, CLASS_ORDER)
        root, _ = locked(spec)
        audit = read(root / 'audit.json')
        check(job['train_seed'] == 1 and job['order_seed'] == ORDERS[o] and
              job['order_sha256'] == spec['order_sha256'] and job['folds_sha256'] == audit['folds_sha256']
              and job['visual_runs'] == 8 and job['stages'] == len(spec['tasks']) and
              8 * sum(s['full_updates'] for s in audit['stages']) == job['visual_updates'],
              f'Unexpected pending run {p}/{o}')
        for kind in ('reader', 'text', 'pixels'):
            marker = LOG.parent / f'{kind}_{p}_{o}.log'
            check(f'verified {p} {o}' in marker.read_text(), 'Missing check ' + str(marker))
        job['audit_sha256'] = sha(root / 'audit.json')
        print('AUDITED', p, o, job['stages'], job['visual_updates'], flush=True)
    check(shutil.disk_usage(BASE).free > 32 * 2**30, 'Not enough space for eight runs')
    return dict(revision=revision, pending_sha256=sha(PENDING), jobs=jobs, checked=stamp(),
                clip=OPENAI_VIT_B16_SHA256, visual_epochs=30, batch_size=64, teacher_epochs=20,
                gate_steps=100, correction_step=.003, idle_seconds=IDLE_SECONDS)


def check_seal(root):
    path = root / 'validation_seal.json'
    files = read(path)
    check(str(root / 'val_metrics.json') in files and files, f'Invalid validation seal {root}')
    for file, expected in files.items():
        check(sha(Path(file)) == expected, f'Sealed input changed {file}')
    return sha(path)


def summarize(job):
    p, o = job['protocol'], job['order']
    base = BASE / o
    src, ref = base / p / 'formal', base / 'reference' / p
    audit = read(src / 'audit.json')
    check(sha(src / 'audit.json') == job['audit_sha256'] and sha(src / 'folds.json') == job['folds_sha256'],
          'Changed training population')
    check_seal(src)
    seal = check_seal(ref)
    result = dict(protocol=p, order=o, order_seed=job['order_seed'], train_seed=1)
    for split in ('val', 'test'):
        report = read(ref / (split + '_metrics.json'))
        if split == 'test':
            check(report['validation_seal_sha256'] == seal, 'Test used another validation lock')
        check(len(report['stages']) == job['stages'], 'Incomplete metrics')
        scores = []
        for t, stage in enumerate(report['stages']):
            plan = audit['spec']['tasks'][t]
            names = audit['spec']['names'][:len(plan['seen_ids'])]
            metrics = stage['metrics']['corrected']
            check(stage['classes'] == names and set(metrics['class_AP']) == set(names) and
                  stage['people'] == audit['stages'][t][split] and stage['task'] == t and
                  sha(ref / (split + '_predictions') / f'task{t}.npz') == stage['prediction_sha256'],
                  'Unexpected prediction file, population or AP columns')
            scores.append(metrics['mAP'])
        agg = report['aggregate']['corrected']
        check(all(0 <= s <= 100 for s in scores) and math.isclose(agg['final_mAP'], scores[-1])
              and math.isclose(agg['average_mAP'], sum(scores) / len(scores)), 'Invalid mAP')
        result[split + '_last'] = scores[-1]
        result[split + '_avg'] = agg['average_mAP']
    return result


class Queue:
    def __init__(self, ticket, dispatch):
        self.ticket, self.devices = ticket, dispatch['uuids']
        self.guard = threading.Lock()
        self.active = {}
        self.done = []
        self.group = None

    def publish(self, status='RUNNING', **extra):
        write(STATUS, dict(status=status, updated=stamp(), pid=os.getpid(), revision=self.ticket['revision'],
                           current=self.group, active=self.active, completed=self.done,
                           pending=[f"{j['protocol']}_{j['order']}" for j in self.ticket['jobs'][len(self.done):]
                                    if f"{j['protocol']}_{j['order']}" != self.group], **extra))

    def available(self, device):
        while True:
            snap = sample()
            if snap.get('uuids') == self.devices and device not in snap['busy']:
                return
            time.sleep(5)

    def worker(self, label, cmd, gpu=None, retry_oom=False):
        log = LOG / self.group / (label + '.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a') as stream:
            for attempt in range(3 if retry_oom else 1):
                with self.guard:
                    self.active[label] = dict(gpu=gpu, phase='checking', log=str(log))
                    self.publish()
                if gpu is not None:
                    self.available(gpu)
                args = [*cmd, '--prefetch', '0' if attempt else '3'] if retry_oom else cmd
                print(stamp(), args, file=stream, flush=True)
                proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, env=env(gpu))
                with self.guard:
                    self.active[label].update(pid=proc.pid, phase='running', start=stamp())
                    self.publish()
                code = proc.wait()
                with self.guard:
                    self.active.pop(label)
                    self.publish()
                if code == 0:
                    return
                if code != 75 or not retry_oom or attempt == 2:
                    raise RuntimeError(f'{label} exited {code}. See {log}')
                time.sleep(15)

    def one(self, job):
        p, o = job['protocol'], job['order']
        self.group = f'{p}_{o}'
        self.publish()
        print(stamp(), self.group, 'START', flush=True)
        visual = WORKER + [p, o]
        teacher = TEACHER + [p, o]
        src, ref = BASE / o / p / 'formal', BASE / o / 'reference' / p
        check(sha(src / 'audit.json') == job['audit_sha256'] and sha(src / 'folds.json') == job['folds_sha256'],
              'Changed job identity')
        if (ref / 'test_metrics.json').exists():
            return summarize(job)

        def branch(index):
            arm = ARMS[index]
            self.worker(arm, visual + ['train', '--arm', arm, '--workers', '2'], index, True)
            root = src / 'branches' / arm
            cfg = read(root / 'config.json')
            check(cfg['folds_sha256'] == job['folds_sha256'] and cfg['seed'] == 1 and cfg['epochs'] == 30
                  and cfg['batch_size'] == 64 and not cfg['smoke'] and cfg['arm'] == arm, 'Invalid branch config')
            total = 0
            for t in range(job['stages']):
                epochs = read(root / 'history' / f'task{t}.json')['epochs']
                check(len(epochs) == 30 and all(r['skipped'] == 0 and all(
                    math.isfinite(x) for x in r['mean_batch_losses'].values()) for r in epochs), 'Bad epoch')
                total += sum(r['updates'] for r in epochs)
            check(total * 8 == job['visual_updates'], 'Wrong branch update budget')
            fold = [] if not index else ['--fold', str(index - 1)]
            self.worker('io_' + arm, visual + ['io', '--phase', 'train', *fold], index)
            if not index:
                self.worker('io_val', visual + ['io', '--phase', 'val'], index)

        if not (src / 'validation_seal.json').exists():
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(branch, range(8)))
            for phase in ('fit', 'val'):
                self.worker('visual_' + phase, visual + ['fusion', '--phase', phase])
        check_seal(src)

        if not (ref / 'validation_seal.json').exists():
            self.worker('prepare', teacher + ['prepare'])
            def fit(t):
                self.worker(f'reference_{t}', teacher + ['fit', '--task', str(t)])
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(fit, range(job['stages'])))
            self.worker('reference_val', teacher + ['val'])
        check_seal(ref)
        check_seal(src)
        self.worker('io_test', visual + ['io', '--phase', 'test'], 0)
        self.worker('visual_test', visual + ['fusion', '--phase', 'test'])
        self.worker('reference_test', teacher + ['test'])
        return summarize(job)

    def execute(self):
        try:
            for job in self.ticket['jobs']:
                result = self.one(job)
                self.done.append(result)
                print(stamp(), 'COMPLETE', result, flush=True)
                tmp = OUT / 'metrics.csv.tmp'
                with tmp.open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(result))
                    writer.writeheader()
                    writer.writerows(self.done)
                tmp.replace(OUT / 'metrics.csv')
            self.group = None
            self.publish('COMPLETE')
        except BaseException as exc:
            self.publish('FAILED', error=str(exc))
            traceback.print_exc()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'arm', 'run'))
    args = parser.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (LOG / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'run':
            ticket, event = read(ARM), read(LOG / 'dispatch.json')
            check(event['pid'] == os.getppid() and event['seconds'] >= IDLE_SECONDS and
                  event['revision'] == ticket['revision'] == git('rev-parse', 'HEAD')
                  and not event['busy'] and not event['final']['busy']
                  and sha(PENDING) == ticket['pending_sha256'], 'Observer/plan mismatch')
            Queue(ticket, event).execute()
            return
        ticket = preflight()
        if args.action == 'arm':
            check(not ARM.exists(), 'Already armed')
            check(not STATUS.exists() or read(STATUS)['status'] == 'FAILED', 'Queue already exists')
            observer = read(LOG / 'idle.json')
            os.kill(observer['pid'], 0)
            write(STATUS, dict(status='WAITING_FOR_IDLE', armed=stamp(), revision=ticket['revision'],
                               observer=observer['pid'], jobs=len(ticket['jobs'])))
            write(ARM, ticket)
        print(args.action, ticket['revision'], len(ticket['jobs']), flush=True)


if __name__ == '__main__':
    main()
