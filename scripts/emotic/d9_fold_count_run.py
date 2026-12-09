"""Run a Task 0 fold-count comparison with memory-admitted GPU 0 workers."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_r1_frozen_cross_view import queue
from scripts.emotic.d9_fold_queue import JOB_MEMORY_MIB, train_queue


ROOT = Path('output/d9_fold_count/seed1')
COMPARISON = ROOT / 'compare_3_5_7'
LOGS = Path('logs/d9_fold_count/seed1')
ANCHOR = Path('../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1')


def command(module, *arguments):
    return [sys.executable, '-u', '-m', 'scripts.emotic.' + module, *map(str, arguments)]


def run(mode, concurrency):
    root = COMPARISON / mode
    root.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for folds in (7, 3):
        out = ROOT / f'k{folds}' / mode
        subprocess.run(command('d9_full_train_oof_partition', '--mode', mode, '--folds', folds,
                               '--anchored', ANCHOR / mode, '--out', out), check=True)
        for fold in range(folds):
            jobs.append(dict(name=f'{mode}_k{folds}_fold{fold}', memory_mib=JOB_MEMORY_MIB,
                             progress=out / 'branches' / f'fold{fold}' / 'progress.json',
                             command=command('d9_full_train_oof_stage1', '--mode', mode,
                                             '--manifest', out / 'folds.json', '--fold', fold,
                                             '--output', out / 'branches' / f'fold{fold}',
                                             '--workers', 2)))
    train_queue(jobs, LOGS, root, concurrency=concurrency)
    captures = []
    for folds in (7, 3):
        out = ROOT / f'k{folds}' / mode
        for fold in range(folds):
            captures.append(dict(name=f'{mode}_capture_k{folds}_fold{fold}', memory_mib=9000,
                                 command=command('d9_full_train_oof_capture', '--mode', mode,
                                                 '--fold', fold, '--split', 'train', '--out', out,
                                                 '--branches', out / 'branches' / f'fold{fold}',
                                                 '--anchored', ANCHOR / mode, '--workers', 2)))
    queue(captures, LOGS, root, 'capture', concurrency=min(concurrency, 2))
    for stage in ('fit', 'val', 'test', 'report'):
        subprocess.run(command('d9_fold_count_eval', stage, '--mode', mode), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'formal'))
    parser.add_argument('--concurrency', type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    root = COMPARISON / args.mode
    root.mkdir(parents=True, exist_ok=True)
    status = dict(mode=args.mode, started_at=time.time(), gpu=0, concurrency=args.concurrency,
                  train_job_memory_mib=JOB_MEMORY_MIB,
                  candidates=[3, 5, 7], new_branch_sets=10, reused_branch_sets=5)
    write_json(root / 'run_status.json', dict(status, status='running'))
    try:
        run(args.mode, args.concurrency)
    except Exception as error:
        write_json(root / 'run_status.json', dict(status, status='failed', error=repr(error),
                                                 stopped_at=time.time()))
        raise
    write_json(root / 'run_status.json', dict(status, status='complete', stopped_at=time.time()))


if __name__ == '__main__':
    main()
