"""CPU preflight for bitwise augmentation parity and effective Linux DataLoader speed."""
import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.r1_crossvit_experiment import single_thread_worker
from multi_lane.track_a.runner import LabelView, fit_calibration_indices
from multi_lane.track_a.threaded_joint_loader import ThreadedJointLabelView
from scripts.emotic.run_r1_frozen_cross_view import input_paths


def loader(source, people, classes, batch, threads):
    if threads == 1:
        data = LabelView(source, people, classes)
    else:
        data = ThreadedJointLabelView(source, people, classes, threads)
    return DataLoader(data, batch_size=batch, num_workers=1, prefetch_factor=1, pin_memory=False,
                      worker_init_fn=single_thread_worker, generator=torch.Generator().manual_seed(714))


def verify(source, people, classes, batch, threads):
    ref = loader(source, people, classes, batch, 1)
    candidate = loader(source, people, classes, batch, threads)
    seen = 0
    for (before, y), (after, target) in zip(ref, candidate):
        if not torch.equal(y, target) or before.keys() != after.keys():
            raise ValueError('Mismatched labels, order or missing view')
        for name in before:
            if not torch.equal(before[name], after[name]):
                raise ValueError(f'Mismatched pixels/flag at row block {seen} for {name}')
        seen += len(target)
    if seen != len(people):
        raise ValueError('Incomplete parity sample')
    print(f'threads={threads} bitwise parity for {seen} real people, all fields', flush=True)


def measure(source, people, classes, batch, threads):
    it = iter(loader(source, people, classes, batch, threads))
    next(it)
    start = time.perf_counter()
    count = 0
    for _, targets in it:
        count += len(targets)
    secs = time.perf_counter() - start
    print(f'threads={threads} measured_rows={count} seconds={secs:.3f} rows_per_second={count/secs:.1f}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--threads', default='1,8,12')
    p.add_argument('--rows', type=int, default=320)
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--verify-rows', type=int, default=48)
    opts = p.parse_args()
    threads = [int(v) for v in opts.threads.split(',')]
    if min(threads) < 1 or not 1 <= opts.verify_rows <= opts.rows or not 1 <= opts.batch < opts.rows:
        p.error('Expected positive threads/verify rows, with measured rows greater than the batch size')
    torch.set_num_threads(1)
    source = build_joint_source(input_paths(), 'train')
    classes = tuple(range(10))  # Native B10-C4 Task 0 label columns.
    available, _ = fit_calibration_indices(source, classes, 0.)
    people = np.random.default_rng(8).choice(available, opts.rows, replace=True).tolist()
    for n in threads:
        if n > 1:
            verify(source, people[:opts.verify_rows], classes, opts.batch, n)
    for n in threads:
        measure(source, people, classes, opts.batch, n)


if __name__ == '__main__':
    main()
