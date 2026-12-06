"""Run one native EMOTIC schedule per process before importing the legacy D9 workers."""
import argparse
import runpy
import sys

SCHEDULES = {'b10c4': (10, 4, 4, 4, 4), 'b4c2': (4,) + (2,) * 11}
WORKERS = {'train': 'd9_stack_protocol_train', 'io': 'd9_stack_protocol_io',
           'fusion': 'd9_stack_protocol_fusion'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol', choices=SCHEDULES)
    parser.add_argument('worker', choices=WORKERS)
    parser.add_argument('worker_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if '--protocol' in args.worker_args:
        parser.error('Set the protocol once, before the worker name.')
    # Historical D9 workers bind TASK_SIZES and derived constants at import time.
    # Install the requested schedule in this isolated worker before those imports.
    from multi_lane.track_a import runner
    runner.TASK_SIZES = SCHEDULES[args.protocol]
    expected = tuple(range(len(runner.CLASS_ORDER)))
    actual = tuple(c for t in range(len(runner.TASK_SIZES)) for c in runner.task_indices(t))
    if actual != expected:
        raise ValueError('Native schedule must cover all 26 classes in order')
    module = 'scripts.emotic.' + WORKERS[args.worker]
    sys.argv = [module, *args.worker_args, '--protocol', args.protocol]
    runpy.run_module(module, run_name='__main__')


if __name__ == '__main__':
    main()
