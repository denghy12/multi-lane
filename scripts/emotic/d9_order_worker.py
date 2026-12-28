"""Run exactly one audited visual schedule per interpreter. No automatic GPU selection."""
import argparse
import runpy
import sys

from scripts.emotic.d9_class_order import SIZES, locked, spec_for


def install(protocol, tag):
    from multi_lane.track_a import runner
    from scripts.emotic import d9_stack_protocol as stack
    spec = spec_for(protocol, tag, runner.CLASS_ORDER)
    runner.CLASS_ORDER = tuple(spec['names'])
    runner.TASK_SIZES = SIZES[protocol]
    stack.SCHEDULES[protocol] = SIZES[protocol]
    from scripts.emotic import d9_full_train_oof_partition as partition
    partition.FOLDS = 7
    if any(tuple(task['slots']) != runner.task_indices(t) for t, task in enumerate(spec['tasks'])):
        raise ValueError('Current label slots do not match classifier heads')
    return spec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('protocol', choices=SIZES)
    ap.add_argument('tag', choices=('R1', 'R2'))
    ap.add_argument('action', choices=('check', 'pixels', 'train', 'io', 'fusion'))
    ap.add_argument('options', nargs=argparse.REMAINDER)
    args = ap.parse_args()
    spec = install(args.protocol, args.tag)
    out, manifest = locked(spec)
    if args.action == 'pixels':
        from scripts.emotic.d9_order_audit import check_pixels
        check_pixels(spec, out)
        return
    if args.action == 'check':
        from scripts.emotic.d9_order_audit import check_reader
        check_reader(spec, manifest)
        return
    if any(arg.split('=')[0] in ('--out', '--root', '--mode', '--protocol') for arg in args.options):
        ap.error('Output directory and schedule are fixed by the audit')
    if args.action == 'train':
        worker_args = ['train', '--mode', 'formal', '--root', str(out)]
    else:
        worker_args = ['--out', str(out)]
    module = 'scripts.emotic.d9_stack_protocol_' + args.action
    sys.argv = [module, *args.options, *worker_args, '--protocol', args.protocol]
    runpy.run_module(module, run_name='__main__')


if __name__ == '__main__':
    main()
