"""Run as a script to isolate the pinned, unmodified reference pipeline from the visual tree."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from d9_class_order import ROOT, SIZES, locked, spec_for

REFERENCE = Path('../multi-lane-main-d9-vi-schedules')
REVISION = '6453638871e372513f1a4e6c8b42322083691e0a'


def original_code():
    # The visual and text workers were published on different repository branches.
    # Never import a partially updated mix of the two dependency trees.
    git = ['git', '--no-optional-locks', '-C', str(REFERENCE)]
    if subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip() != REVISION:
        raise ValueError('Reference implementation is not at the verified Git revision')
    if subprocess.check_output(git + ['status', '--porcelain', '--', 'scripts', 'multi_lane']):
        raise ValueError('Uncommitted reference source changes')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(REFERENCE.resolve()))
    from scripts.emotic import d9_vi_schedules as pipeline
    if Path(pipeline.__file__).resolve().parents[2] != REFERENCE.resolve():
        raise RuntimeError('Launch via python scripts/emotic/d9_order_reference.py')
    return pipeline


def configure(protocol, tag):
    pipeline = original_code()
    from multi_lane.track_a.runner import CLASS_ORDER
    spec = spec_for(protocol, tag, CLASS_ORDER)
    src, manifest = locked(spec)
    pipeline.SIZES[protocol] = SIZES[protocol]
    pipeline.SOURCE = ROOT / tag
    pipeline.ROOT = ROOT / tag / 'reference'
    pipeline.CLASS_ORDER = tuple(spec['names'])
    pipeline.configure(protocol)
    # Only the text matrix still uses canonical IDs. The visual heads, targets
    # and accumulated predictions already use consecutive, permuted slots.
    pipeline.teacher.task_indices = lambda t: spec['tasks'][t]['canonical_ids']
    # The historical automatic GPU search must never borrow someone else's GPU.
    pipeline.teacher.claim_gpu = lambda: (pipeline.torch.device('cpu'), None)
    if pipeline.SOURCE / protocol / 'formal' != src or manifest['class_order'] != spec:
        raise ValueError('Mismatched visual inputs')
    return pipeline, spec


def probe(pipeline, spec):
    from scripts.emotic.d9_viewclip_capture import PROMPTS
    teacher = pipeline.teacher
    x, text = teacher.training_inputs(True)
    directory, _ = locked(spec)
    record = json.loads((directory / 'audit.json').read_text())
    if (tuple(x.shape) != (record['context']['train']['boxes'], 1537)
            or hashlib.sha256(text.numpy().tobytes()).hexdigest() != record['text_sha256']):
        raise ValueError('Different frozen features or vocabulary')
    if not pipeline.torch.isfinite(x).all() or x[x[:, -1] == 0, 1024:1536].count_nonzero():
        raise ValueError('Invalid or unmasked person input')
    pieces = []
    for t, task in enumerate(spec['tasks']):
        ids = teacher.task_indices(t)
        prompts = [f"This photo shows {name.lower()} emotion." for name in task['classes']]
        if (pipeline.columns(spec['protocol'], t) != task['slots'] or
                [PROMPTS[i] for i in ids] != prompts or
                [pipeline.CLASS_ORDER[i] for i in task['slots']] != task['classes']):
            raise ValueError('Text/visual task mapping mismatch')
        pieces.append(text[ids].numpy())
    np.testing.assert_array_equal(np.concatenate(pieces)[spec['id_to_slot']], text.numpy())
    print('Reference inputs verified', spec['protocol'], spec['order'], list(x.shape), '26 texts', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('protocol', choices=SIZES)
    ap.add_argument('tag', choices=('R1', 'R2'))
    ap.add_argument('phase', choices=('probe', 'prepare', 'fit', 'val', 'test'))
    ap.add_argument('--task', type=int, help='Fit one disjoint reference task in a fresh CPU process')
    args = ap.parse_args()
    if args.task is not None and (args.phase != 'fit' or args.task not in range(len(SIZES[args.protocol]))):
        ap.error('--task requires fit and a valid zero-based task')
    pipeline, spec = configure(args.protocol, args.tag)
    probe(pipeline, spec)
    if args.phase == 'probe':
        return
    # Later stages require sealed visual results. Use the original single-process
    # implementations of nested calibration, correction and gate fitting.
    run = pipeline.Run(args.protocol)
    if args.phase != 'test' and run.lock.exists():
        if pipeline.read(run.lock) != run.identity():
            raise ValueError('Changed validation lock')
        return
    if args.phase == 'prepare':
        run.prepare()
        run.evaluate('val', replay=True)
    elif args.phase == 'fit':
        for t in (run.tasks if args.task is None else [args.task]):
            for fold in range(-1, 7):
                pipeline.teacher.fit_part(('align', t, fold, False))
            run.fit_gate(t)
    else:
        run.evaluate(args.phase)
        result = pipeline.read(run.out / (args.phase + '_metrics.json'))
        audit = pipeline.read(run.src / 'audit.json')
        for t, stage in enumerate(result['stages']):
            names = spec['names'][:len(spec['tasks'][t]['seen_ids'])]
            if (stage['classes'] != names or stage['people'] != audit['stages'][t][args.phase]
                    or set(stage['metrics']['corrected']['class_AP']) != set(names)):
                raise ValueError('Unexpected cumulative labels, AP columns or scoring cohort')


if __name__ == '__main__':
    main()
