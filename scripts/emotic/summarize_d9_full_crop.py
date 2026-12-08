"""Print matched Full-only Val/Test mAP for the three crop experiments."""
import argparse
import json
from pathlib import Path


MODES = ('historical', 'miss_retry', 'random_retry')


def summarize(roots):
    reports = {}
    protocol = None
    rosters = {}
    for root in roots:
        for split in ('val', 'test'):
            report = json.loads((root / 'evaluation' / split / 'result.json').read_text())
            identity = report['identity']
            mode = identity['mode']
            stages = report['stages']
            if (mode not in MODES or (mode, split) in reports or report['split'] != split
                    or identity.get('readout') != 'full_only'):
                raise ValueError(f'{root}: unexpected experiment identity or split')
            if split == 'test' and reports[mode, 'val']['identity'] != identity:
                raise ValueError(f'{root}: Validation and Test checkpoint identities differ')
            run_protocol = tuple(identity[k] for k in ('seed', 'smoke', 'last_task', 'batch_size', 'code_sha256'))
            if protocol is not None and run_protocol != protocol:
                raise ValueError(f'{root}: experiment protocols differ')
            protocol = run_protocol
            if [s['task'] for s in stages] != list(range(identity['last_task'] + 1)):
                raise ValueError(f'{root}: incomplete stage results')
            roster = [(s['roster_sha256'], s['people'], s['classes']) for s in stages]
            if split in rosters and roster != rosters[split]:
                raise ValueError(f'{root}: evaluation cohorts or task labels differ')
            rosters[split] = roster
            reports[mode, split] = report
    print('task\tmode\tVal mAP\tΔ Val\tTest mAP\tΔ Test')
    for task in range(protocol[2] + 1):
        for mode in MODES:
            values = []
            for split in ('val', 'test'):
                score = reports[mode, split]['stages'][task]['metrics']['full']['mAP']
                base = reports['historical', split]['stages'][task]['metrics']['full']['mAP']
                values.extend([f'{score:.4f}', f'{score-base:+.4f}'])
            print('\t'.join([str(task), mode, *values]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', type=Path, nargs=3, metavar='RUN_DIRECTORY')
    summarize(parser.parse_args().roots)
