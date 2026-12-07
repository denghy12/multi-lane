"""Print cumulative Full-only Validation and Test mAP from the D9 evaluator."""
import argparse
import json
from pathlib import Path


def full_metrics(root, smoke):
    directory = root / ('smoke_evaluation' if smoke else 'evaluation')
    expected = 2 if smoke else 8
    data = {}
    for split in ('val', 'test'):
        report = json.loads((directory / split / 'result.json').read_text())
        stages = report['stages']
        if report['split'] != split or report['smoke'] != smoke or len(stages) != expected:
            raise ValueError(f'{root}: unexpected {split} evaluation protocol')
        rows = [item['metrics']['full']['all'] for item in stages]
        if [row['task_id'] for row in rows] != list(range(expected)):
            raise ValueError(f'{root}: unexpected task ordering for {split}')
        data[split] = (rows, report['summary']['full']['all'])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='Optional original run for cumulative mAP differences')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    data = full_metrics(args.root, args.smoke)
    ref = full_metrics(args.reference, args.smoke) if args.reference is not None else None
    columns = ['Stage', 'Classes', 'Full Val mAP', 'Full Test mAP']
    if ref:
        columns.extend(('Val delta', 'Test delta'))
    print('| ' + ' | '.join(columns) + ' |')
    print('|' + ' --- |' * len(columns))
    for task in range(len(data['val'][0])):
        row = data['val'][0][task]
        values = [data[s][0][task]['mAP'] for s in ('val', 'test')]
        if ref:
            for split in ('val', 'test'):
                observed, baseline = data[split][0][task], ref[split][0][task]
                if (observed['samples'], observed['seen_classes']) != (baseline['samples'], baseline['seen_classes']):
                    raise ValueError(f'{split} task {task}: reference population or label count differs')
                values.append(observed['mAP'] - baseline['mAP'])
        print(f"| {task} | {row['seen_classes']} | " + ' | '.join(f'{v:.4f}' for v in values) + ' |')
    values = [data[s][1]['average_mAP'] for s in ('val', 'test')]
    if ref:
        values.extend(data[s][1]['average_mAP'] - ref[s][1]['average_mAP'] for s in ('val', 'test'))
    print('| Average | — | ' + ' | '.join(f'{v:.4f}' for v in values) + ' |')


if __name__ == '__main__':
    main()
