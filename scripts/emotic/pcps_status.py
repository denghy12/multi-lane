"""Read-only queue snapshot. Run from the project root with python3 -m scripts.emotic.pcps_status."""
import json
from datetime import datetime
from pathlib import Path

LOG = Path('logs/pcps_b5c3/seed1')
ROOT = Path('output/pcps_b5c3/seed1/formal')


def read(path):
    return json.loads(path.read_text())


def main():
    print(datetime.now().astimezone().isoformat(timespec='seconds'), 'EMOTIC B5-C3 seed 1')
    for job in ('train', 'eval', 'profile'):
        path = LOG/(job+'.status')
        status = path.read_text().strip() if path.is_file() else 'pending'
        print(job, 'finished' if status == '0' else status, end='    ')
    print()
    if (LOG/'eval.log').exists():
        print((LOG/'eval.log').read_text().strip().splitlines()[-1:])
    print('GPU  path   stage  epoch   updates       skipped  fp32 retries')
    for gpu, arm in enumerate(['full']+['fold'+str(i) for i in range(7)]):
        path = ROOT/'branches'/arm
        if not (path/'progress.json').exists():
            print(gpu,arm,'waiting')
            continue
        row = read(path/'progress.json')
        cfg = read(path/'config.json')
        budgets = cfg['equal_updates']['tasks']
        total = cfg['epochs']*sum(v['updates'] for v in budgets.values())
        previous = cfg['epochs']*sum(budgets[str(i)]['updates'] for i in range(row['task']))
        done = previous + row['epoch']*budgets[str(row['task'])]['updates']
        print(f"{gpu:>3}  {arm:<6} {row['task']+1:>3}/8  {row['epoch']:>3}/30  "
              f"{done:>5}/{total}    {row['skipped']:>3}      {row['fp32_retries']:>3}")
    print('Skipped updates and fp32 retries refer to the latest epoch.')
    for split in ('val','test'):
        paths = sorted((ROOT/'predictions'/split).glob('prefix?.json'))
        if not paths:
            print(split,'pending')
            continue
        record = read(paths[-1])
        print(split,len(record['stages']),'completed stages. Last / stage-averaged mAP')
        for method in ('E','F','F-E','D-B','C-A','F-G'):
            m = record['methods'][method]
            print(f"{method:<4} {m['final_mAP']:.4f} / {m['average_mAP']:.4f}")


if __name__=='__main__':
    main()
