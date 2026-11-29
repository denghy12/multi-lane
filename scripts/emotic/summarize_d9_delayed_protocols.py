"""Verify the two protocol assessments and publish the benchmark table."""
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.r1_crossvit_experiment import read, write, sha
from multi_lane.track_a.runner import TASK_PROTOCOLS, compute_metrics
from scripts.emotic.d9_delayed_train import run_root

ROOT = Path('output/d9_delayed_protocols')
HISTORY = {
    'b10c4': [46.1949,51.2654,34.9875,38.9575,26.9628,50.2139],
    'b5c3': [44.0329,51.1335,33.1770,40.2083,32.9694,49.7630],
    'b4c2': [39.5896,47.0239,30.2225,37.7919,32.9142,43.6358],
}
TEST_PEOPLE = {
    'b10c4': [4686,5232,5348,5366,5368],
    'b4c2': [3096,4248,4600,4686,5104,5232,5244,5348,5354,5366,5367,5368],
}


def checked_scores(root, protocol):
    sizes=TASK_PROTOCOLS[protocol]
    config=read(root/'config.json')
    if config['tasks']!=len(sizes) or tuple(config.get('task_sizes',TASK_PROTOCOLS['b5c3']))!=sizes:
        raise ValueError(f'Wrong schedule in {root}')
    seal=read(root/'val_seal.json')
    complete=read(root/'complete.json')
    assert seal['summary']==sha(root/'val_summary.json')
    assert complete['test']==sha(root/'test_summary.json') and complete['val']==sha(root/'val_seal.json')
    methods=('before','after','initial','fixed')
    table={m:[] for m in methods}
    for split in ('val','test'):
        summaries=read(root/f'{split}_summary.json')
        series={m:[] for m in methods}
        for t in range(len(sizes)):
            path=root/split/f'task{t}.npz'
            stage=read(path.with_suffix('.json'))
            assert sha(path)==stage['predictions'] and stage['identity']['model']==sha(root/'compact_checkpoints'/f'task{t}.pth')
            if split=='val':
                assert seal['stages'][t]==sha(path.with_suffix('.json'))
            else:
                assert stage['identity']['val_seal']==complete['val']
            with np.load(path) as f:
                labels=torch.from_numpy(f['targets'])
                assert labels.shape[1]==sum(sizes[:t+1])
                if split=='test' and protocol in TEST_PEOPLE:
                    assert labels.shape[0]==TEST_PEOPLE[protocol][t]
                for m in methods:
                    metric=compute_metrics(t,torch.from_numpy(f[m]).sigmoid(),labels,.5)
                    np.testing.assert_allclose(metric.per_class_ap,stage['metrics'][m]['per_class_ap'],rtol=0,atol=1e-8)
                    series[m].append((metric.mAP,metric.cF1,metric.oF1))
        for m,stages in series.items():
            maps=[r[0] for r in stages]
            final,cf1,of1=stages[-1]
            avg=float(np.mean(maps))
            np.testing.assert_allclose([final,avg],[summaries[m]['final'],summaries[m]['average']],rtol=0,atol=1e-8)
            table[m].extend([final,avg])
            if split=='test':
                if protocol!='b5c3':
                    np.testing.assert_allclose([cf1,of1],[summaries[m]['final_cF1'],summaries[m]['final_oF1']],rtol=0,atol=1e-8)
                table[m].extend([cf1,of1])
    return table


def main():
    torch.set_num_threads(2)
    rows={}
    lines=['| 协议 | 方法 | 阶段数 | Val 最终 mAP | Val 阶段平均 | Test 最终 mAP | Test 阶段平均 | Test 最终 cF1 | Test 最终 oF1 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for protocol,label in [('b10c4','B10-C4'),('b5c3','B5-C3'),('b4c2','B4-C2')]:
        root=run_root(protocol,'formal')
        if protocol=='b5c3':
            root=Path('../multi-lane-main-d9-delayed-pair')/root
        table=checked_scores(root,protocol)
        rows[protocol]=dict(**table,historical=HISTORY[protocol])
        for k,method in [('before','见前'),('initial','起始'),('fixed','同模型固定'),('after','见后'),('historical','历史 D')]:
            values=rows[protocol][k]
            lines.append(f'| {label} | {method} | {len(TASK_PROTOCOLS[protocol])} | '+' | '.join(f'{x:.4f}' for x in values)+' |')
    write(ROOT/'benchmark.json',rows)
    output=ROOT/'benchmark.md'
    temp=output.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(output)
    print('\n'.join(lines))


if __name__=='__main__':
    main()
