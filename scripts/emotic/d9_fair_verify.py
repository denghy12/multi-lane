"""Check complete visual histories, fold boundaries and benchmark score alignment."""
import csv
from pathlib import Path
import numpy as np
import torch

from scripts.emotic.d9_fair_eval import metrics, lock, archived, measure, values
from scripts.emotic.d9_fair_partition import ROOT, MODES, sha, read, require_digest, write_identity, image_key

REFERENCE=Path('../emotic_benchmark_runs/multi_lane_track_a_v0.1/'
               'multi_lane_formal_seed012_20260802_231734/benchmarks/emotic_b5c3_v0.1/A/MULTI-LANE/seed1')


def audit_history():
    report=[]
    for mode in MODES:
        base=ROOT/mode
        spec=read(base/'folds.json')
        for t in range(8):
            fit=base/f'G/formal/fit/task{t}'
            evidence=read(fit.with_suffix('.ok'))
            require_digest(fit.with_suffix('.npz'),read(fit.with_suffix('.json'))['audit_sha256'])
            with np.load(fit.with_suffix('.npz')) as a:
                np.testing.assert_array_equal(a['teacher_fold'],a['visual_fold'])
                rosters={image_key(p):int(i) for p,i in zip(a['ids'],a['visual_fold'])}
                assert all(rosters[image_key(p)]==i for p,i in zip(a['ids'],a['visual_fold']))
            for f in range(7):
                branch=base/f'branches/fold{f}'
                part=spec['folds'][f]['task_holdouts'][str(t)]
                assert set(part['holdout_images'])=={im for im,i in rosters.items() if i==f}
                done=read(branch/f'done/task{t}.json')
                assert done['reused']==(mode=='online' and t==0)
                p=branch/f'compact_checkpoints/task{t}.pth'
                require_digest(p,done['sha256'])
                meta=base/f'capture/fold{f}/train/task{t}.json'
                require_digest(meta,evidence['inputs'][str(f)])
                assert read(meta)['identity']['weights']==done['sha256']
                h=read(branch/f'history/task{t}.json')
                rows=h['epochs']
                assert [r['epoch'] for r in rows]==list(range(1,31))
                n=spec['tasks'][str(t)]['official_people']
                assert h['coverage']['count']==part['train_people']
                for r in rows:
                    assert r['task']==t and r['examples']==n and r['updates']==(n+63)//64
                    assert not r['skipped'] and not r['sampling']['duplicate_within_batches']
                    assert r['sampling']['unique_people']==part['train_people']
                    assert np.isfinite(list(r['mean_batch_losses'].values())).all()
                report.append(dict(method=mode,task=t,fold=f,epochs=len(rows),reused=done['reused'],
                    steps=sum(r['updates'] for r in rows),skipped=sum(r['skipped'] for r in rows),
                    fp32_retries=sum(r['fp32_retries'] for r in rows),
                    seconds=round(sum(r['seconds'] for r in rows),3),weight_sha256=done['sha256']))
    with (ROOT/'training_audit.csv').open('w') as fp:
        writer=csv.DictWriter(fp,list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    return {m:{k:sum(r[k] for r in report if r['method']==m and not r['reused'])
               for k in ('epochs','steps','skipped','fp32_retries')} for m in MODES}


def main():
    assert read(ROOT/'validation_seal.json')==lock()
    status=audit_history()
    print('Training audit',status,flush=True)
    ref,_,old=archived('test')
    per_task={'Ours-Offline':old['stages']}
    with (ROOT/'val_table.tsv').open() as fp:
        rows=list(csv.reader(fp,delimiter='\t'))[1:]
        val={r[0]:np.array(r[1:],float) for r in rows}
    np.testing.assert_allclose(val['Ours-Offline'],values(archived('val')[2]),rtol=0,atol=1e-8)
    with (ROOT/'test_table.tsv').open() as fp:
        line=list(csv.reader(fp,delimiter='\t'))
        table={r[0]:np.array(r[1:],float) for r in line[1:]}
    np.testing.assert_allclose(table['Ours-Offline'],values(old),rtol=0,atol=1e-8)
    for m in MODES:
        for split in ('val','test'):
            base=ROOT/m
            p=base/f'{split}_predictions.npz'
            r=read(base/f'{split}_metrics.json')
            require_digest(p,r['prediction_sha256'])
            with np.load(p) as a:
                result=measure(a['logits'],a['targets26'],a['row_ids'])
                if split=='test':
                    for k,v in ref.items():
                        np.testing.assert_array_equal(a[k],v)
                    np.testing.assert_allclose(table['Ours-'+m.title()],values(result),rtol=0,atol=1e-8)
                    require_digest(ROOT/'validation_seal.json',r['validation_seal'])
                    per_task['Ours-'+m.title()]=result['stages']
                else:
                    np.testing.assert_allclose(val['Ours-'+m.title()],values(result),rtol=0,atol=1e-8)
            assert r['stages']==result['stages']
            np.testing.assert_allclose(values(r),values(result),rtol=0,atol=1e-8)
    ordered=ref['row_ids'].argsort()
    order=ordered[ref['row_ids'][ordered]>=0]
    stages=[]
    for t in range(8):
        a=torch.load(REFERENCE/f'scores/task{t}_scores.pt',map_location='cpu',weights_only=False)
        y=a['targets'].numpy()
        x=a['scores'].float().numpy()
        use=order[ref['targets26'][order,:y.shape[1]].any(1)]
        np.testing.assert_array_equal(y,ref['targets26'][use,:y.shape[1]])
        np.testing.assert_array_equal(a['sample_ids'],
                 ['emotic:test:cvpr_emotic/'+p[5:].replace('#person=',':person=') for p in ref['roster_ids'][use]])
        assert x.shape==y.shape and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
        pred=x>.5
        tp=(pred&y.astype(bool)).sum(0)
        total=pred.sum(0)+y.astype(bool).sum(0)
        stages.append(dict(task=t,people=len(y),classes=y.shape[1],mAP=metrics.mAP(y,x)[0],
                           cF1=(200*tp/np.maximum(1,total)).mean(),oF1=200*tp.sum()/total.sum()))
    per_task['MULTI-LANE']=stages
    multi=values(dict(last=stages[-1],avg_mAP=np.mean([s['mAP'] for s in stages])))
    np.testing.assert_allclose(table['MULTI-LANE'],multi,atol=1e-7,rtol=0)
    assert set(per_task)==set(table)
    with (ROOT/'test_stages.tsv').open('w',newline='') as out:
        writer=csv.DictWriter(out,['method','task','people','classes','mAP','cF1','oF1'],delimiter='\t')
        writer.writeheader()
        for t in range(8):
            for method in table:
                s=per_task[method][t]
                assert all(s[k]==stages[t][k] for k in ('task','people','classes'))
                writer.writerow(dict(method=method,**s))
    record=dict(training=status,stages=8,people=len(order),test_table_sha256=sha(ROOT/'test_table.tsv'),
                test_stages_sha256=sha(ROOT/'test_stages.tsv'),training_audit_sha256=sha(ROOT/'training_audit.csv'),
                validation_seal=sha(ROOT/'validation_seal.json'),matched_reference='MULTI-LANE B5-C3 seed 1')
    write_identity(ROOT/'verified.json',record)
    print(record,flush=True)


if __name__=='__main__':
    main()
