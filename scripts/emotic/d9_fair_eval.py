"""Freeze both validation runs, then evaluate exactly the same two models on Test."""
import csv
from functools import partial
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic.d9_vi_repair import checked_gate
from scripts.emotic.d9_fair_partition import ROOT, MODES, OFFLINE, read, require_digest, sha, task_indices, write_identity
from scripts.emotic.d9_fair_teacher import setup, teacher, ORIGINAL
from scripts.emotic.d9_summary_readout import save_npz

BENCH = Path('../CODE_DDP-benchmark-v0.1/evaluation_metrics.py')
spec=importlib.util.spec_from_file_location('emotic_metrics',BENCH)
metrics=importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
STRICT=Path('../multi-lane-main-d9-vi-strict/output/d9_vi_strict/seed1/formal')


def measure(z,y,rows):
    assert np.isfinite(z).all() and np.isin(y,(0,1)).all() and z.shape==y.shape
    ix=np.flatnonzero(rows>=0)
    ix=ix[rows[ix].argsort()]
    np.testing.assert_array_equal(rows[ix],np.arange(len(ix)))
    stages=[]
    for t in range(8):
        end=max(task_indices(t))+1
        use=ix[y[ix,:end].any(1)]
        labels=y[use,:end]
        # Match the shared paper benchmark's FP32 probabilities and tied ranks.
        prob=1/(1+np.exp(-z[use,:end].astype(np.float32)))
        ap=metrics.mAP(labels,prob)[0]
        binary=prob>.5
        tp=(binary & labels.astype(bool)).sum(0)
        total=binary.sum(0)+labels.astype(bool).sum(0)
        stages.append(dict(task=t,people=len(use),classes=end,mAP=float(ap),
                           cF1=float(np.mean(200*tp/np.maximum(1,total))),
                           oF1=float(200*tp.sum()/total.sum())))
    return dict(last=stages[-1],avg_mAP=float(np.mean([r['mAP'] for r in stages])),stages=stages)


def archived(split):
    p=STRICT/f'{split}_predictions.npz'
    summary=STRICT/f'{split}_summary.json'
    seal=STRICT/'validation_seal.json'
    if split=='val':
        require_digest(summary,read(seal)['files'][summary.name])
    else:
        require_digest(seal,read(summary)['validation_seal_sha256'])
    require_digest(p,read(summary)['prediction_sha256'])
    with np.load(p) as a:
        roster={k:a[k] for k in ('row_ids','roster_ids','image_ids','targets26')}
        logits=a['baseline']
    result=measure(logits,roster['targets26'],roster['row_ids'])
    if split=='test':
        assert result['last']['people']==5368
        require_digest(p,'69a40b6efffe0c0c315e80a98750e7f04677f1ebc97af78078ed732cc6c49be2')
        # final_method/results/verified/b5_c3/main/seed1.json, shared evaluator.
        np.testing.assert_allclose([s['mAP'] for s in result['stages']],
                    [56.30773086846732,47.9903449428465,37.70178815864983,40.15889472394556,
                     39.62624426562382,37.96263000482259,36.682694835787935,33.896681643362335],
                    atol=1e-8,rtol=0)
        np.testing.assert_allclose(values(result),[33.896681643362335,33.740401172504264,
                                   50.527387120651376,41.29087618043824],atol=1e-7,rtol=0)
    return roster,logits,result


def values(r):
    return [r['last'][k] for k in ('mAP','cF1','oF1')]+[r['avg_mAP']]


def predict(mode,split,reference,logits):
    setup(mode)
    data=teacher.context(split)
    x=teacher.inputs(data,'align',split,features=ORIGINAL/'features')
    lookup={p:i for i,p in enumerate(data['ids'])}
    def provide(name,t,ids,face):
        ix=[lookup[p] for p in ids]
        np.testing.assert_array_equal(data['face'][ix],face)
        return teacher.deploy('G',t,x[ix])
    base=ORIGINAL/'G' if mode=='offline' else ROOT/mode/'G'
    if mode=='offline':
        teacher.ROOT=ORIGINAL
        teacher.FITS=ORIGINAL/'teachers'
    heads,provenance=visual.predict_split(split,{mode:('direct_soft',.003)},None,
               gate_source=OFFLINE,gate_reader=partial(checked_gate,base),teacher_provider=provide)
    assert len(heads)==8
    for h in heads:
        for k,v in reference.items():
            np.testing.assert_array_equal(h[k],v)
    z=np.concatenate([h[mode] for h in heads],axis=1)
    if mode=='offline':
        np.testing.assert_allclose(z,logits,atol=1e-8,rtol=0)
    if mode=='online':
        np.testing.assert_allclose(z[:,:5],logits[:,:5],atol=1e-8,rtol=0)
    report=measure(z,reference['targets26'],reference['row_ids'])
    print(split,mode,values(report),flush=True)
    if mode!='offline':
        path=ROOT/mode/f'{split}_predictions.npz'
        save_npz(path,**reference,logits=z)
        write_identity(path.with_name(f'{split}_metrics.json'),dict(**report,prediction_sha256=sha(path),
                        inputs=provenance,validation_seal=sha(ROOT/'validation_seal.json') if split=='test' else None))
    return report


def lock():
    result=dict(protocol='B5-C3',seed=1,threshold=.5,step=.003,metrics=sha(BENCH),probability='numpy_fp32',
                code={p.name:sha(p) for p in (Path(__file__),Path(visual.__file__),Path(teacher.__file__))})
    for mode in MODES:
        base=ROOT/mode
        files=[base/'folds.json',base/'val_metrics.json',base/'val_predictions.npz']
        for t in range(8):
            pt=base/f'G/formal/fit/task{t}.pt'
            meta=pt.with_suffix('.json')
            require_digest(meta,read(pt.with_suffix('.ok'))['sha256'])
            require_digest(pt,read(meta)['sha256'])
            files.extend([pt,meta,base/f'G/teacher/task{t}.json'])
        result[mode]={str(p.relative_to(base)):sha(p) for p in files}
    return result


def verify_previous_seal(current):
    old=ROOT/'precision_review/fp64/validation_seal.json'
    if not old.exists():
        return
    require_digest(old,'aa87df2d07d8015f48a1dcb574d6ef3873d8353ab81030e321ced133a46c6431')
    previous=read(old)
    # Only scoring precision, the evaluator source and the derived metrics may change.
    previous['probability']=current['probability']
    previous['code']['d9_fair_eval.py']=current['code']['d9_fair_eval.py']
    for mode in MODES:
        for key in ('val_metrics.json','val_predictions.npz'):
            require_digest(old.parent/mode/key,previous[mode][key])
        previous[mode]['val_metrics.json']=current[mode]['val_metrics.json']
    assert previous==current
    print('Original seal verified: identical weights, inputs and validation predictions',flush=True)


def main(phase):
    if phase=='replay':
        ref,z,r=archived('val')
        replay=predict('offline','val',ref,z)
        np.testing.assert_allclose(values(r),values(replay),rtol=0,atol=1e-7)
        print('Validation replay passed',flush=True)
        return
    assert phase in ('val','test')
    seal=ROOT/'validation_seal.json'
    if phase=='test' or seal.exists():
        assert read(seal)==lock()
        verify_previous_seal(read(seal))
    ref,z,old=archived(phase)
    results={'Ours-Offline':old}
    for mode in MODES:
        results['Ours-'+mode.title()]=predict(mode,phase,ref,z)
    if phase=='val':
        current=lock()
        verify_previous_seal(current)
        write_identity(seal,current)
    with (ROOT/f'{phase}_table.tsv').open('w') as out:
        w=csv.writer(out,delimiter='\t')
        w.writerow(['Method','Last mAP','Last cF1','Last oF1','Avg mAP'])
        if phase=='test':
            w.writerow(['MULTI-LANE',31.39838070082377,31.771921300451634,49.18254248476383,38.240950471520584])
        for name,r in results.items():
            w.writerow([name,*values(r)])


if __name__=='__main__':
    main(sys.argv[1])
