"""BoLD Joint-26. Select an inference step on TRAIN, then replay all six on Val."""
import csv
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from scripts.bold.all.common import DATA, COUNTS, VAL, read, write, sha

SRC=Path('../multi-lane-main-bold-all-seed1/output/bold_all/seed1')
BASE=SRC/'visual/joint26'
RUN=BASE/'formal'
OUT=Path('output/bold_joint_step/seed1')
GRID=(0.,.0015,.003,.0045,.006,.009)
FOLDS=tuple(range(7))
LOCK=OUT/'selection.json'
NAMES=('mAP','cF1','oF1')


def setup():
    from multi_lane.track_a import runner
    runner.TASK_SIZES=(26,)
    from scripts.emotic import d9_full_train_oof_partition
    d9_full_train_oof_partition.FOLDS=7
    from scripts.bold import data
    data.BASE=BASE
    data.COUNTS=tuple(COUNTS['joint26'])
    data.VAL=tuple(VAL['joint26'])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    assert runner.task_indices(0)==tuple(range(26))
    OUT.mkdir(parents=True,exist_ok=True)


def bank(split):
    from scripts.bold.tune import teacher
    config=read(RUN/'branches/full/config.json')
    assert config['protocol']=='joint26' and config['seed']==1 and config['task_sizes']==[26]
    assert sha(DATA/'annotations'/f'{split}.jsonl')==config[split+'_sha256']
    return teacher(0,split)


def choose(scores):
    scores=np.asarray(scores)
    assert scores.ndim==2 and scores.shape[1]==6 and np.isfinite(scores).all()
    a=scores.mean(0)
    return 5 if a.max()-a[5]<=1.e-9 else int(np.argmax(a))


@torch.no_grad()
def predict(stage,heads,model,teacher,slot):
    from scripts.bold.fusion import corrected
    assert model.alpha==1.
    model.eval()
    values=[]
    for step in GRID:
        prepared=corrected(stage,model,heads,teacher,slot,step)
        z=model.forward_prepared(prepared)[0]
        if not step:
            raw=model.forward_prepared(model.prepare(stage))[0]
            torch.testing.assert_close(z,raw,rtol=1.e-7,atol=1.e-7)
        assert torch.isfinite(z).all()
        values.append(z.float().sigmoid().numpy())
    return np.stack(values)


def measure(scores,y):
    from scripts.bold.report import replay
    return np.asarray([replay(p,y.astype(bool)) for p in scores])


def one_fold(f,smoke=False):
    setup()
    from scripts.bold.tune import source,gate_proxy
    train=source('train')
    assert len(set(train.movies))==len(set(zip(train.movies,train.folds)))==105
    assert np.array_equal(np.unique(train.folds),FOLDS)
    prior=read(RUN/f'branches/fold{f}/config.json')
    assert prior['arm']==f'fold{f}' and prior['task_sizes']==[26]
    assert prior['train_sha256']==sha(DATA/'annotations/train.jsonl')
    teacher=bank('train')
    # Reuse the benchmark's OOF gate proxy. Held-out IDs have no role in
    # its PCA or supervised gate loss. Cached base models are not nested CV.
    held,heads,model,loss=gate_proxy(0,f,teacher,smoke)
    fit=train.people(0,f)[0]
    test=[i for i in train.people(0)[0] if train.folds[i]==f]
    assert not {train.movies[i] for i in fit}.intersection(train.movies[i] for i in test)
    np.testing.assert_array_equal(held.sample_ids,[train.sample_ids[i] for i in test])
    assert len(fit)+len(test)==8969
    y=held.targets.numpy().astype(bool)
    assert y.any(axis=1).all()
    scores=predict(held,heads,model,teacher,f)
    metrics=measure(scores,y)
    print('smoke' if smoke else 'fold',f,'n',len(y),'fit',len(fit),'loss',loss,
          'mAP',metrics[:,0].round(4).tolist(),flush=True)
    if smoke:
        return
    path=OUT/f'fold{f}.npz'
    np.savez_compressed(path,ids=held.sample_ids,targets=y,scores=scores,steps=GRID,metrics=metrics)
    torch.save(model.state_dict(),OUT/f'proxy_gate{f}.pt')
    return metrics


def select():
    setup()
    if LOCK.exists():
        raise RuntimeError('Selection already sealed. Do not rerun selection after Val.')
    with ProcessPoolExecutor(max_workers=7,mp_context=get_context('spawn')) as pool:
        scores=np.stack(list(pool.map(one_fold,FOLDS)))
    from scripts.bold.capture import source
    train=source('train')
    ids=[]
    hashes={}
    for f in FOLDS:
        path=OUT/f'fold{f}.npz'
        hashes[path.name]=sha(path)
        with np.load(path) as z:
            ids.extend(z['ids'].tolist())
            np.testing.assert_array_equal(z['steps'],GRID)
            np.testing.assert_array_equal(scores[f],measure(z['scores'],z['targets']))
    assert sorted(ids)==sorted(train.sample_ids[i] for i in train.people(0)[0])
    assert len(set(ids))==8969
    ap=scores[:,:,0]
    winner=choose(ap)
    leave=[choose(np.delete(ap,f,axis=0)) for f in FOLDS]
    with (OUT/'train_cv.csv').open('w') as stream:
        rows=csv.writer(stream)
        rows.writerow(['step',*NAMES,'wins_vs_F','selected',*[f'mAP_fold{f}' for f in FOLDS]])
        for i,step in enumerate(GRID):
            rows.writerow([step,*scores[:,i,:].mean(0),int((ap[:,i]>ap[:,5]).sum()),i==winner,*ap[:,i]])
    write(LOCK,dict(protocol='joint26',seed=1,split='train',n=8969,movies=105,steps=GRID,
         criterion='unweighted seven-fold mean mAP, tie within 1e-9 favors F, then grid order',
         proxy='seven fixed OOF base caches, PCA and gate refit on the other six folds',
         train_step=.003,gate_steps=100,gate_lr=.003,selected=GRID[winner],alpha=1.,
         teacher_temperature_multiplier=1.,leave_one_fold_out=[GRID[i] for i in leave],
         folds=hashes,table=sha(OUT/'train_cv.csv'),script=sha(__file__)))
    print('TRAIN locked',GRID[winner],sha(LOCK),flush=True)


def validation():
    setup()
    lock=read(LOCK)
    assert lock['script']==sha(__file__) and lock['table']==sha(OUT/'train_cv.csv')
    assert lock['steps']==list(GRID) and lock['split']=='train'
    for name,digest in lock['folds'].items():
        assert sha(OUT/name)==digest
    from scripts.bold import fusion
    from scripts.bold.all.metrics import stage
    val,heads=fusion.load('formal',0,'full','val')
    original=RUN/'fit/task0.pt'
    metadata=read(original.with_suffix('.json'))
    assert metadata['correction_step']==.003 and metadata['folds']==7 and metadata['history']['steps']==100
    assert sha(original)==metadata['sha256']
    model=fusion.gates.build(*(torch.from_numpy(h) for h in heads),1.)
    model.load_state_dict(torch.load(original,map_location='cpu',weights_only=True))
    scores=predict(val,heads,model,bank('val'),-1)
    y=val.targets.numpy().astype(bool)
    with np.load(RUN/'ours/task0.npz') as old:
        np.testing.assert_array_equal(old['ids'],val.sample_ids)
        np.testing.assert_array_equal(old['targets'],y)
        np.testing.assert_array_equal(old['scores'],scores[5])
    rows=[]
    for i,step in enumerate(GRID):
        metrics=stage('joint26',0,scores[i],val.sample_ids,y)
        rows.append(dict(name='ABCDEF'[i],step=step,selected=step==lock['selected'],**metrics))
    original_scores=read(SRC/'formal/joint26/ours/metrics.json')
    for group in ['cumulative','all_val']:
        for k in NAMES:
            assert abs(rows[5][group][k]-original_scores[group]['summary'][k])<1.e-8
    np.savez_compressed(OUT/'val_predictions.npz',steps=GRID,ids=val.sample_ids,scores=scores,targets=y)
    with (OUT/'validation.csv').open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['variant','step','train_selected','population','people',*NAMES])
        for row in rows:
            for g in ('cumulative','all_val'):
                writer.writerow([row['name'],row['step'],row['selected'],g,row[g]['samples'],*[row[g][k] for k in NAMES]])
            print(row['name'],row['cumulative'],flush=True)
    write(OUT/'results.json',dict(selection_sha=sha(LOCK),selected=lock['selected'],
          gate_sha=sha(original),reference_max_abs=0.,reference_sha=sha(RUN/'ours/task0.npz'),
          val_predictions_sha=sha(OUT/'val_predictions.npz'),validation=rows))


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='smoke':
        one_fold(0,True)
    elif cmd=='select':
        select()
    elif cmd=='validation':
        validation()
    else:
        raise ValueError(cmd)
