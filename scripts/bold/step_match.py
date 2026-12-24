"""Seed-1 gate-only ablation. No visual or teacher parameter updates."""
import csv
import time
import sys
from pathlib import Path
from .all.common import SIZES,COUNTS,VAL,OLD,LEARNED,DATA,read,write,sha

SRC=Path('../multi-lane-main-bold-all-seed1/output/bold_all/seed1')
PREV=Path('../multi-lane-main-bold-joint-step/output/bold_joint_step/seed1')
OUT=Path('output/bold_step_match/seed1')
LOG=Path('logs/bold_step_match/seed1')
JOINT='joint26'
GRID=(0.,.0015,.003,.0045,.006,.009)
BASE=2
LAST=5
LOCK=OUT/'joint_train_lock.json'


def runs(p):
    if p==JOINT:
        return [(BASE,i) for i in range(6)]+[(i,i) for i in range(6) if i!=BASE]
    return [(BASE,BASE),(BASE,LAST),(LAST,LAST)]


def setup(p):
    import torch
    from multi_lane.track_a import runner
    runner.TASK_SIZES=tuple(SIZES[p])
    from scripts.emotic import d9_full_train_oof_partition
    d9_full_train_oof_partition.FOLDS=7
    from scripts.bold import data
    data.COUNTS=tuple(COUNTS[p])
    data.VAL=tuple(VAL[p])
    data.BASE=OLD if p=='b5c3' else SRC/'visual'/p
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root=data.directory('formal')
    cfg=read(root/'branches/full/config.json')
    assert cfg['task_sizes']==SIZES[p] and cfg['seed']==1 and not cfg['smoke']
    assert cfg['train_sha256']==sha(DATA/'annotations/train.jsonl')
    return root


def proxy(f,i,smoke=False):
    import numpy as np
    import torch
    setup(JOINT)
    from . import tune,fusion
    dest=OUT/'proxy'/f'fold{f}_step{i}'
    if not smoke and dest.with_suffix('.json').exists():
        return
    teacher=tune.teacher(0,'train')
    held,heads,model,loss=tune.gate_proxy(0,f,teacher,smoke,train_step=GRID[i])
    data=tune.source('train')
    train=data.people(0,f)[0]
    assert not set(data.movies[k] for k in train)&set(data.movies[k] for k in range(len(data)) if data.folds[k]==f)
    assert len(train)+len(held.targets)==8969
    with torch.no_grad():
        part=fusion.corrected(held,model,heads,teacher,f,GRID[i])
        logits=model.forward_prepared(part)[0]
        if i==0:
            torch.testing.assert_close(logits,model.forward_prepared(model.prepare(held))[0],rtol=1e-7,atol=1e-7)
        assert torch.isfinite(logits).all()
        scores=logits.float().sigmoid().numpy()
    targets=held.targets.numpy().astype(bool)
    result=tune.replay(scores,targets)
    print('smoke' if smoke else 'proxy',f,i,loss,result,flush=True)
    if not smoke:
        fusion.save_atomic(dest.with_suffix('.pt'),model.state_dict())
        file=dest.with_suffix('.npz')
        np.savez_compressed(file,ids=held.sample_ids,scores=scores,targets=targets)
        write(dest.with_suffix('.json'),dict(step=GRID[i],fold=f,bce=loss,metrics=result,sha=sha(file)))


def select():
    import numpy as np
    from .report import replay
    if LOCK.exists():
        return
    previous=read(PREV/'selection.json')
    assert previous['steps']==list(GRID) and previous['train_step']==.003
    metrics=np.empty((7,6,3))
    ids=[]
    for f in range(7):
        old=PREV/f'fold{f}.npz'
        assert sha(old)==previous['folds'][old.name]
        with np.load(old) as z:
            names,y=z['ids'],z['targets']
            ids.extend(names.tolist())
            metrics[f,BASE]=replay(z['scores'][BASE],y)
        for i in range(6):
            if i==BASE:
                continue
            file=OUT/'proxy'/f'fold{f}_step{i}.npz'
            record=read(file.with_suffix('.json'))
            assert record['step']==GRID[i] and sha(file)==record['sha']
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],names)
                np.testing.assert_array_equal(z['targets'],y)
                metrics[f,i]=replay(z['scores'],y)
    assert len(ids)==len(set(ids))==8969 and np.isfinite(metrics).all()
    def best(a):
        means=a.mean(0)
        return BASE if means.max()-means[BASE]<=1.e-9 else int(means.argmax())
    ap=metrics[:,:,0]
    winner=best(ap)
    cv=OUT/'joint_train_cv.csv'
    with cv.open('w') as f:
        w=csv.writer(f)
        w.writerow(['matched_step','mAP','cF1','oF1','wins_vs_C','selected',*[f'fold{i}' for i in range(7)]])
        for i,s in enumerate(GRID):
            w.writerow([s,*metrics[:,i].mean(0),int((ap[:,i]>ap[:,BASE]).sum()),i==winner,*ap[:,i]])
    write(LOCK,dict(split='train',n=len(ids),grid=GRID,criterion='mean fold mAP, ties favor 0.003',
                    selected=GRID[winner],sha=sha(cv),omissions=[GRID[best(np.delete(ap,f,0))] for f in range(7)]))
    print('TRAIN LOCK',GRID[winner],sha(LOCK),flush=True)


def fit(p,t,i):
    setup(p)
    from . import fusion
    assert i!=BASE
    dest=OUT/p/f'step{i}'
    file=dest/f'fit/task{t}.pt'
    if not file.with_suffix('.json').exists():
        fusion.fit('formal',t,train_step=GRID[i],target_root=dest)
    meta=read(file.with_suffix('.json'))
    assert meta['sha256']==sha(file) and meta['correction_step']==GRID[i]
    assert meta['supervised']==COUNTS[p][t] and meta['history']['steps']==100


def evaluate(p):
    import torch
    import numpy as np
    root=setup(p)
    from . import fusion,tune
    from .all.metrics import stage,summary
    assert read(root/'branches/full/config.json')['val_sha256']==sha(DATA/'annotations/val.jsonl')
    if p==JOINT:
        assert read(LOCK)['sha']==sha(OUT/'joint_train_cv.csv')
    keys=runs(p)
    rows={k:[] for k in keys}
    ps={k:[] for k in keys}
    ys=[]
    dest=OUT/p
    for t in range(len(SIZES[p])):
        val,heads=fusion.load('formal',t,'full','val')
        bank=tune.teacher(t,'val')
        ys.append(val.targets.numpy().astype(bool))
        ids=val.sample_ids
        for i in sorted({k[0] for k in keys}):
            path=(root if i==BASE else dest/f'step{i}')/f'fit/task{t}.pt'
            meta=read(path.with_suffix('.json'))
            assert meta['correction_step']==GRID[i] and meta['sha256']==sha(path)
            assert meta['folds']==7 and meta['history']['steps']==100 and meta['seed']==1
            model=tune.build(heads)
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            model.eval()
            with torch.no_grad():
                for a,b in keys:
                    if i!=a:
                        continue
                    part=fusion.corrected(val,model,heads,bank,-1,GRID[b])
                    logits=model.forward_prepared(part)[0]
                    pred=logits.float().sigmoid().numpy()
                    ps[a,b].append(pred)
                    rows[a,b].append(stage(p,t,np.column_stack(ps[a,b]),ids,np.column_stack(ys)))
        with np.load(root/f'ours/task{t}.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['scores'],ps[BASE,BASE if p=='b5c3' else LAST][-1])
    if p=='b5c3':
        with np.load(LEARNED/'val_predictions.npz') as z:
            np.testing.assert_array_equal(z['scores'][z['variants'].tolist().index('correction')],np.column_stack(ps[BASE,LAST]))
    if p==JOINT:
        with np.load(PREV/'val_predictions.npz') as z:
            for i in range(6):
                np.testing.assert_array_equal(z['scores'][i],ps[BASE,i][0])
    data=[]
    for i,j in keys:
        entry=summary(rows[i,j])
        entry.update(train_step=GRID[i],inference_step=GRID[j])
        data.append(entry)
        print(p,GRID[i],GRID[j],entry['cumulative']['summary'],flush=True)
    np.savez_compressed(dest/'predictions.npz',ids=ids,targets=np.column_stack(ys),
                        scores=np.stack([np.column_stack(ps[k]) for k in keys]),pairs=np.asarray([[GRID[i],GRID[j]] for i,j in keys]))
    write(dest/'results.json',data)


def table():
    file=OUT/'summary.csv'
    temp=file.with_suffix('.tmp')
    with temp.open('w') as f:
        w=csv.writer(f)
        w.writerow(['protocol','train_step','inference_step','population','people','mAP','cF1','oF1','avg_mAP'])
        for p in SIZES:
            path=OUT/p/'results.json'
            if path.is_file():
                for v in read(path):
                    for group in ['cumulative','all_val']:
                        r=v[group]['summary']
                        w.writerow([p,v['train_step'],v['inference_step'],group,r['samples'],r['mAP'],r['cF1'],r['oF1'],
                                    r['average_mAP'] if p!=JOINT else ''])
    temp.replace(file)


def driver():
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    OUT.mkdir(parents=True,exist_ok=True)
    def job(args):
        tag='_'.join(str(x) for x in args)
        with (LOG/f'{tag}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.bold.step_match',*map(str,args)],stdout=log,stderr=subprocess.STDOUT,check=True)
        print(time.ctime(),'completed',tag,flush=True)
    def tasks(p):
        return [('fit',p,t,i) for t in range(len(SIZES[p])) for i in sorted({k[0] for k in runs(p)}-{BASE})]
    def finish(pool,p,futures):
        for future in futures:
            future.result()
        job(('evaluate',p))
        table()
    with ThreadPoolExecutor(24) as pool:
        ready=['b5c3','b10c4','b6c5']
        gates={p:[pool.submit(job,j) for j in tasks(p)] for p in ready}
        proxies=[pool.submit(job,('proxy',f,i)) for f in range(7) for i in (0,1,3,4,5)]
        for p in ready:
            finish(pool,p,gates[p])
        for proxy_job in proxies:
            proxy_job.result()
        job(('select',))
        finish(pool,JOINT,[pool.submit(job,j) for j in tasks(JOINT)])
        p='b8c6'
        print(time.ctime(),'waiting for original B8-C6',flush=True)
        write(OUT/'status.json',dict(state='waiting_original_b8c6',complete=ready+[JOINT]))
        while not (SRC/'formal/b8c6/ours/metrics.json').is_file():
            time.sleep(30)
        finish(pool,p,[pool.submit(job,j) for j in tasks(p)])
    write(OUT/'status.json',dict(state='complete',complete=list(SIZES)))


if __name__=='__main__':
    command,*args=sys.argv[1:]
    if command=='smoke':
        proxy(0,LAST,True)
    elif command=='proxy':
        proxy(*map(int,args))
    elif command=='fit':
        fit(args[0],*map(int,args[1:]))
    elif command=='evaluate':
        evaluate(args[0])
    elif command=='select':
        select()
    elif command=='run':
        driver()
    else:
        raise ValueError(command)
