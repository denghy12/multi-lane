"""Paired image bootstrap. One draw across all heads, methods and prefixes."""
import csv
import multiprocessing as mp
from pathlib import Path

import numpy as np

from scripts.emotic.multilane_mv_eval import METHODS, OUT, load_seal, read, write, check, sha256_file

N_MAP = 400
N_RANK = 2000
_DATA = []
_GROUPS = 0


def blocks(keys):
    return np.array([k.rsplit('#person=',1)[0] for k in keys])


def draw(seed):
    chosen=np.random.default_rng(seed).integers(_GROUPS,size=_GROUPS)
    counts=np.bincount(chosen,minlength=_GROUPS)
    results=[]
    for owner,y,p in _DATA:
        idx=np.repeat(np.arange(len(y)),counts[owner])
        truth=y[idx].T
        order=np.argsort(np.ascontiguousarray(p[:,:,idx]),axis=-1)[:,:,::-1]
        hits=np.take_along_axis(truth[None,:,:],order,axis=-1)
        ap=(hits*hits.cumsum(-1)/np.arange(1,len(idx)+1)).sum(-1)/(truth.sum(-1)+1.e-8)
        results.append(ap.mean(-1)*100)
    return np.stack([results[-1],np.mean(results,axis=0)])


def summarize(split):
    global _GROUPS
    _DATA.clear()
    root=OUT/split
    with np.load(root/'task7.npz') as d:
        images=np.unique(blocks(d['ids']))
    _GROUPS=len(images)
    for t in range(8):
        with np.load(root/f'task{t}.npz') as d:
            source=blocks(d['ids'])
            owner=np.searchsorted(images,source)
            np.testing.assert_array_equal(images[owner],source)
            _DATA.append((owner,d['y'].astype(np.int32),np.stack([d[k].T for k in METHODS])))
    with mp.get_context('fork').Pool(8) as pool:
        draws=np.stack(pool.map(draw,np.random.SeedSequence(1).spawn(N_MAP)))
    with np.load(root/'ranks.npz') as d:
        assert list(d['methods'])==list(METHODS)
        a=d['scores']
    rng=np.random.default_rng(1)
    rank=np.stack([a[rng.integers(len(a),size=len(a))].mean(0) for _ in range(N_RANK)])
    data=read(root/'metrics.json')['summary']
    rows=[]
    for m in METHODS[:-1]:
        diffs={}
        for k,est in [('Last',draws[:,0]),('Avg',draws[:,1]),('Ranking',rank)]:
            lo,hi=np.quantile(est[:,-1]-est[:,METHODS.index(m)],[.025,.975])
            diffs[k]=dict(delta=data['ours'][k]-data[m][k],lo=float(lo),hi=float(hi))
        rows.append(dict(split=split,method=m,**diffs))
    print(split,rows,flush=True)
    return rows


if __name__=='__main__':
    load_seal()
    test=read(OUT/'test/test_audit.json')
    for name,digest in test['files'].items():
        check(OUT/'test'/name,digest)
    results=[]
    with (OUT/'summary.csv').open('w') as f, (OUT/'weights.csv').open('w') as g:
        w=csv.writer(f)
        w.writerow(['split','method','Last','Avg','Ranking'])
        v=csv.writer(g)
        v.writerow(['stage','scene','body','face'])
        for i,weight in enumerate(read(OUT/'val/metrics.json')['weights']):
            v.writerow([i+1,*weight])
        for s in ('val','test'):
            for name,r in read(OUT/s/'metrics.json')['summary'].items():
                w.writerow([s,name,r['Last'],r['Avg'],r['Ranking']])
    for s in ('val','test'):
        results.extend(summarize(s))
    write(OUT/'paired.json',dict(contrast='ours minus method',seed=1,map_draws=N_MAP,ranking_draws=N_RANK,rows=results))
    with (OUT/'paired.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['split','contrast','metric','delta','lo','hi'])
        for row in results:
            for k in ('Last','Avg','Ranking'):
                x=row[k]
                w.writerow([row['split'],'ours - '+row['method'],k,x['delta'],x['lo'],x['hi']])
    write(OUT/'complete.json',{str(p.relative_to(OUT)):sha256_file(p) for p in OUT.rglob('*')
                               if p.is_file() and p.name!='complete.json'})
