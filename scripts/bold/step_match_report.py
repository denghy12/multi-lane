"""Verify both populations and estimate paired movie sensitivity for the fixed 0.009 contrast."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .step_match import OUT,SRC,GRID,JOINT,SIZES,runs,read,write
from .all.common import records


def score(p,y):
    ap=[]
    for x,t in zip(p.T,y.T):
        positions=np.flatnonzero(t[np.argsort(x)[::-1]])+1
        ap.append((np.arange(1,len(positions)+1)/positions).sum()/(len(positions)+1.e-8))
    pred=p>.5
    hits=(pred & y).sum(0)
    denom=pred.sum(0)+y.sum(0)
    return 100*np.array([np.mean(ap),2*np.mean(hits/np.maximum(denom,1)),2*hits.sum()/max(1,denom.sum())])


def verify(p):
    rows=records('val')
    truth=np.array([[i in r['target_indices'] for i in range(26)] for r in rows])
    movies=np.array([r['movie_id'] for r in rows])
    with np.load(OUT/p/'predictions.npz') as z:
        np.testing.assert_array_equal(z['ids'],[r['sample_id'] for r in rows])
        np.testing.assert_array_equal(z['targets'],truth)
        np.testing.assert_array_equal(z['pairs'],[(GRID[i],GRID[j]) for i,j in runs(p)])
        scores=z['scores']
    data=read(OUT/p/'results.json')
    assert len(data)==len(scores)==len(runs(p))
    for r,values,pair in zip(data,scores,runs(p)):
        assert [r['train_step'],r['inference_step']]==[GRID[i] for i in pair]
        for pop in ['cumulative','all_val']:
            all_ap=[]
            for t,n in enumerate(np.cumsum(SIZES[p])):
                y=truth[:,:n]
                mask=y.any(1) if pop=='cumulative' else np.ones(len(y),dtype=bool)
                result=score(values[mask,:n],y[mask])
                all_ap.append(result[0])
                saved=r[pop]['stages'][t]
                assert mask.sum()==saved['samples']
                np.testing.assert_allclose(result,[saved[x] for x in ['mAP','cF1','oF1']],rtol=0,atol=1.e-8)
            assert abs(np.mean(all_ap)-r[pop]['summary']['average_mAP'])<1.e-8
    control=runs(p).index((2,5))
    matched=runs(p).index((5,5))
    old=read(SRC/f'formal/{p}/ours/metrics.json')
    for pop in ['cumulative','all_val']:
        for key in ['mAP','cF1','oF1','average_mAP']:
            assert abs(old[pop]['summary'][key]-data[control][pop]['summary'][key])<1.e-8
    valid=truth.any(1)
    assert valid.sum()==1122
    m=movies[valid]
    y=truth[valid]
    a,b=scores[[control,matched]][:,valid,:]
    groups=[np.flatnonzero(m==k) for k in np.unique(m)]
    assert len(groups)==15
    rng=np.random.default_rng(1)
    def diff(ids):
        return score(b[ids],y[ids])[0]-score(a[ids],y[ids])[0]
    bootstrap=np.array([diff(np.concatenate([groups[j] for j in rng.integers(15,size=15)])) for _ in range(1000)])
    leave=np.array([diff(m!=k) for k in np.unique(m)])
    np.savez_compressed(OUT/p/'movie_delta.npz',bootstrap=bootstrap,leave_one_out=leave,movies=np.unique(m))
    delta=score(b,y)-score(a,y)
    d_avg=data[matched]['cumulative']['summary']['average_mAP']-data[control]['cumulative']['summary']['average_mAP']
    return [p,*delta,d_avg if p!=JOINT else '',*np.percentile(bootstrap,[2.5,97.5]),int((leave>0).sum())]


def report(partial):
    protocols=[p for p in SIZES if (OUT/p/'results.json').exists()]
    assert protocols and (partial or len(protocols)==5)
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(verify,protocols))
    inc=[r for r in rows if r[0]!=JOINT]
    if len(inc)==4:
        boot=np.mean([np.load(OUT/r[0]/'movie_delta.npz')['bootstrap'] for r in inc],axis=0)
        leave=np.mean([np.load(OUT/r[0]/'movie_delta.npz')['leave_one_out'] for r in inc],axis=0)
        rows.append(['macro_incremental',*np.mean([r[1:5] for r in inc],axis=0),
                     *np.percentile(boot,[2.5,97.5]),int((leave>0).sum())])
    name='paired_partial.csv' if partial else 'paired.csv'
    with (OUT/name).open('w') as f:
        w=csv.writer(f)
        w.writerow(['protocol','delta_mAP','delta_cF1','delta_oF1','delta_avg_mAP','mAP_p2.5','mAP_p97.5','positive_LOO_of_15'])
        w.writerows(rows)
    print((OUT/name).read_text(),flush=True)


if __name__=='__main__':
    report('--partial' in sys.argv)
