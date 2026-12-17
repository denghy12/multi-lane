"""Paired cluster intervals for the pre-specified seven-fold contrasts."""
import csv
import multiprocessing as mp
import numpy as np
import torch

from scripts.emotic.pcps_oof_eval import (BASE,SEAL,gd,groups,output,verify,PRIMARY,MIX,TASK_SIZES)
from scripts.emotic.pcps_eval import batch_map

ARMS = PRIMARY + ('TextOnly',) + tuple('Mix_'+k for k in MIX)
COMPARE = [('B','A'),('B','D'),('C','A'),('C','B'),('C','D'),('D','A'),
           ('E','Frozen_A'),('F','D_A'),('E','A'),('F','A'),('F','E'),
           ('G','G0'),('G10','G0'),('G','A'),('G10','A'),('G0','A'),
           ('Mix_D','TextOnly')] + [('Mix_'+k,v) for k in MIX[1:] for v in ('Mix_D','TextOnly')]
STEPS = np.cumsum(TASK_SIZES)
OUT = BASE/'analysis'
CHUNKS = 40
DRAWS = 25
DATA = {}


def metrics(a,y,rows):
    scores = []
    for n in STEPS:
        ix = rows[y[rows,:n].any(1)]
        scores.append(batch_map(a[:,ix,:n],y[ix,:n]))
    return np.stack([scores[-1],np.mean(scores,axis=0)])


def run(job):
    split,i = job
    clusters,y,a = DATA[split]
    rng = np.random.default_rng(81217+i)
    draws = []
    for _ in range(DRAWS):
        sample = rng.integers(len(clusters),size=len(clusters))
        rows = np.fromiter((j for i in sample for j in clusters[i]),dtype=np.int64)
        draws.append(metrics(a,y,rows))
    return np.stack(draws)


def main(*,base=BASE,lock_path=SEAL,out=OUT,check=verify,locate=output,arms=ARMS,compare=COMPARE):
    torch.set_num_threads(1)
    lock = gd.read(lock_path)
    out.mkdir(exist_ok=True,parents=True)
    point = {}
    for split in ('val','test'):
        parts = []
        summary = gd.read(base/split/'prefix8.json')['methods']
        for t in range(8):
            check(t)
            p = locate(split,t)
            gd.checked(p)
            with np.load(p) as z:
                if t==0:
                    y,ids,images = z['targets'],z['ids'],z['images']
                np.testing.assert_array_equal(ids,z['ids'])
                np.testing.assert_array_equal(y,z['targets'])
                parts.append(np.stack([z[k] for k in arms]))
        a = np.concatenate(parts,axis=2)
        DATA[split] = list(groups(images).values()),y,a
        point[split] = metrics(a,y,np.arange(len(y)))
        for i,k in enumerate(arms):
            np.testing.assert_allclose(point[split][:,i],[summary[k]['final_mAP'],
                            summary[k]['average_mAP']],rtol=0.,atol=1e-6)
        print(split,len(DATA[split][0]),'images',len(y),'people, matched mAP',flush=True)
    jobs = [(split,i) for i in range(CHUNKS) for split in ('test','val')]
    with mp.get_context('fork').Pool(40) as pool:
        results = pool.map(run,jobs,chunksize=1)
    data = []
    for split in ('val','test'):
        v = np.concatenate([r for job,r in zip(jobs,results) if job[0]==split])
        for k,ref in compare:
            i,j = arms.index(k),arms.index(ref)
            delta = v[:,:,i]-v[:,:,j]
            lower,upper = np.percentile(delta,[2.5,97.5],axis=0)
            diff = point[split][:,i]-point[split][:,j]
            data.append([split,k,ref,len(delta),*np.stack((diff,lower,upper),axis=-1).ravel()])
    with (out/'paired.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('split method control draws last last_lo last_hi avg avg_lo avg_hi'.split())
        writer.writerows(data)
    print('Intervals complete, validation choices',lock['new'],lock['direct'],lock['mixed'],flush=True)


if __name__=='__main__':
    main()
