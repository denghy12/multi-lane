"""Paired original-image bootstrap, binding each image across people and stages."""
import argparse
import multiprocessing as mp
import numpy as np
import torch
from multi_lane.track_a.runner import average_precision
from scripts.emotic.d9_attention_capture import OUT
from scripts.emotic.d9_attention_fit import SOURCES
from scripts.emotic.evaluate_d9_relation import write_json

METHODS=('fixed','common','metadata','attention','patch','mean_attention','attention_swap0')
STAGES=[]
IMAGE_COUNT=0


def replicate(seed):
    rng=np.random.default_rng(seed)
    count=np.bincount(rng.integers(IMAGE_COUNT,size=IMAGE_COUNT),minlength=IMAGE_COUNT)
    results=[]
    for owner,targets,predictions in STAGES:
        rows=np.repeat(np.arange(len(owner)),count[owner])
        y=targets[rows].T
        values=[np.mean([100*average_precision(p,t) for p,t in zip(z[rows].T,y)]) for z in predictions]
        results.append(values)
    return np.stack((results[-1],np.mean(results,0)))


def run(source,split):
    global IMAGE_COUNT
    torch.set_num_threads(2)
    datasets=[]
    all_images=set()
    for task in range(8):
        with np.load(OUT/source/split/f'task{task}.npz') as z:
            ids=z['image_ids'].tolist()
            datasets.append((ids,z['inverse'],z['targets'],[torch.from_numpy(z[m]).sigmoid().numpy() for m in METHODS]))
            all_images.update(ids)
    ind={k:i for i,k in enumerate(sorted(all_images))}
    IMAGE_COUNT=len(ind)
    for ids,inverse,y,preds in datasets:
        STAGES.append((np.array([ind[k] for k in ids])[inverse],y,preds))
    with mp.get_context('fork').Pool(12) as pool:
        samples=np.stack(pool.map(replicate,range(20261129,20261329)))
    comparisons={}
    for a,b in [('metadata','common'),('attention','common'),('attention','metadata'),('attention','mean_attention'),
                ('attention','attention_swap0'),('patch','common'),('patch','attention'),('attention','fixed'),('patch','fixed')]:
        diff=samples[:,:,METHODS.index(a)]-samples[:,:,METHODS.index(b)]
        ci=np.percentile(diff,[2.5,97.5],axis=0)
        comparisons[a+'_'+b]=dict(final=ci[:,0].tolist(), average=ci[:,1].tolist())
    write_json(OUT/source/f'{split}_intervals.json',dict(images=IMAGE_COUNT,replicates=len(samples),
               cluster='original image fixed across all people and stages',comparisons=comparisons))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',choices=SOURCES)
    p.add_argument('split',choices=('val','test'))
    args=p.parse_args()
    run(args.source,args.split)
