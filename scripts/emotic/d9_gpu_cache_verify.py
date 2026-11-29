"""Check the same epoch on both trajectories, including all Adam and fusion states."""
import argparse
import json
from pathlib import Path
import torch
from scripts.emotic.d9_online_train import OUT


def exact(a,b,key):
    if isinstance(a,torch.Tensor):
        if a.dtype!=b.dtype or not torch.equal(a,b):
            raise ValueError('State differs at '+key)
        return 1
    if isinstance(a,dict):
        if a.keys()!=b.keys():
            raise ValueError('State keys differ at '+key)
        return sum(exact(a[k],b[k],f'{key}/{k}') for k in a)
    if isinstance(a,(tuple,list)):
        if len(a)!=len(b):
            raise ValueError('State length differs at '+key)
        return sum(exact(x,y,f'{key}/{i}') for i,(x,y) in enumerate(zip(a,b)))
    if a!=b:
        raise ValueError('State value differs at '+key)
    return 0


def verify(root):
    cached=torch.load(root/'recovery.pth',map_location='cpu')
    if 'cache' not in cached['history'][-1]:
        raise ValueError('The cache audit has not advanced')
    native=None
    for p in (root/'reference').glob('*.pth'):
        state=torch.load(p,map_location='cpu')
        if (state['task'],len(state['history']))==(cached['task'],len(cached['history'])):
            native=state
            break
    if native is None:
        raise ValueError('Matching original epoch not yet archived')
    keys=['branches','gates','online_heads','online_optimizers','optimizer','scheduler','first_groups']
    counts={k:exact(cached[k],native[k],k) for k in keys}
    timing=[]
    for row,ref in zip(cached['history'],native['history']):
        if 'cache' not in row:
            continue
        for k in ['task','epoch','updates','examples','skipped','fp32_retries','mean_batch_losses','online']:
            exact(row[k],ref[k],k)
        timing.append(dict(epoch=row['epoch'],native=ref['seconds'],cached=row['seconds'],**row['cache']))
    result=dict(exact_tensors=counts,timing=timing,task=cached['task'])
    (root/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    verify(OUT/'prefetch_audit')
