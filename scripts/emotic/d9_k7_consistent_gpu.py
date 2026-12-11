"""One GPU per task: paired original-image BCE diagnostics on the sealed predictions."""
import argparse
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_k7_consistent_fit import output_root,FAMILIES,PRIOR
from scripts.emotic.evaluate_d9_relation import write_json


def await_summary(path, session):
    for _ in range(300):
        if path.is_file():
            return read(path)
        if subprocess.run(['tmux','has-session','-t','='+session],capture_output=True).returncode:
            if not path.is_file():
                raise RuntimeError(f'CPU evaluation ended before {path}')
        time.sleep(2)
    raise TimeoutError(path)


def run(task,family='hard_equal'):
    root=output_root(family)/'formal'
    out=output_root(family)/'gpu_audit'
    session='d9_k7_consistent_1211' if family=='hard_equal' else 'd9_k7_consistent_two'
    out.mkdir(parents=True,exist_ok=True)
    # Keep a contiguous reusable PyTorch allocator segment for this worker's lifetime.
    # The remaining 512 MiB covers driver workspace and non-allocator CUDA overhead.
    torch.empty(1,device='cuda')
    free,total=torch.cuda.mem_get_info()
    space=int(free)-512*1024**2
    if space>0:
        buf=torch.empty(space,dtype=torch.uint8,device='cuda')
        del buf
    props=dict(task=task,family=family,pid=os.getpid(),device=os.environ['CUDA_VISIBLE_DEVICES'],
               reserved_mib=torch.cuda.memory_reserved()//1024**2,total_mib=total//1024**2)
    write_json(out/f'gpu{task}_start.json',props)
    cols=list(task_indices(task))
    # Load and verify the soft-target baseline for this task's Validation reference.
    val_meta=read(PRIOR/'val_summary.json')
    require_digest(PRIOR/'val_predictions.npz',val_meta['prediction_sha256'])
    with np.load(PRIOR/'val_predictions.npz') as prior:
        q=torch.as_tensor(prior['teacher_prob'][:,cols],device='cuda')
        props['val_teacher_positive']=(q.float()>.30).sum(0).cpu().tolist()
    for split in ('val','test'):
        summary=await_summary(root/f'{split}_summary.json',session)
        path=root/f'{split}_predictions.npz'
        require_digest(path,summary['prediction_sha256'])
        if split=='test':
            require_digest(root/'validation_seal.json',summary['validation_seal_sha256'])
        with np.load(path) as data:
            keep=data['row_ids']>=0
            y=torch.as_tensor(data['targets26'][keep][:,cols],device='cuda',dtype=torch.float64)
            old=torch.as_tensor(data['old'][keep][:,cols],device='cuda',dtype=torch.float64)
            new=torch.as_tensor(data['new'][keep][:,cols],device='cuda',dtype=torch.float64)
            ids,owners,counts=np.unique(data['image_ids'][keep],return_inverse=True,return_counts=True)
        owner=torch.as_tensor(owners,device='cuda')
        bce=torch.nn.functional.binary_cross_entropy_with_logits
        change=bce(new,y,reduction='none')-bce(old,y,reduction='none')
        image_loss=torch.zeros((len(ids),len(cols)),device='cuda',dtype=torch.float64)
        image_loss.index_add_(0,owner,change)
        image_loss/=torch.as_tensor(counts,device='cuda')[:,None]
        generator=torch.Generator(device='cuda').manual_seed(1)
        draws=torch.randint(len(ids),(400,len(ids)),generator=generator,device='cuda')
        sample=image_loss[draws].mean(1)
        bounds=torch.quantile(sample,sample.new_tensor([.025,.975]),dim=0)
        props[split]=dict(people=len(y),images=len(ids),class_columns=cols,
                          image_bce_delta=image_loss.mean(0).cpu().tolist(),ci95=bounds.cpu().tolist())
    write_json(out/f'gpu{task}_result.json',props)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',type=int,choices=range(8))
    parser.add_argument('--family',choices=FAMILIES,default='hard_equal')
    args=parser.parse_args()
    run(args.task,args.family)
