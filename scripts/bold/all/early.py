"""Overlap read-only inference from sealed checkpoints with subsequent training."""
import fcntl
import os
import subprocess
import sys
import time
from .common import ROOT,LOG,SIZES,COUNTS,VAL,ARMS,read

LIMIT_MIB=2700


def eligible(p,arm):
    root=ROOT/'visual'/p/'formal'
    branch=root/'branches'/arm
    ck=branch/'compact_checkpoints'
    n=len(SIZES[p])
    # Leave two training stages of headroom before the original worker
    # scans captures. It checks both hashes and skips complete pairs.
    if (ck/f'task{n-2}.pth').exists() or (branch/'training_complete.json').exists():
        return []
    result=[]
    for t in range(n-2):
        path=ck/f'task{t}.pth'
        if path.is_file() and time.time()-path.stat().st_mtime>=15:
            splits=['train','val'] if arm=='full' else ['train']
            if not all((root/'capture'/arm/s/f'task{t}.json').is_file() for s in splits):
                result.append(t)
    return result


def slot(gpu):
    status=read(LOG/'status.json')
    current=[k for k,v in status['running'].items() if gpu in v['gpus']]
    if len(current)!=1 or not current[0].endswith(('/cocoer_ft','/benet_ft')):
        return False
    if time.time()-(LOG/'status.json').stat().st_mtime>45 or not status['resources_ok']:
        return False
    return status['used_mib'][str(gpu)]>14500


def extract(p,arm,t):
    import torch
    from multi_lane.track_a import runner
    runner.TASK_SIZES=tuple(SIZES[p])
    from scripts.emotic import d9_full_train_oof_partition as partition
    partition.FOLDS=7
    from scripts.bold import data,capture
    data.COUNTS,data.VAL=tuple(COUNTS[p]),tuple(VAL[p])
    data.BASE=ROOT/'visual'/p
    gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
    if t not in eligible(p,arm) or not slot(gpu):
        return
    free,total=torch.cuda.mem_get_info()
    if free//2**20<5000:
        raise RuntimeError('Insufficient headroom')
    torch.cuda.set_per_process_memory_fraction(LIMIT_MIB*2**20/total)
    torch.set_num_threads(2)
    runner.set_seed(1,True)
    torch.use_deterministic_algorithms(True)
    capture.capture('formal',t,arm)
    print(time.ctime(),'verified',p,arm,t,'peak reserved MiB',torch.cuda.max_memory_reserved()//2**20,flush=True)


def watch():
    gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert gpu in (6,7)
    lock=(LOG/f'early_{gpu}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    idle=0
    while slot(gpu):
        status=read(LOG/'status.json')
        work=[]
        for k in status['running']:
            fields=k.split('/')
            if len(fields)==3 and fields[1]=='ours' and fields[2] in ARMS:
                p,_,arm=fields
                if (gpu==6)==(arm=='full'):
                    work.extend((p,arm,t) for t in eligible(p,arm))
        if not work:
            idle+=1
            if idle>50:
                return
            time.sleep(15)
            continue
        idle=0
        p,arm,t=work[0]
        print(time.ctime(),'starting',gpu,p,arm,t,flush=True)
        subprocess.run([sys.executable,'-u','-m','scripts.bold.all.early',p,arm,str(t)],check=True)
        time.sleep(2)


if __name__=='__main__':
    if len(sys.argv)==1:
        watch()
    else:
        extract(sys.argv[1],sys.argv[2],int(sys.argv[3]))
