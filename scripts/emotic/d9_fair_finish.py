"""Run fold extraction and fitting as stages finish, seal both policies before Test."""
import os
import sys
import time
import subprocess
from pathlib import Path
from scripts.emotic.d9_fair_queue import ROOT,LOG,CHAINS,log,cards


def launch(action,m,t,f,gpu=''):
    name=f'{action}_{m}_{t}_{f}'
    args=[sys.executable,'-u','-m','scripts.emotic.d9_fair_fusion',action,m,str(t),str(f)]
    with (LOG/f'{name}.log').open('a') as out:
        process=subprocess.Popen(args,stdout=out,stderr=subprocess.STDOUT,
                                 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)))
    log('start',name,gpu,process.pid)
    return process,gpu


def main():
    jobs,errors,backoff={},{},{}
    while True:
        for key,(proc,gpu) in list(jobs.items()):
            rc=proc.poll()
            if rc is None:
                continue
            log('done',key,gpu,rc)
            del jobs[key]
            if rc:
                errors[key]=errors.get(key,0)+1
                if errors[key]>=4:
                    raise RuntimeError(f'Failed stage {key}')
                backoff[key]=time.time()+60
        ready=[]
        fits=0
        for t in range(8):
            for m in ('online','random'):
                base=ROOT/m
                if (base/f'G/formal/fit/task{t}.ok').is_file():
                    fits+=1
                    continue
                complete=True
                for f in range(7):
                    if (base/f'capture/fold{f}/train/task{t}.json').is_file():
                        continue
                    complete=False
                    k=('capture',m,t,f)
                    if (base/f'branches/fold{f}/done/task{t}.json').is_file() and k not in jobs and time.time()>backoff.get(k,0):
                        ready.append(k)
                k=('fit',m,t,0)
                if (complete and (base/f'G/teacher/task{t}.ok').exists() and k not in jobs
                        and time.time()>backoff.get(k,0) and sum(j[0]=='fit' for j in jobs)<4):
                    jobs[k]=launch(*k)
        if fits==16 and not jobs:
            break
        if ready:
            in_use={gpu for _,gpu in jobs.values() if gpu!=''}
            for g,mem,util in sorted(cards(),key=lambda r:(-r[1],r[2])):
                if len(in_use)>=3 or not ready:
                    break
                if mem<9000 or g in in_use:
                    continue
                k=ready.pop(0)
                jobs[k]=launch(*k,g)
                in_use.add(g)
        time.sleep(10)
    for split in ('val','test'):
        subprocess.run([sys.executable,'-u','-m','scripts.emotic.d9_fair_eval',split],
                       check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    log('complete',ROOT/'test_table.tsv')


if __name__=='__main__':
    main()
