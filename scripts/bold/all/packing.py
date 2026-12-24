"""Calibrate CCIM plus up to one secondary job on each of the three devices."""
import os
import subprocess
import sys
import time
from .common import ROOT,LOG,write,read

MAIN='emot_net_ccim_ft'
GPU={MAIN:'0,1,2','multi_lane':'0','emot_net_ft':'1','finetune':'2'}
SIDE=list(GPU)[1:]


def barrier(mode,name,t):
    folder=ROOT/mode/'ready'
    write(folder/f'{name}_{t}',dict(timestamp=time.time()))
    expected=list(GPU) if mode.endswith('shared') else ([MAIN] if name==MAIN else SIDE)
    start=time.monotonic()
    while not all((folder/f'{m}_{t}').exists() for m in expected):
        if time.monotonic()-start>180:
            raise TimeoutError('probe barrier')
        time.sleep(.1)


def trial(mode,methods):
    jobs={}
    for m in methods:
        with (LOG/f'{mode}_{m}.log').open('a') as log:
            jobs[m]=subprocess.Popen([sys.executable,'-u','-m','scripts.bold.all.baseline',m,'b6c5',mode],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU[m]),stdout=log,stderr=subprocess.STDOUT)
    codes={m:x.wait() for m,x in jobs.items()}
    if any(codes.values()):
        raise RuntimeError(codes)
    return {m:[read(ROOT/mode/'b6c5'/m/f'task{i}.json')['compute_seconds'] for i in range(2)] for m in methods}


def accept(solo,shared):
    for i in range(2):
        if shared[MAIN][i]>1.25*solo[MAIN][i]:
            return False
        for m in SIDE:
            if solo[m][i]/shared[m][i]+solo[MAIN][i]/shared[MAIN][i]<=1.1:
                return False
        if max(shared[m][i] for m in GPU)>=solo[MAIN][i]+max(solo[m][i] for m in SIDE):
            return False
    return True


def run():
    prefix='probe_'+str(int(time.time()))+'_'
    solo=trial(prefix+'solo',[MAIN])
    solo.update(trial(prefix+'solo',SIDE))
    shared=trial(prefix+'shared',list(GPU))
    report=dict(enabled=accept(solo,shared),solo=solo,shared=shared,trial=prefix)
    print(report,flush=True)
    write(LOG/'packing.json',report)


if __name__=='__main__':
    run()
