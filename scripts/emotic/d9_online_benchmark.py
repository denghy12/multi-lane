"""Time actual batch-64 updates and verify each trained branch before choosing placement."""
import argparse
import os
import time
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader
from multi_lane.track_a.online_first import ParallelViews
from multi_lane.track_a.runner import LabelView,fit_calibration_indices,task_indices,set_seed
from scripts.emotic.d9_online_train import compare_branches,OUT
from scripts.emotic.run_d9_relation_training import (branch_configs,build_joint_source,input_paths,make_model,
              optimizer_for_task,update_batch,snapshot,save_atomic)
from multi_lane.track_a.r1_crossvit_experiment import read,write,single_thread_worker


def run(place):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    paths=input_paths()
    cfg=dict(mode='fixed',seed=1,epochs=30,gate_lr=.02,protect_branches=True,micro_batch_size=64,
             clip_checkpoint=str(paths.clip_checkpoint),branches=branch_configs(paths),online_first=True)
    model=make_model(cfg)
    if place=='split':
        model.parallel_views=ParallelViews(model)
    model.activate_task(0)
    primary,adapters,opt,_=optimizer_for_task(model,cfg,0)
    cls=task_indices(0)
    src=build_joint_source(paths,'train')
    ix,_=fit_calibration_indices(src,cls,0.)
    set_seed(2,True)
    loader=DataLoader(LabelView(src,ix,cls),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(2),
                      num_workers=2,pin_memory=True,prefetch_factor=1,worker_init_fn=single_thread_worker)
    times=[]
    for i,batch in enumerate(loader):
        start=time.monotonic()
        update_batch(model,batch,cls,cfg,primary,adapters,opt,'bf16',{})
        for dev in range(torch.cuda.device_count()):
            torch.cuda.synchronize(dev)
        times.append(time.monotonic()-start)
        if i==7:
            break
    path=OUT/'benchmark'/place
    save_atomic(path.with_suffix('.pth'),dict(task=0,**snapshot(model)))
    write(path.with_suffix('.json'),dict(seconds=times,mean=sum(times[2:])/len(times[2:])))


def select():
    times={m:read(OUT/'benchmark'/(m+'.json'))['mean'] for m in ('single','split')}
    def load(path):
        return torch.load(path,map_location='cpu')
    exact=True
    try:
        compare_branches(load(OUT/'benchmark/split.pth'),load(OUT/'benchmark/single.pth'))
        for t in range(2):
            a,b=[load(OUT/('smoke_'+m)/'compact_checkpoints'/f'task{t}.pth') for m in ('single','split')]
            compare_branches(a,b)
            for k,v in a['online_heads'].items():
                torch.testing.assert_close(v,b['online_heads'][k],atol=0,rtol=0)
    except (ValueError,AssertionError) as exc:
        print('Parallel parity check:',exc,flush=True)
        exact=False
    place='split' if exact and times['split']<times['single'] else 'single'
    write(OUT/'placement.json',dict(placement=place,seconds_per_update=times,exact=exact))
    print(place,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('single','split','select'))
    args=p.parse_args()
    if args.mode=='select':
        select()
    else:
        run(args.mode)
