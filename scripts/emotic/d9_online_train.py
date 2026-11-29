"""A single CLIP-initialized eight-task trajectory with concurrent bounded fusion."""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import torch
from multi_lane.track_a.online_first import ParallelViews
from multi_lane.track_a.r1_crossvit import restore_rng, rng_state
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.runner import fit_calibration_indices, task_indices, set_seed, git_metadata
from scripts.emotic.d9_online_visits import Visits
from scripts.emotic.d9_sample_training import smoke_rows, image_key
from scripts.emotic.run_d9_relation_training import (branch_configs, make_model, optimizer_for_task,
    train_epoch, snapshot, restore, build_joint_source, input_paths, save_atomic, read_state)

REFERENCE=Path('../multi-lane-main-d9-protected-fixed-20261117/output/d9_protected_fixed/seed1_20261117/fixed')
OUT=Path('output/d9_online_first/seed1')


def compare_branches(state,reference):
    count=0
    for v,values in state['branches'].items():
        other=reference['branches'][v]
        if values.keys()!=other.keys():
            raise ValueError('Inconsistent branch structure')
        for key,x in values.items():
            if not torch.equal(x,other[key]):
                raise ValueError(f'Branch parity failed at task {state["task"]}/{v}/{key}')
            count+=1
    return count


def train(phase,placement,root,limit=None):
    smoke=phase=='smoke'
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    paths=input_paths()
    cfg=dict(seed=1,mode='fixed',protect_branches=True,online_first=True,placement=placement,smoke=smoke,
             epochs=2 if smoke else 30,tasks=2 if smoke else 8,batch_size=4 if smoke else 64,
             micro_batch_size=4 if smoke else 64,workers=2,precision='bf16',gate_lr=.02,
             clip_checkpoint=str(paths.clip_checkpoint),branches=branch_configs(paths))
    if (root/'config.json').exists() and read(root/'config.json')!=cfg:
        raise ValueError('Run configuration differs from existing artifacts')
    write(root/'config.json',cfg)
    source=build_joint_source(paths,'train')
    set_seed(1,True)
    model=make_model(cfg)
    if placement=='split':
        model.parallel_views=ParallelViews(model)
    latest=root/'recovery.pth'
    previous=set()
    for t in range(cfg['tasks']):
        classes=task_indices(t)
        indices,_=fit_calibration_indices(source,classes,0.)
        if smoke:
            indices=smoke_rows(source,indices)
        keys={image_key(source.sample_ids[i]) for i in indices}
        dest=root/'compact_checkpoints'/f'task{t}.pth'
        if dest.exists():
            state=read_state(dest,cfg,t)
            restore(model,state,t)
            restore_rng(state['rng'])
            previous.update(keys)
            continue
        model.activate_task(t)
        model.online_heads.requires_grad_(False)
        model.online_heads[t].requires_grad_(True)
        primary,adapters,opt,sched=optimizer_for_task(model,cfg,t)
        visits=Visits(model,source,indices,classes,previous,4)
        history=[]
        if latest.exists():
            state=read_state(latest,cfg)
            if state['task']==t:
                restore(model,state,t)
                opt.load_state_dict(state['optimizer'])
                sched.load_state_dict(state['scheduler'])
                history=state['history']
                visits.order=state['first_groups']
                for m,o in visits.opt.items():
                    o.load_state_dict(state['online_optimizers'][m])
                restore_rng(state['rng'])
            del state
        cache=None
        if os.environ.get('D9_GPU_PREFETCH')=='1' and len(history)<cfg['epochs']:
            if placement!='split':
                raise ValueError('Three-device prefetch requires split placement')
            from multi_lane.track_a.online_batch_cache import BatchCache
            from multi_lane.track_a.runner import LabelView
            cache=BatchCache(LabelView(source,indices,classes,include_sample_id=True),t,len(history)+1,
                             cfg['epochs'],cfg['seed'],cfg['batch_size'])
        for epoch in range(len(history)+1,cfg['epochs']+1):
            visits.start_epoch()
            row=train_epoch(model,source,indices,t,epoch,cfg,primary,adapters,opt,{},visits=visits,batch_cache=cache)
            row['online']=visits.report(epoch)
            if cache:
                row['cache']=dict(slots=cache.slots,peak_ready=cache.peak,ready=len(cache.ready),
                                  reserved_mib=[torch.cuda.memory_reserved(i)/2**20 for i in range(3)])
            history.append(row)
            sched.step()
            state=dict(config=cfg,task=t,history=history,rng=rng_state(),first_groups=visits.order,**snapshot(model))
            save_atomic(latest,dict(**state,optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                                    online_optimizers={m:o.state_dict() for m,o in visits.opt.items()}))
            write(root/'progress.json',row)
            print(t,epoch,'seconds',round(row['seconds'],2),'branch updates',row['updates'],row['online']['updates'],flush=True)
            if limit is not None:
                limit-=1
                if limit==0:
                    if cache:
                        cache.close()
                    visits.pool.shutdown()
                    return
        state=dict(config=cfg,task=t,history=history,rng=rng_state(),first_groups=visits.order,**snapshot(model))
        if cache:
            cache.close()
            del cache
            torch.cuda.empty_cache()
        if not smoke:
            expected=torch.load(REFERENCE/'compact_checkpoints'/f'task{t}.pth',map_location='cpu')
            state['exact_branch_tensors']=compare_branches(state,expected)
            if [r['updates'] for r in history]!=[r['updates'] for r in expected['history']]:
                raise ValueError('Branch update budget differs')
            del expected
        save_atomic(dest,state)
        write(root/'history'/f'task{t}.json',dict(epochs=history,images=len(keys),people=len(indices),
              first_groups=visits.order,prior_seen=sorted(keys & previous),exact_tensors=state.get('exact_branch_tensors')))
        previous.update(keys)
        visits.pool.shutdown()
        del visits,state
    write(root/'training_complete.json',dict(status='complete',tasks=cfg['tasks'],git=git_metadata(Path.cwd())))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('smoke','formal'))
    p.add_argument('--placement',choices=('single','split'),required=True)
    p.add_argument('--audit-epochs',type=int,choices=range(1,5))
    args=p.parse_args()
    root=OUT/(('smoke_'+args.placement) if args.phase=='smoke' else 'formal')
    if args.audit_epochs:
        root=OUT/'prefetch_audit'
    root.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    with (root/'.train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args.phase,args.placement,root,args.audit_epochs)
