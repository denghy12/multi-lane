"""Check ten-fold TRAIN grouping/sampling and exact real-batch prefetch parity."""
import gc
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.utils.data import DataLoader
from scripts.emotic import d9_tenfold_eight as experiment
from scripts.emotic import d9_full_train_oof_partition as first
from scripts.emotic import d9_full_train_oof_stage1 as first_train
from scripts.emotic import d9_full_train_oof_eight_partition as extended
from scripts.emotic import run_d9_relation_training as training
from scripts.emotic.d9_equal_update_sampler import EqualUpdateSampler
from scripts.emotic.d9_tenfold_prefetch import install
from scripts.emotic.run_r1_frozen_cross_view import input_paths
from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.runner import set_seed
from scripts.emotic.evaluate_d9_relation import write_json


def digest(value):
    h=hashlib.sha256()
    def visit(x):
        if torch.is_tensor(x):
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):h.update(str(k).encode());visit(x[k])
        elif isinstance(x,(list,tuple)):
            for v in x:visit(v)
        else:h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    experiment.configure(10)
    audit={}
    for mode in ('smoke','formal'):
        _,prior=experiment.paths(10,mode)
        first.run(SimpleNamespace(anchored=experiment.ANCHOR/mode,mode=mode,folds=10,out=prior))
        old=json.loads((prior/'folds.json').read_text())
        stages,_=extended.read_stages(experiment.SOURCE/mode,experiment.ANCHOR/mode,mode)
        assignment=extended.balanced_extension(stages,old)
        counts=[]
        for t,stage in enumerate(stages):
            owners=[assignment[x] for x in stage.image_ids[stage.inverse.numpy()]]
            sizes=[sum(v!=f for v in owners) for f in range(10)]
            assert all(0<n<len(owners) for n in sizes),(mode,t,sizes)
            counts.append(sizes)
            if mode=='formal':
                for n in sizes:
                    for epoch in range(1,31):
                        seed=1+t*10000
                        gen=torch.Generator().manual_seed(seed+epoch)
                        torch.empty((),dtype=torch.int64).random_(generator=gen)
                        sampler=EqualUpdateSampler(n,len(owners),64,gen,seed,epoch)
                        list(sampler)
                        assert sampler.audit['duplicate_within_batches']==0,(t,n,epoch)
        audit[mode]=dict(train_people_by_task_fold=counts,origins=len(assignment))
    # Two epochs of eight real batch64 updates. The second epoch actually runs
    # with the first epoch's reservation in place, checking steady-state parity.
    inputs=input_paths();source=build_joint_source(inputs,'train')
    _,prior=experiment.paths(10,'formal')
    indices,_,total=first_train.checked_partition(prior/'folds.json','formal',0,source)
    cfg=first_train.configuration(inputs,'formal',0,prior/'folds.json',total,2)
    cfg['equal_updates']['tasks']['0']['examples']=len(indices)
    # use a real 512-person cohort so train_epoch's seen-count assertion still applies.
    indices=indices[:512]
    cfg.pop('equal_updates')
    results=[]
    original_epoch = training.train_epoch
    for depth, reserve in ((0,0),(0,21900)):
        training.DataLoader=DataLoader
        training.train_epoch=original_epoch
        os.environ['D9_ALLOCATOR_RESERVE_MIB']=str(reserve)
        install(depth)
        set_seed(1,True)
        model=training.make_model(cfg);model.activate_task(0)
        primary,adapters,opt,sched=training.optimizer_for_task(model,cfg,0)
        rows=[]
        for epoch in (1,2):
            rows.append(training.train_epoch(model,source,indices,0,epoch,cfg,primary,adapters,opt,{}))
            sched.step()
        results.append(dict(depth=depth,reserve=reserve,weights=digest(training.snapshot(model)),optimizer=digest(opt.state_dict()),
                            losses=[r['mean_batch_losses'] for r in rows],seconds=[r['seconds'] for r in rows],
                            updates=sum(r['updates'] for r in rows)))
        del model,primary,adapters,opt,sched
        gc.collect();torch.cuda.empty_cache()
    for key in ('weights','optimizer','losses','updates'):
        assert results[0][key]==results[1][key],(key,results)
    audit['prefetch_parity']=results
    audit['status']='passed'
    write_json(experiment.ROOT/'preflight.json',audit)
    print(json.dumps(audit),flush=True)


if __name__=='__main__':main()
