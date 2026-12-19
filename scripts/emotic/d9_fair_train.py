"""Train one fold for one task. Rebuild the split from the visible prefix only."""
import argparse
import ctypes
import fcntl
import functools
import json
import mmap
import os
from multiprocessing.reduction import DupFd
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from multi_lane.track_a.r1_crossvit import rng_state, restore_rng
from multi_lane.track_a.r1_crossvit_experiment import write
from multi_lane.track_a.runner import set_seed, task_indices
from scripts.emotic import run_d9_relation_training as train
from scripts.emotic.d9_fair_partition import (
    ROOT, BASE, MODES, stage1, population, digest, advance, stage, columns, read,
    build_joint_source, image_key, input_paths, write_identity, require_digest, sha)
from scripts.emotic.d9_full_train_oof_stage1 import configuration
from scripts.emotic.d9_equal_update_budget import check_epoch_budget


# 14 loaders x 2 workers x 6 float32 images x 64 people can exceed /dev/shm.
# Keep the standard two workers and RNG order. Use anonymous Linux RAM for large
# collated tensors and let the original DataLoader pin them in its parent.
def mapped(fd, shape, dtype):
    buf = mmap.mmap(fd, 0)
    return torch.from_numpy(np.ndarray(shape,dtype=dtype,buffer=buf))


def unpack(handle, shape, dtype):
    fd = handle.detach()
    try:
        return mapped(fd, shape, dtype)
    finally:
        os.close(fd)


class Pixels:
    def __init__(self, rows):
        self.shape = (len(rows), *rows[0].shape)
        self.dtype = rows[0].numpy().dtype
        fd = ctypes.CDLL(None, use_errno=True).memfd_create(b'emotic_batch', 1)
        if fd < 0:
            raise OSError(ctypes.get_errno(),'memfd_create')
        try:
            os.ftruncate(fd, int(np.prod(self.shape))*self.dtype.itemsize)
            torch.stack(rows, out=mapped(fd,self.shape,self.dtype))
            self.handle = DupFd(fd)
        finally:
            os.close(fd)

    def __reduce__(self):
        return unpack, (self.handle,self.shape,self.dtype)


def collate(rows):
    data, y = zip(*rows)
    return {k:(Pixels if data[0][k].ndim==3 else torch.stack)([d[k] for d in data])
            for k in data[0]}, torch.stack(y)


def stream(mode, fold, t):
    source = build_joint_source(input_paths(),'train')
    images = np.array([image_key(p) for p in source.sample_ids])
    plan = {}
    for u in range(t+1):
        y = columns(source.targets,u)
        current = stage(images,y)
        here = advance(mode,plan,current)
    proof = read(ROOT/'audit/pass.json')
    require_digest(Path(__file__).with_name('d9_fair_partition.py'), proof['partition_code'])
    # Prefix assignment is computed here, never loaded from the audit or a future task.
    import csv
    with (ROOT/'audit/future_mask.csv').open() as fp:
        record = next(r for r in csv.DictReader(fp) if r['method']==mode and int(r['through_task'])==t)
    assert digest(plan)==record['prefix_sha256']
    classes = list(task_indices(t))
    source.targets = [[classes[j] for j in np.flatnonzero(row)] for row in y]
    _,pop = population(source,current,here,fold,t)
    n = len(current.active)
    inputs = input_paths()
    config = dict(version=2,deterministic_algorithms=True,mode='sample_holdout',
                  image_split=mode,branches_only=True,protect_branches=True,seed=1,
                  epochs=30,tasks=8,batch_size=64,micro_batch_size=64,workers=2,precision='bf16',
                  smoke=False,clip_checkpoint=str(inputs.clip_checkpoint),
                  branches=train.branch_configs(inputs),clip_checkpoint_sha256=sha(inputs.clip_checkpoint),
                  fold=fold,task=t,prefix_sha256=digest(plan),
                  equal_updates=dict(mode='fold_complement_to_full_epoch_size',tasks={str(t):dict(
                      examples=n,updates=(n+63)//64,last_batch_size=(n-1)%64+1)}))
    assert config['clip_checkpoint_sha256']==proof['clip']
    return source, images, plan, pop, config


def run(mode, fold, task, smoke=False, adopt=False):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = ROOT/mode/'branches'/f'fold{fold}'
    source, images, plan, (rows,cohort,coverage), cfg = stream(mode,fold,task)
    config_path = root/f'configs/task{task}.json'
    path = root/f'compact_checkpoints/task{task}.pth'
    hist = root/f'history/task{task}.json'
    recovery = root/'epoch_recovery/latest.pth'
    done = root/f'done/task{task}.json'
    if not smoke:
        write_identity(config_path,cfg)
        write_identity(root/f'cohorts/task{task}.json',cohort)
        if done.exists():
            require_digest(path,read(done)['sha256'])
            return
    if adopt:
        assert mode=='online' and task==0 and not smoke
        old = BASE/f'branches/fold{fold}'
        ref = read(old/'config.json')
        expected=configuration(input_paths(),'formal',fold,BASE/'folds.json',5353,2)
        # The strict branch hardcoded 5 in this label. The original K7 run used c26cc1d.
        expected['image_split']='task0_7fold_whole_original'
        assert ref==expected
        assert ref['equal_updates']==cfg['equal_updates']
        assert all(ref[k]==cfg[k] for k in ('workers','deterministic_algorithms','mode','version'))
        roles = {n:('excluded' if n not in plan else 'fusion' if plan[n]==fold else 'branch')
                 for n in sorted(set(images))}
        meta = BASE/f'capture/fold{fold}/train.json'
        require_digest(meta,read(BASE/'validation_seal.json')['files'][str(meta.relative_to(BASE))])
        cfg['task0_source'] = dict(branch_files=read(meta)['identity']['branch_files'],
                                   source_folds_sha256=sha(BASE/'folds.json'))
        # Include the source seal in the repacked configuration only.
        stage1.adopt_task0(root,old,cfg,roles,cohort,coverage)
        write_identity(root/'adopted_config.json',cfg)
        state = train.read_state(path,cfg,0)
        original = train.read_state(old/'compact_checkpoints/task0.pth',ref,0)
        for name,weights in original['branches'].items():
            assert weights.keys()==state['branches'][name].keys()
            for k,w in weights.items():
                assert torch.equal(w,state['branches'][name][k])
        write_identity(done,dict(sha256=sha(path),reused=True,epochs=30))
        print('Task 0 exact reuse',fold,sha(path),flush=True)
        return
    assert torch.cuda.is_bf16_supported()
    set_seed(1,tf32=True)
    model=train.make_model(cfg)
    if task:
        prev=root/f'compact_checkpoints/task{task-1}.pth'
        require_digest(prev,read(root/f'done/task{task-1}.json')['sha256'])
        prev_cfg=read(root/('adopted_config.json' if task==1 and mode=='online'
                            else f'configs/task{task-1}.json'))
        state=train.read_state(prev,prev_cfg,task-1)
        assert len(state['history'])==30
        train.restore(model,state,task-1)
        restore_rng(state['rng'])
        del state
    model.activate_task(task)
    primary,adapters,optimizer,scheduler=train.optimizer_for_task(model,cfg,task)
    history=[]
    if not smoke and recovery.is_file():
        state=torch.load(recovery,map_location='cpu',weights_only=False)
        if state['task']==task:
            assert state['config']==cfg and state['coverage']==coverage
            history=state['history']
            train.restore(model,state,task)
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            restore_rng(state['rng'])
        else:
            assert state['task']==task-1
        del state
    from scripts.emotic.d9_fair_pixels import fast_source
    source=fast_source(source)
    train.DataLoader=functools.partial(DataLoader,collate_fn=collate)
    if not smoke and len(history)<28:
        from scripts.emotic.d9_fair_gpu import install
        fallback=root/f'direct_task{task}.flag'
        if not fallback.exists():
            source=install(train,model,source,rows,collate)
    if smoke:
        rows=rows[:128]
        cfg['equal_updates']['tasks'][str(task)]['examples']=128
        # Same transforms, worker RNG and sampler as a normal DataLoader.
        data=train.LabelView(source,rows[:12],task_indices(task))
        def batch(fn):
            return next(iter(DataLoader(data,batch_size=12,num_workers=2,collate_fn=fn,
                               worker_init_fn=train.single_thread_worker,
                               generator=torch.Generator().manual_seed(1))))
        a,b=batch(None),batch(collate)
        assert torch.equal(a[1],b[1]) and all(torch.equal(a[0][k],b[0][k]) for k in a[0])
    print('start',mode,fold,task,len(rows),len(history),flush=True)
    for e in range(len(history)+1,2 if smoke else 31):
        row=train.train_epoch(model,source,rows,task,e,cfg,primary,adapters,optimizer,{})
        check_epoch_budget(task,e,cfg,optimizer,scheduler,row)
        scheduler.step()
        history.append(row)
        progress={k:v for k,v in row.items() if k!='sampling'}
        progress['reserved_mib']=round(torch.cuda.memory_reserved()/2**20,1)
        progress['device_free_mib']=int(torch.cuda.mem_get_info()[0]//2**20)
        if progress['device_free_mib']<2400 or progress['reserved_mib']>10600:
            torch.cuda.empty_cache()
        print(json.dumps(progress),flush=True)
        if smoke:
            assert row['updates']==2 and row['skipped']==0
            return
        state=dict(config=cfg,task=task,coverage=coverage,history=history,rng=rng_state(),
                   **train.snapshot(model))
        train.save_atomic(recovery,dict(**state,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()))
        write(root/'progress.json',progress)
    write_identity(hist,dict(coverage=coverage,epochs=history))
    train.save_atomic(path,dict(config=cfg,task=task,coverage=coverage,history=history,rng=rng_state(),
                                **train.snapshot(model)))
    write_identity(done,dict(sha256=sha(path),reused=False,epochs=len(history)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=MODES)
    parser.add_argument('fold',type=int,choices=range(7))
    parser.add_argument('task',type=int,choices=range(8))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--adopt',action='store_true')
    args=parser.parse_args()
    root=ROOT/args.mode/'branches'/f'fold{args.fold}'
    root.mkdir(parents=True,exist_ok=True)
    with (root/'train.lock').open('a') as lock:
        # A manually resumed fold and the queue can meet at the same stage.
        # Serialize them and recheck the sealed checkpoint before touching CUDA.
        fcntl.flock(lock,fcntl.LOCK_EX)
        marker=root/f'done/task{args.task}.json'
        if marker.exists() and not (args.adopt or args.smoke):
            require_digest(root/f'compact_checkpoints/task{args.task}.pth',read(marker)['sha256'])
            raise SystemExit(0)
        try:
            run(**vars(args))
        except torch.cuda.OutOfMemoryError:
            (root/f'direct_task{args.task}.flag').touch()
            import traceback
            traceback.print_exc()
            raise SystemExit(75)
