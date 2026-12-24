"""One independent schedule per process. Historical modules bind class sizes on import."""
import fcntl
import os
import sys
import numpy as np
import torch
from .common import SIZES, COUNTS, VAL, ROOT, OLD, ARMS, OURS, write, records


def run(p,mode,arm):
    assert p in OURS and mode in ('formal','smoke') and arm in ARMS+['teacher','fusion']
    from multi_lane.track_a import runner
    runner.TASK_SIZES=tuple(SIZES[p])
    assert sum((runner.task_indices(t) for t in range(len(SIZES[p]))),())==tuple(range(26))
    from scripts.emotic import d9_full_train_oof_partition as partition
    partition.FOLDS=7
    from scripts.bold import data, cache, train, teacher, capture, fusion
    data.COUNTS,data.VAL=tuple(COUNTS[p]),tuple(VAL[p])
    data.BASE=ROOT/'visual'/p
    cache.ROOT=OLD/'pixels'
    teacher.FEATURES=OLD/'frozen_clip'
    os.environ.update(BOLD_CACHE='1',BOLD_GRAPH='1',BOLD_PROTOCOL=p)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    n=len(SIZES[p])
    tasks=range(min(n,2) if mode=='smoke' else n)
    root=data.directory(mode)
    out=ROOT/mode/p/'ours'
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/(arm+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    marker=out/(arm+'.json')
    if marker.exists():
        return
    if arm in ARMS:
        branch=root/'branches'/arm
        branch.mkdir(exist_ok=True,parents=True)
        if not (branch/'training_complete.json').exists():
            train.run(mode,arm,branch)
        for t in tasks:
            capture.capture(mode,t,arm)
    elif arm=='teacher':
        for t in tasks:
            for fold in range(-1,7):
                teacher.fit((mode,t,fold))
            teacher.assemble(mode,t)
    else:
        from .metrics import stage,summary
        assert all((out/(a+'.json')).exists() for a in ARMS+['teacher'])
        scores,targets,stages=[],[],[]
        for t in tasks:
            fusion.fit(mode,t)
            fusion.predict(mode,t,inference_step=.009)
            with np.load(root/'ours'/f'task{t}.npz') as z:
                scores.append(z['scores'])
                targets.append(z['targets'])
                stages.append(stage(p,t,np.column_stack(scores),z['ids'],np.column_stack(targets)))
        result=summary(stages)
        result.update(seed=1,protocol=p,train_step=.003,inference_step=.009,learned_ratio=1.,source=str(root))
        print(p,mode,result['cumulative']['summary'],flush=True)
        write(out/'metrics.json',result)
    write(marker,dict(mode=mode,protocol=p,arm=arm,tasks=len(tasks),root=str(root)))


if __name__=='__main__':
    run(*sys.argv[1:])
