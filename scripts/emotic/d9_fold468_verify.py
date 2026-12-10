"""Validate each K's whole-image partition and exact eight-task update budget."""
import json
from types import SimpleNamespace
import torch
from scripts.emotic import d9_fold468_eight as experiment
from scripts.emotic import d9_full_train_oof_partition as first
from scripts.emotic import d9_full_train_oof_eight_partition as extended
from scripts.emotic.d9_equal_update_sampler import EqualUpdateSampler
from scripts.emotic.d9_fold468_run import JOBS, COUNTS, command
from scripts.emotic.evaluate_d9_relation import write_json


def main():
    torch.set_num_threads(2)
    assert len(JOBS)==18 and len(set(JOBS))==18
    assert sorted(JOBS)==sorted((k,f) for k in COUNTS for f in range(k))
    assert [sum(i%8==gpu for i in range(18)) for gpu in range(8)]==[3,3,2,2,2,2,2,2]
    for k,f in JOBS:
        cmd=command('train','formal',k,fold=f)
        assert cmd[cmd.index('--k')+1]==str(k)
    audit={}
    for mode in ('smoke','formal'):
        stages,_=extended.read_stages(experiment.SOURCE/mode,experiment.ANCHOR/mode,mode)
        for k in COUNTS:
            experiment.configure(k)
            _,prior=experiment.paths(k,mode)
            first.run(SimpleNamespace(anchored=experiment.ANCHOR/mode,mode=mode,folds=k,out=prior))
            old=json.loads((prior/'folds.json').read_text())
            assignment=extended.balanced_extension(stages,old)
            counts=[];updates=0
            for t,stage in enumerate(stages):
                owners=[assignment[x] for x in stage.image_ids[stage.inverse.numpy()]]
                sizes=[sum(v!=f for v in owners) for f in range(k)]
                assert all(0<n<len(owners) for n in sizes),(mode,k,t,sizes)
                counts.append(sizes)
                if mode=='formal':
                    for n in sizes:
                        for epoch in range(1,31):
                            seed=1+t*10000
                            gen=torch.Generator().manual_seed(seed+epoch)
                            torch.empty((),dtype=torch.int64).random_(generator=gen)
                            sampler=EqualUpdateSampler(n,len(owners),64,gen,seed,epoch)
                            list(sampler)
                            assert sampler.audit['duplicate_within_batches']==0,(k,t,n,epoch)
                            updates+=len(sampler.audit['batch_sizes'])
            audit[f'{mode}_k{k}']=dict(train_people_by_task_fold=counts,origins=len(assignment),updates=updates)
    assert sum(audit[f'formal_k{k}']['updates'] for k in COUNTS)==251100
    write_json(experiment.ROOT/'preflight.json',dict(status='passed',partitions=audit,formal_epochs=4320,formal_updates=251100))
    print('PASSED: all K4/6/8 whole-image folds and 4320 formal epoch samplers',flush=True)


if __name__=='__main__':main()
