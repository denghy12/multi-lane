"""Independent no-fusion-loss replay of the online smoke trajectory."""
import torch
from scripts.emotic.d9_online_train import (OUT,compare_branches,fit_calibration_indices,task_indices,
    build_joint_source,input_paths,optimizer_for_task,train_epoch,make_model,set_seed,smoke_rows,snapshot,read,write)


def verify():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root=OUT/'smoke_single'
    cfg=read(root/'config.json')
    source=build_joint_source(input_paths(),'train')
    set_seed(1,True)
    model=make_model(cfg)
    checks=[]
    for task in range(2):
        model.activate_task(task)
        primary,adapters,opt,sched=optimizer_for_task(model,cfg,task)
        indices,_=fit_calibration_indices(source,task_indices(task),0.)
        indices=smoke_rows(source,indices)
        for epoch in (1,2):
            train_epoch(model,source,indices,task,epoch,cfg,primary,adapters,opt,{})
            sched.step()
        saved=torch.load(root/'compact_checkpoints'/f'task{task}.pth',map_location='cpu')
        checks.append(compare_branches(dict(task=task,**snapshot(model)),saved))
    write(OUT/'no_gate_smoke_replay.json',dict(exact=True,branch_tensors=checks))
    print('No-gate smoke replay matched',checks,flush=True)


if __name__=='__main__':
    verify()
