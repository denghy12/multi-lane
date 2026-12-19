"""Paired check. No saved model, no new formal examples."""
from functools import partial
import time
import torch
from torch.utils.data import DataLoader
from scripts.emotic.d9_fair_train import stream,collate,train,set_seed
from scripts.emotic.d9_fair_pixels import fast_source
from scripts.emotic import d9_fair_gpu as gpu


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    source,_,_,(rows,_,_),cfg=stream('random',0,0)
    src=fast_source(source)
    rows=rows[:512]
    cfg['equal_updates']['tasks']['0']['examples']=557
    sets=[]
    for accelerated in (False,True):
        set_seed(1,tf32=True)
        model=train.make_model(cfg)
        model.activate_task(0)
        primary,adapters,optimizer,scheduler=train.optimizer_for_task(model,cfg,0)
        train.DataLoader=partial(DataLoader,collate_fn=collate)
        data=gpu.install(train,model,src,rows,collate) if accelerated else src
        if accelerated:
            assert isinstance(data,gpu.Augmented)
        for epoch in (1,2):
            row=train.train_epoch(model,data,rows,0,epoch,cfg,primary,adapters,optimizer,{})
            scheduler.step()
            print(accelerated,epoch,row['seconds'],row['mean_batch_losses'],flush=True)
        weights={k:v.detach().cpu().clone() for k,v in model.named_parameters() if v.requires_grad}
        assert weights
        sets.append((weights,row))
        del optimizer,model,primary,adapters,scheduler
        torch.cuda.empty_cache()
    (a,one),(b,two)=sets
    assert one['sampling']==two['sampling'] and one['mean_batch_losses']==two['mean_batch_losses']
    for k,v in a.items():
        torch.testing.assert_close(v,b[k],rtol=0,atol=0)
    print('Identical updates and parameters',len(a),flush=True)


if __name__=='__main__':
    main()
