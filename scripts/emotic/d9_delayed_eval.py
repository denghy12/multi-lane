"""Evaluate the four predeclared readouts on identical logits, sealing all Val stages before Test."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multi_lane.track_a.r1_crossvit_experiment import read, write, sha
from multi_lane.track_a.runner import config_task_sizes, compute_metrics, set_seed
from multi_lane.track_a.summary_logit_fusion import masked_weights
from scripts.emotic.d9_delayed_train import RULES, run_root
from scripts.emotic.d9_summary_readout import metrics, save_npz
from scripts.emotic.evaluate_d9_relation import stage_loader, collect, fixed_r1_logits, weighted_logits
from scripts.emotic.run_d9_relation_training import load_evaluation_model, build_joint_source, input_paths


def report(pred, y, owner):
    losses=F.binary_cross_entropy_with_logits(pred,y,reduction='none').mean(1)
    counts=torch.bincount(owner)
    return dict(**metrics(pred,y), bce=float(losses.mean()),
                image_bce=float((losses/counts[owner]).sum()/len(counts)))


def evaluate(root, split, task):
    cfg=read(root/'config.json')
    dest=root/split/f'task{task}.npz'
    ckpt=root/'compact_checkpoints'/f'task{task}.pth'
    identity=dict(task=task,split=split,model=sha(ckpt),config=sha(root/'config.json'),code=sha(__file__))
    if split=='test':
        seal=read(root/'val_seal.json')
        if seal['summary']!=sha(root/'val_summary.json') or seal['stages'][task]!=sha(root/'val'/f'task{task}.json'):
            raise ValueError('Validation changed since sealing')
        identity['val_seal']=sha(root/'val_seal.json')
    if dest.with_suffix('.json').exists():
        saved=read(dest.with_suffix('.json'))
        if saved['identity']!=identity or saved['predictions']!=sha(dest):
            raise ValueError('Existing predictions have different provenance')
        return
    set_seed(1,True)
    torch.set_num_threads(2)
    model=load_evaluation_model(root,task).eval()
    sizes=config_task_sizes(cfg)
    if tuple(model.task_sizes)!=sizes:
        raise ValueError('Restored model and evaluation schedule differ')
    loader=stage_loader(build_joint_source(input_paths(),split),task,cfg['smoke'],cfg['batch_size'],
                        cfg.get('observation_workers',2),sizes)
    ids,y,face,z,_,actual=collect(model,loader,torch.device('cuda'))
    if y.shape!=(len(ids),sum(sizes[:task+1])) or z.shape!=(*y.shape,3):
        raise ValueError('Prediction widths differ from the registered seen classes')
    if not cfg['smoke'] and task+1==len(sizes) and len(ids)!=dict(val=2397,test=5368)[split]:
        raise ValueError('Incomplete final EMOTIC population')
    names, inv=np.unique([p.rsplit('#person=',1)[0] for p in ids],return_inverse=True)
    owner=torch.from_numpy(inv)
    fixed=fixed_r1_logits(*z.unbind(-1),face)
    torch.testing.assert_close(fixed,actual,rtol=2e-6,atol=5e-6)
    predictions={'fixed':fixed}
    results={}
    params={}
    for method in ('initial',*RULES):
        weights=[]
        params[method]=[]
        for head in range(task+1):
            if method=='initial':
                score=torch.tensor([[1.,0.,0.]])
            else:
                with torch.no_grad():
                    score=model.online_heads[head][method](torch.empty(1,0,device='cuda'))[0].cpu()
                if score.tolist()[0]!=read(root/'history'/f'task{head}.json')['pair'][method]['scores']:
                    raise ValueError('Own task rule no longer matches its training state')
            params[method].append(score[0].tolist())
            weights.append(masked_weights(score.expand(len(y),3),face))
        predictions[method]=weighted_logits(z,torch.stack(weights,1),sizes[:task+1])
    for name,pred in predictions.items():
        if not torch.isfinite(pred).all():
            raise FloatingPointError('Non-finite evaluation')
        results[name]=report(pred,y,owner)
        if 'protocol' in cfg:
            row=compute_metrics(task,pred.sigmoid(),y,.5)
            np.testing.assert_allclose(row.mAP,results[name]['mAP'],rtol=0,atol=1e-8)
            results[name].update(cF1=row.cF1,oF1=row.oF1)
    save_npz(dest,person_ids=np.array(ids),image_ids=names,inverse=inv,reliable=face.numpy(),
             targets=y.numpy(),branch_logits=z.numpy(),**{k:v.numpy() for k,v in predictions.items()})
    write(dest.with_suffix('.json'),dict(identity=identity,metrics=results,scores=params,predictions=sha(dest)))
    print(split,task,{k:round(v['mAP'],4) for k,v in results.items()},flush=True)


def aggregate(root,split):
    cfg=read(root/'config.json')
    paths=[root/split/f'task{i}.json' for i in range(cfg['tasks'])]
    rows=[read(p) for p in paths]
    for t,(p,row) in enumerate(zip(paths,rows)):
        if (row['predictions']!=sha(p.with_suffix('.npz')) or
                row['identity']['model']!=sha(root/'compact_checkpoints'/f'task{t}.pth')):
            raise ValueError('Stage artifact changed')
    summary={}
    for name in rows[0]['metrics']:
        series=[r['metrics'][name] for r in rows]
        summary[name]=dict(final=series[-1]['mAP'],average=float(np.mean([m['mAP'] for m in series])),
                           stages=[m['mAP'] for m in series],final_image_bce=series[-1]['image_bce'],
                           average_image_bce=float(np.mean([m['image_bce'] for m in series])))
        if 'protocol' in cfg:
            summary[name].update(final_cF1=series[-1]['cF1'],final_oF1=series[-1]['oF1'])
    path=root/f'{split}_summary.json'
    write(path,summary)
    if split=='val':
        choice=max(RULES,key=lambda m:(summary[m]['average'],summary[m]['final']))
        write(root/'val_seal.json',dict(selected=choice,summary=sha(path),stages=[sha(p) for p in paths]))
    else:
        historical={'b5c3':[33.1770,40.2083], 'b10c4':[34.9875,38.9575], 'b4c2':[30.2225,37.7919]}
        write(root/'complete.json',dict(selected=read(root/'val_seal.json')['selected'],test=sha(path),
                                       val=sha(root/'val_seal.json'),historical=historical[cfg.get('protocol','b5c3')],margin=.05))
    print(split,summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',choices=('smoke','formal'))
    p.add_argument('split',choices=('val','test'))
    p.add_argument('--task',type=int)
    p.add_argument('--protocol',choices=('b5c3','b10c4','b4c2'),default='b5c3')
    a=p.parse_args()
    if a.task is None:
        aggregate(run_root(a.protocol,a.run),a.split)
    else:
        evaluate(run_root(a.protocol,a.run),a.split,a.task)
