"""Evaluate the four predeclared readouts on identical logits, sealing all Val stages before Test."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multi_lane.track_a.r1_crossvit_experiment import read, write, sha
from multi_lane.track_a.runner import TASK_SIZES, set_seed
from multi_lane.track_a.summary_logit_fusion import masked_weights
from scripts.emotic.d9_delayed_train import JOINT_OUT, OUT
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
    loader=stage_loader(build_joint_source(input_paths(),split),task,cfg['smoke'],cfg['batch_size'],2)
    ids,y,face,z,_,actual=collect(model,loader,torch.device('cuda'))
    names, inv=np.unique([p.rsplit('#person=',1)[0] for p in ids],return_inverse=True)
    owner=torch.from_numpy(inv)
    fixed=fixed_r1_logits(*z.unbind(-1),face)
    torch.testing.assert_close(fixed,actual,rtol=2e-6,atol=5e-6)
    predictions={'fixed':fixed}
    results={}
    params={}
    for method in ('initial',*cfg['online_rules']):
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
        predictions[method]=weighted_logits(z,torch.stack(weights,1),TASK_SIZES[:task+1])
    for name,pred in predictions.items():
        if not torch.isfinite(pred).all():
            raise FloatingPointError('Non-finite evaluation')
        results[name]=report(pred,y,owner)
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
    path=root/f'{split}_summary.json'
    write(path,summary)
    if split=='val':
        choice = 'joint' if 'joint_from_epoch' in cfg else max(
            cfg['online_rules'], key=lambda m: (summary[m]['average'], summary[m]['final']))
        write(root/'val_seal.json',dict(selected=choice,summary=sha(path),stages=[sha(p) for p in paths]))
    else:
        write(root/'complete.json',dict(selected=read(root/'val_seal.json')['selected'],test=sha(path),
                                       val=sha(root/'val_seal.json'),historical=[33.1770,40.2083],margin=.05))
    print(split,summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',choices=('smoke','formal'))
    p.add_argument('split',choices=('val','test'))
    p.add_argument('--task',type=int)
    p.add_argument('--joint',action='store_true')
    a=p.parse_args()
    root=(JOINT_OUT if a.joint else OUT)/a.run
    if a.task is None:
        aggregate(root,a.split)
    else:
        evaluate(root,a.split,a.task)
