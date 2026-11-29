"""Evaluate the exact checkpoints produced by the single training run, without fitting."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from multi_lane.track_a.online_first import NAMES
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.r1_crossvit_experiment import read,write,single_thread_worker
from multi_lane.track_a.runner import set_seed, TASK_SIZES
from scripts.emotic.d9_online_train import OUT,REFERENCE
from scripts.emotic.d9_online_visits import read_groups
from scripts.emotic.d9_summary_readout import metrics,group_mean_scores,permutation,save_npz
from scripts.emotic.d9_task_patch_readout import mix_heads
from scripts.emotic.evaluate_d9_relation import stage_loader, collect, fixed_r1_logits
from scripts.emotic.d9_image_gate_extract import OriginalImages,pack_images,keep_images,group_key
from scripts.emotic.run_d9_relation_training import load_evaluation_model,build_joint_source,input_paths
from scripts.emotic.d9_a_eight_eval import require_digest


@torch.inference_mode()
def evaluate(root,split,t):
    cfg=read(root/'config.json')
    if split=='test':
        seal=read(root/'val_seal.json')
        require_digest(root/'val_summary.json',seal['summary'])
        require_digest(root/'val'/f'task{t}.json',seal['stages'][t])
        lock=read(root/'val'/f'task{t}.json')['means']
    else:
        lock={}
    ckpt=root/'compact_checkpoints'/f'task{t}.pth'
    dest=root/split/f'task{t}.npz'
    identity=dict(checkpoint=sha256_file(ckpt),code=sha256_file(Path(__file__)),split=split,task=t)
    if split=='test':
        identity['val_seal']=sha256_file(root/'val_seal.json')
    if dest.with_suffix('.json').exists():
        prev=read(dest.with_suffix('.json'))
        if prev['identity']!=identity:
            raise ValueError('Existing assessment has a different checkpoint/protocol')
        require_digest(dest,prev['predictions_sha256'])
        return
    set_seed(1,True)
    torch.set_num_threads(2)
    model=load_evaluation_model(root,t).eval()
    data=build_joint_source(input_paths(),split)
    loader=stage_loader(data,t,cfg['smoke'],cfg['batch_size'],2)
    ids,target,reliable,logits,_,actual=collect(model,loader,torch.device('cuda'))
    fixed=fixed_r1_logits(*logits.unbind(-1),reliable)
    torch.testing.assert_close(actual,fixed,rtol=2e-6,atol=5e-6)
    people=np.asarray(ids)
    if not cfg['smoke']:
        with np.load(REFERENCE/'evaluation'/split/f'task{t}.npz') as old:
            for k,value in [('sample_ids',people),('targets',target.numpy()),('reliable',reliable.numpy()),
                            ('branch_logits',logits.numpy()),('fixed_logits',fixed.numpy())]:
                np.testing.assert_array_equal(old[k],value)
    roster=OriginalImages(input_paths(),split,people,reliable.numpy(),False)
    loader=DataLoader(roster,batch_sampler=pack_images(map(len,roster.rows),64),num_workers=2,collate_fn=keep_images,
                      generator=torch.Generator().manual_seed(17),prefetch_factor=1,worker_init_fn=single_thread_worker)
    names,features,counts,rc=[],[],[],[]
    for groups in loader:
        values=read_groups(model,groups,True,64)
        for k,(_,mask,desc) in values.items():
            names.append(k)
            features.append(desc)
            counts.append(len(mask))
            rc.append(int(mask.sum()))
    if names!=roster.names:
        raise ValueError('Incomplete image coverage')
    features=torch.stack(features)
    ix={k:i for i,k in enumerate(names)}
    inverse=torch.tensor([ix[group_key(p,split)] for p in people])
    base=SimpleNamespace(ids=np.asarray(names),counts=np.asarray(counts),reliable_counts=np.asarray(rc),
                         targets=target,logits=logits,reliable=reliable,inverse=inverse)
    out=dict(fixed=fixed)
    arrays={}
    means={}
    for m in NAMES:
        sc=torch.stack([model.online_heads[h][m](features[:,h].cuda())[0].cpu() for h in range(t+1)],1)
        arrays['scores_'+m]=sc.numpy()
        out[m]=mix_heads(base,sc,'own')
        ms=[]
        for h in range(t+1):
            key=f'{m}/{h}'
            val,means[key]=group_mean_scores(sc[:,h],base,lock.get(key))
            ms.append(val)
        if m=='attention':
            out['attention_mean']=mix_heads(base,torch.stack(ms,1),'own')
    rng=np.random.default_rng(20261129)
    swapped=[]
    for i in range(20):
        donor=permutation(base,rng)
        x=features.clone()
        x[:,:,2:]=features[donor,:,2:]
        sc=torch.stack([model.online_heads[h]['attention'](x[:,h].cuda())[0].cpu() for h in range(t+1)],1)
        z=mix_heads(base,sc,'own')
        swapped.append(metrics(z,target)['mAP'])
        if i==0:
            out['attention_swap0']=z
    result={k:metrics(z,target) for k,z in out.items()}
    save_npz(dest,image_ids=base.ids,person_ids=people,targets=target.numpy(),reliable=reliable.numpy(),
             inverse=inverse.numpy(),**arrays,**{k:v.numpy() for k,v in out.items()})
    write(dest.with_suffix('.json'),dict(identity=identity,predictions_sha256=sha256_file(dest),metrics=result,
          means=means,images=len(names),people=len(people),attention_swap_mAP=swapped))
    print(split,t,{m:round(result[m]['mAP'],4) for m in ('fixed',*NAMES)},flush=True)


def aggregate(root,split):
    cfg=read(root/'config.json')
    paths=[root/split/f'task{t}.json' for t in range(cfg['tasks'])]
    rows=[read(p) for p in paths]
    for t,(p,r) in enumerate(zip(paths,rows)):
        require_digest(p.with_suffix('.npz'),r['predictions_sha256'])
        require_digest(root/'compact_checkpoints'/f'task{t}.pth',r['identity']['checkpoint'])
    series={m:[r['metrics'][m]['mAP'] for r in rows] for m in rows[0]['metrics']}
    series['attention_swap_mean']=[float(np.mean(r['attention_swap_mAP'])) for r in rows]
    summary={k:dict(final=v[-1],average=float(np.mean(v)),stages=v) for k,v in series.items()}
    file=root/f'{split}_summary.json'
    write(file,summary)
    if split=='val':
        selected=max(NAMES,key=lambda m:(summary[m]['average'],summary[m]['final']))
        write(root/'val_seal.json',dict(selected=selected,summary=sha256_file(file),stages=[sha256_file(p) for p in paths]))
    else:
        write(root/'complete.json',dict(test=sha256_file(file),val=sha256_file(root/'val_seal.json'),
              selected=read(root/'val_seal.json')['selected'],historical=[33.1770,40.2083],margin=.05,smoke=cfg['smoke']))
    print(split,summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=('val','test'))
    p.add_argument('--task',type=int)
    p.add_argument('--run',choices=('formal','smoke_single','smoke_split'),default='formal')
    args=p.parse_args()
    if args.task is None:
        aggregate(OUT/args.run,args.split)
    else:
        evaluate(OUT/args.run,args.split,args.task)
