"""Observe each complete original image before its first branch update in an epoch."""
from collections import defaultdict
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import hashlib

import numpy as np
import torch
from torch.nn import functional as F
from multi_lane.track_a.final_patch_fusion import VIEWS
from multi_lane.track_a.summary_logit_fusion import fused_logits
from scripts.emotic.d9_attention_capture import observe, summaries
from scripts.emotic.d9_image_gate_extract import OriginalImages, pack_images
from scripts.emotic.d9_sample_training import image_key
from scripts.emotic.run_r1_frozen_cross_view import input_paths


@torch.inference_mode()
def read_groups(model, groups, all_seen, budget):
    ids, full, person, face, flags=zip(*groups)
    sizes=list(map(len,flags))
    flags=torch.cat(flags)
    owner=torch.repeat_interleave(torch.arange(len(ids)),torch.tensor(sizes))
    full,person,face=torch.stack(full),torch.cat(person),torch.cat(face)
    logits, stats=[],[]
    heads=list(range(model.current_task_id+1)) if all_seen else [model.current_task_id]
    for start in range(0,len(flags),budget):
        rows=slice(start,start+budget)
        pix={'full':full[owner[rows]].cuda(),'person':person[rows].cuda(),'face':face[rows].cuda()}
        data={**pix,**{'evidence_'+k:v for k,v in pix.items()},'evidence_face_reliable':flags[rows].cuda()}
        reads={v:{} for v in VIEWS}
        with ExitStack() as stack, torch.autocast('cuda'):
            for v in VIEWS:
                b=model.branches[v]
                stack.enter_context(patch.object(b,'_lane_block',observe(b._lane_block,reads[v])))
            result=model(data,all_seen=all_seen)
        logits.append(torch.stack([result['branches'][v].float().cpu() for v in VIEWS],-1))
        maps=torch.stack([torch.stack([summaries(reads[v][h]).cpu() for v in VIEWS],1) for h in heads],1)
        stats.append(maps)
    logits=torch.cat(logits)
    stats=torch.cat(stats)
    out={}
    for key, z, a, mask in zip(ids,logits.split(sizes),stats.split(sizes),flags.split(sizes)):
        means=a.mean(0)
        means[:,2]=a[mask].mean(0)[:,2] if mask.any() else 0.
        meta=torch.tensor([len(mask)/(1+len(mask)),mask.float().mean().item()]).expand(len(heads),-1)
        out[key]=(z,mask,torch.cat((meta,means.flatten(1)),1))
    return out


class Visits:
    def __init__(self,model,source,indices,classes,previous,workers,prior_order=None):
        self.model=model
        self.classes=list(classes)
        self.previous=previous
        self.legal={str(source.sample_ids[i]):torch.tensor([int(c in source.targets[i]) for c in classes]).float()
                    for i in indices}
        population=np.asarray([source.sample_ids[i] for i in indices])
        self.data=OriginalImages(input_paths(),'train',population,np.asarray([source.face_reliable[i] for i in indices]),False)
        self.lookup={k:i for i,k in enumerate(self.data.names)}
        self.people=defaultdict(int)
        for p in self.legal:
            self.people[image_key(p)]+=1
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.rules=model.online_heads[model.current_task_id]
        self.opt={m:torch.optim.Adam(rule.parameters(),lr=.02) for m,rule in self.rules.items()}
        self.order=prior_order or []
        self.start_epoch()

    def start_epoch(self):
        self.seen=set()
        self.buffer={}
        self.position=0
        self.count=defaultdict(int)
        self.loss=defaultdict(float)

    def step(self,name,x,z,reliable,target,owner,weights):
        gate=self.rules[name]
        if name=='attention':
            gate.observe_features(x)
        scores,u=gate(x)
        pred=fused_logits(z,scores,owner,reliable)
        loss=(F.binary_cross_entropy_with_logits(pred,target,reduction='none').mean(1)*weights).sum()
        reg=sum(p.square().sum() for p in gate.parameters())/sum(p.numel() for p in gate.parameters())
        objective=loss+.001*reg+.01*u.square().mean()
        opt=self.opt[name]
        opt.zero_grad(set_to_none=True)
        objective.backward()
        if not torch.isfinite(objective) or any(not torch.isfinite(p.grad).all() for p in gate.parameters()):
            raise FloatingPointError('Invalid online gate gradient')
        opt.step()
        self.count[name]+=1
        self.loss[name]+=float(loss)

    def ordinary(self,ids,z,target,reliable):
        # In an epoch each image's supervised people sum to the same total weight.
        weights=z.new_tensor([1/self.people[image_key(k)] for k in ids])
        weights *= len(self.legal)/(len(ids)*len(self.people))
        n=len(ids)
        self.step('ordinary',z.new_empty((n,0)),z.detach(),reliable.cuda(),target.cuda(),torch.arange(n,device=z.device),weights)

    def update_images(self,keys,names):
        entries=[self.buffer.pop(k) for k in keys]
        xs,zs,rs,ys=zip(*entries)
        sizes=torch.tensor(list(map(len,ys)))
        owner=torch.repeat_interleave(torch.arange(len(keys)),sizes)
        tensors=[torch.stack(xs),torch.cat(zs),torch.cat(rs),torch.cat(ys),owner,1/(len(keys)*sizes[owner].float())]
        for name in names:
            self.step(name,*[v.cuda() for v in tensors])

    def before_batch(self,epoch,person_ids):
        if epoch>2:
            return
        keys=[]
        for p in person_ids:
            k=image_key(p)
            if k not in self.seen:
                self.seen.add(k)
                keys.append(k)
        if not keys:
            return
        rows=[self.lookup[k] for k in keys]
        self.model.eval()
        try:
            for group in pack_images([len(self.data.rows[i]) for i in rows],64):
                selected=[rows[i] for i in group]
                values=read_groups(self.model,list(self.pool.map(self.data.__getitem__,selected)),False,64)
                for i in selected:
                    k=self.data.names[i]
                    z,mask,x=values[k]
                    people=[self.data.sample_ids[r] for r in self.data.rows[i]]
                    keep=[j for j,p in enumerate(people) if p in self.legal]
                    if len(keep)!=self.people[k]:
                        raise ValueError('Incomplete legal person roster')
                    self.buffer[k]=(x[0],z[keep],mask[keep],torch.stack([self.legal[people[j]] for j in keep]))
        finally:
            self.model.train()
        if epoch==1:
            self.order.append(keys)
            self.update_images(keys,('first','attention'))
        else:
            # Observe at the first encounter of epoch 2; apply Adam in exactly epoch 1's groups/order.
            while self.position<len(self.order) and all(k in self.buffer for k in self.order[self.position]):
                self.update_images(self.order[self.position],('second',))
                self.position+=1

    def report(self,epoch):
        if epoch<=2:
            if self.seen!=set(self.lookup) or self.buffer:
                raise ValueError('Not every eligible original had one pre-update observation')
            if epoch==2 and self.position!=len(self.order):
                raise ValueError('First/second update grouping differs')
        return dict(updates=dict(self.count),mean_bce={m:v/self.count[m] for m,v in self.loss.items()},
                    images=len(self.seen),legal_people=len(self.legal),
                    images_seen_in_prior_tasks=len(self.previous & self.seen),
                    current_class_positives=torch.stack(list(self.legal.values())).sum(0).tolist(),
                    order_sha256=hashlib.sha256(repr(self.order).encode()).hexdigest())
