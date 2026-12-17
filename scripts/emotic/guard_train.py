"""Fit seven independent PCPS variants with one cache per immutable Full checkpoint."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from multi_lane.track_a.pcps_guard import ARMS, GuardBank, conditions, encode_cache, readout, tail
from scripts.emotic.guard_data import (CONFIG, ROOT, Source, checked, feature, init, load_branch,
    name, original_path, read, sha256_file, store, task_indices, train, weights, write_json)
from scripts.emotic.d9_direction_permutation import batch_map


@torch.no_grad()
def cache_images(net,source,names,t):
    # Do not retain an autograd graph or duplicate a scene for each person.
    loc=np.array([source.lookup[s] for s in names])
    out={}
    def load(i):
        return torch.from_numpy(source.memory[loc[i:i+64]]).pin_memory()
    with ThreadPoolExecutor(max_workers=1) as pool:
        job=pool.submit(load,0)
        for i in range(0,len(names),64):
            pixels=job.result()
            if i+64<len(names):
                job=pool.submit(load,i+64)
            batch=encode_cache(net,pixels.cuda(non_blocking=True),t)
            for k,v in batch.items():
                if k not in out:
                    out[k]=v.new_empty((len(names),*v.shape[1:]))
                out[k][i:i+len(v)]=v
    if not all(x.isfinite().all() for x in out.values()):
        raise ValueError('Nonfinite frozen feature cache')
    return out


def tensors(r):
    idx=torch.from_numpy(r['owners']).long().cuda()
    cond=conditions(torch.from_numpy(r['crops']).cuda(),torch.from_numpy(r['face']).cuda())
    return idx,cond


def schedule(rows, total, epoch):
    # Match the full training update budget in every fold. A cyclic extension
    # uses the same permutation so no short batch can repeat an individual.
    gen=torch.Generator().manual_seed(1+epoch)
    order=torch.randperm(len(rows),generator=gen)
    assert len(rows)>=64 and len(rows)<=total<2*len(rows)
    return torch.from_numpy(rows)[torch.cat((order,order[:total-len(rows)]))].cuda()


def validate_bounds(peak,impact):
    scales=torch.tensor([.01,.05,.1],device=peak.device)
    assert (peak[1:4]<=scales+3e-6).all() and (impact[4:]<=scales+3e-6).all()
    assert torch.isfinite(peak).all() and torch.isfinite(impact).all()


def optimize(net,bank,cache,r,idx,cond,use,t,f,smoke=False):
    assert not any(p.requires_grad for p in net.parameters())
    cols=list(task_indices(t))
    w,b=net.head.weight[cols],net.head.bias[cols]
    selected=r['rows'][use]
    # Only authorized in-fold labels are transferred to the optimizer.
    y=torch.from_numpy(r['targets'][use]).float().cuda()
    items=torch.from_numpy(selected).cuda()
    opt=torch.optim.Adam(bank.parameters(),lr=CONFIG['lr'],weight_decay=0.,foreach=True)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CONFIG['epochs'])
    hist=[]
    for e in range(1,2 if smoke else CONFIG['epochs']+1):
        start=time.monotonic()
        order=schedule(np.arange(len(selected)),len(r['rows']),e)
        if smoke:
            order=order[:192]
        accum=y.new_zeros(len(ARMS))
        peak=accum.clone()
        impact=accum.clone()
        for j in order.split(CONFIG['batch']):
            people=items[j]
            opt.zero_grad(set_to_none=True)
            z,ratio,effect=readout(net,bank,t,cache,idx[people],cond[people])
            logits=F.linear(z,w,b)
            loss=F.binary_cross_entropy_with_logits(logits,y[j][None].expand_as(logits),reduction='none').mean((1,2))
            loss.sum().backward()
            opt.step()
            accum.add_(loss.detach()*len(j))
            peak=torch.maximum(peak,ratio.amax((1,2)))
            impact=torch.maximum(impact,effect.amax((1,2)))
        assert accum.isfinite().all()
        validate_bounds(peak,impact)
        if smoke:
            for p in bank.parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0
            assert all(p.grad is None for p in net.parameters())
        row=dict(epoch=e,updates=(len(order)+63)//64,lr=opt.param_groups[0]['lr'],
                 seconds=round(time.monotonic()-start,3),loss=(accum/len(order)).tolist(),
                 max_query=peak.tolist(),max_read=impact.tolist())
        hist.append(row)
        decay.step()
        if e==1 or e%5==0:
            print(name(f),t+1,e,'BCE',np.round(row['loss'],5).tolist(),'sec',row['seconds'],
                  'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    return hist


@torch.no_grad()
def capture(net,bank,cache,r,idx,cond,t,f,source,deliver):
    split=source.split
    path=feature(split,t,f)
    ref=original_path(split,t,f)
    meta=checked(ref)
    with np.load(ref) as a:
        # Fold archives can include a cyclic seen control as well as the
        # held-out roster. Only take the actual holdout images for stacking.
        keep=np.ones(len(a['roster_ids']),bool)
        if f>=0:
            held=source.folds['folds'][f]['task_holdouts'][str(t)]['holdout_images']
            take=np.isin(a['image_ids'],held)
            assert sorted(a['image_ids'][take])==sorted(held)
            keep=np.repeat(take,a['counts'])
        ids=a['roster_ids'][keep]
        np.testing.assert_array_equal(ids,r['ids'][deliver])
        np.testing.assert_array_equal(a['roster_reliable'][keep],r['face'][deliver])
        native=(a['cls'][keep,0] if split=='train' else a['cls'][keep,t,0])
        if f>=0:
            np.testing.assert_array_equal(a['head_weight'][0],net.head.weight[list(task_indices(t))].cpu().numpy())
    base=torch.from_numpy(native).float().cuda()
    saved,ratio,effect,raw=[],[],[],[]
    people=torch.from_numpy(np.flatnonzero(deliver)).cuda()
    for i in range(0,len(people),128):
        rows=people[i:i+128]
        z,rel,diff=readout(net,bank,t,cache,idx[rows],cond[rows],base[i:i+len(rows)])
        saved.append(z)
        ratio.append(rel.mean(-1))
        effect.append(diff.mean(-1))
        raw.append(cache['native'][idx[rows]])
    change=torch.cat(ratio,1)
    impact=torch.cat(effect,1)
    delta=(torch.cat(raw)-base).abs()
    value=torch.cat(saved,1)
    assert torch.isfinite(value).all() and delta.mean()<.001, (delta.mean(),delta.max())
    validate_bounds(change.amax(1),impact.amax(1))
    record=checked(weights(t,f))
    part=dict(split=split,task=t,fold=f,archive=meta['sha256'],weights=record['sha256'],
              people=len(ids),native_mae=float(delta.mean()),native_max=float(delta.max()),
              condition=source.digest,arms=list(ARMS))
    store(path,part,ids=ids,scene=value.cpu().numpy(),query_ratio=change.cpu().numpy(),
          read_ratio=impact.cpu().numpy())
    print('captured',split,t,name(f),len(ids),'native drift',part['native_mae'],flush=True)


@torch.no_grad()
def seen_scores(net,bank,cache,r,idx,cond,t,use):
    people=torch.from_numpy(r['rows'][use]).cuda()
    cols=list(task_indices(t))
    scores=[]
    for j in people.split(128):
        z=readout(net,bank,t,cache,idx[j],cond[j])[0]
        z=torch.cat((cache['native'][idx[j]][None],z),0)
        scores.append(F.linear(z,net.head.weight[cols],net.head.bias[cols]))
    y=r['targets'][use]
    return dict(zip(['E',*ARMS],batch_map(torch.cat(scores,1).cpu().numpy(),y).tolist()))


def restore_bank(bank,t,f,digest):
    p=weights(t,f)
    meta=checked(p)
    assert meta['origin']==digest and meta['config']==sha256_file(ROOT/'config.json')
    bank.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    return bank.eval()


def run(source,t,f,net=None):
    split=source.split
    if split=='test':
        assert (ROOT/'validation_seal.json').exists()
    p=weights(t,f)
    net,digest=load_branch(t,f,net)
    bank=GuardBank(t).cuda()
    dest=feature(split,t,f)
    if dest.with_suffix('.json').exists():
        assert checked(dest)['weights']==checked(p)['sha256']
        restore_bank(bank,t,f,digest)
        return net
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    r=source.roster(t)
    idx,cond=tensors(r)
    cache=cache_images(net,source,r['names'],t)
    print('cached',t+1,name(f),split,len(r['names']),'scenes',round(time.monotonic()-start,1),'s',flush=True)
    if split=='train':
        use,deliver=source.membership(r,t,f)
        if p.with_suffix('.json').exists():
            restore_bank(bank,t,f,digest)
        else:
            hist=optimize(net,bank,cache,r,idx,cond,use,t,f)
            bank.eval()
            scores=seen_scores(net,bank,cache,r,idx,cond,t,use)
            p.parent.mkdir(parents=True,exist_ok=True)
            train.save_atomic(p,{k:v.detach().cpu() for k,v in bank.state_dict().items()})
            write_json(p.with_suffix('.json'),dict(sha256=sha256_file(p),origin=digest,
                       config=sha256_file(ROOT/'config.json'),condition=source.digest,
                       task=t,fold=f,epochs=hist,seen=scores,train_people=int(use.sum()),
                       training_seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))
    else:
        assert f==-1
        restore_bank(bank,t,f,digest)
        deliver=np.ones(len(r['ids']),bool)
    capture(net,bank,cache,r,idx,cond,t,f,source,deliver)
    return net


def smoke():
    s=Source('train')
    for t,f in [(0,-1),(1,0)]:
        r=s.roster(t)
        use,deliver=s.membership(r,t,f)
        net,_=load_branch(t,f)
        # Keep all people for the first 224 in-fold originals.
        available=np.unique(r['owners'][r['rows'][use]])[:224]
        use &= np.isin(r['owners'][r['rows']],available)
        idx,cond=tensors(r)
        mapping=torch.full((len(r['names']),),-1,dtype=torch.long,device='cuda')
        mapping[torch.from_numpy(available).cuda()]=torch.arange(len(available),device='cuda')
        idx=mapping[idx]
        r['rows']=r['rows'][use]
        r['targets']=r['targets'][use]
        use=np.ones(len(r['rows']),bool)
        assert (idx[torch.from_numpy(r['rows']).cuda()]>=0).all()
        cache=cache_images(net,s,r['names'][available],t)
        bank=GuardBank(t).cuda()
        person=torch.from_numpy(r['rows'][:16]).cuda()
        rows=idx[person]
        with torch.no_grad():
            z,ratio,effect=readout(net,bank,t,cache,rows,cond[person])
            torch.testing.assert_close(z,cache['native'][rows][None].expand_as(z),atol=2e-6,rtol=0.)
            assert ratio.max()==0 and effect.max()<1e-6
        optimize(net,bank,cache,r,idx,cond,use,t,f,True)
        with torch.no_grad():
            z,ratio,effect=readout(net,bank,t,cache,rows,cond[person])
            assert (ratio.mean((1,2))>0).all() and (effect.mean((1,2))>0).all()
            copy=GuardBank(t).cuda()
            copy.load_state_dict(bank.state_dict())
            torch.testing.assert_close(z,readout(net,copy,t,cache,rows,cond[person])[0],rtol=0.,atol=0.)
            # Recompute the nonzero query arm with all twelve original blocks.
            pixels=torch.from_numpy(np.stack([s.memory[s.lookup[r['names'][available[i]]]] for i in rows.tolist()])).cuda()
            state=net._initial_lane_tokens(len(rows),[t])
            with torch.autocast('cuda',dtype=torch.float16):
                x=net._visual_tokens(pixels)
                for i,block in enumerate(net.visual_encoder.transformer.resblocks):
                    if i==9:
                        break
                    state=net._lane_block(block,x,state,[t],i)
                    x=block(x.transpose(0,1)).transpose(0,1)
            q=block.ln_1(state)[0,:,1:].float()
            arm=bank.paths[0]
            delta=arm.up(arm.down(q).tanh()*F.gelu(arm.cond(cond[person]))[:,None])
            outputs=[]
            for off in (None,delta[None]):
                h=net._lane_block(block,x.float(),state.float(),[t],9,query_delta=off)
                for i in [10,11]:
                    with torch.autocast('cuda',dtype=torch.float16):
                        x0=net.visual_encoder.transformer.resblocks[9](x.transpose(0,1)).transpose(0,1) if i==10 else net.visual_encoder.transformer.resblocks[10](x0.transpose(0,1)).transpose(0,1)
                        raw={}
                        net._lane_block(net.visual_encoder.transformer.resblocks[i],x0,h,[t],i,pcps_probe=raw)
                    summary=raw['summary']
                    blk=net.visual_encoder.transformer.resblocks[i]
                    start=blk.ln_1(h)
                    att=net._prompt_attention(blk,torch.cat([start[:,:,:1],summary],2),[t],i)
                    h=h+torch.cat((att[:,:,:1],start[:,:,1:]),2)
                    h=h+blk.mlp(blk.ln_2(h))
                outputs.append(F.normalize(net.visual_encoder.ln_post(h[0,:,0])@net.visual_encoder.proj,dim=-1))
            torch.testing.assert_close(z[0]-cache['native'][rows],outputs[1]-outputs[0],atol=3e-4,rtol=.01)
        print('PASS guarded smoke',name(f),t,'zero / nonzero / gradients / restore',flush=True)


if __name__=='__main__':
    init()
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','val','test','smoke'])
    parser.add_argument('index',type=int,nargs='?',default=-1)
    args=parser.parse_args()
    if args.action=='smoke':
        smoke()
    elif args.action=='train':
        src=Source('train')
        model=None
        for task in range(8):
            model=run(src,task,args.index,model)
    else:
        run(Source(args.action),args.index,-1)
