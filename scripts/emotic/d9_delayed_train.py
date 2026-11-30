"""Train one full-TRAIN trajectory with matched pre- and post-exposure fusion supervision."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from multi_lane.track_a.online_batch_cache import BatchCache
from multi_lane.track_a.online_first import ParallelViews
from multi_lane.track_a.paired_transforms import move_model_inputs
from multi_lane.track_a.r1_crossvit import rng_state, restore_rng
from multi_lane.track_a.r1_crossvit_experiment import read, write, single_thread_worker
from multi_lane.track_a.runner import LabelView, fit_calibration_indices, git_metadata, set_seed, task_indices
from multi_lane.track_a.summary_logit_fusion import masked_weights
from scripts.emotic.d9_delayed_schedule import DelayedSchedule, ranked
from scripts.emotic.d9_sample_training import image_key, fusion_source
from scripts.emotic.run_d9_relation_training import (
    branch_configs, build_joint_source, input_paths, make_model, optimizer_for_task,
    read_state, restore, save_atomic, snapshot, train_epoch,
)

OUT = Path('output/d9_delayed_pair/seed1')
JOINT_OUT = Path('output/d9_delayed_joint/seed1')
RULES = ('before', 'after')


def digest(values):
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


@torch.no_grad()
def observe(model, data, cfg):
    """Only read current-head TRAIN logits, with identical deterministic crops for both visits."""
    loader = DataLoader(data, batch_size=cfg['batch_size'], num_workers=2, shuffle=False,
                        worker_init_fn=single_thread_worker, generator=torch.Generator().manual_seed(17))
    model.eval()
    logits, labels, flags, ids = [], [], [], []
    for images, target, people in loader:
        with torch.autocast('cuda'):
            out = model(move_model_inputs(images, torch.device('cuda')), all_seen=False)
        logits.append(torch.stack([out['branches'][v].float() for v in ('full','person','face')], -1))
        labels.append(target)
        flags.append(images['evidence_face_reliable'])
        ids.extend(people)
    return torch.cat(logits), torch.cat(labels).cuda(), torch.cat(flags).cuda(), ids


def teach(rule, data, cfg, task, opt=None):
    z, y, face, ids = data
    keys = sorted({image_key(p) for p in ids})
    lookup = {k:i for i,k in enumerate(keys)}
    owners = torch.tensor([lookup[image_key(p)] for p in ids], device='cuda')
    rows = [[] for _ in keys]
    for i, owner in enumerate(owners.tolist()):
        rows[owner].append(i)
    counts = torch.tensor([len(group) for group in rows], device=z.device)
    # The supervised quantity is mean BCE per original image, averaging its eligible people and classes.
    def loss(scores, people, group_count):
        w = masked_weights(scores.expand(len(people),3), face[people])
        pred = (z[people]*w[:,None,:]).sum(-1)
        bce = F.binary_cross_entropy_with_logits(pred, y[people], reduction='none').mean(1)
        return (bce / counts[owners[people]]).sum() / group_count
    zero = torch.tensor([[1.,0.,0.]],device='cuda',requires_grad=True)
    objective = loss(zero, torch.arange(len(ids),device='cuda'), len(keys))
    gradient, = torch.autograd.grad(objective, zero)
    generator = torch.Generator().manual_seed(7031+task)
    if opt is None:
        opt = torch.optim.Adam(rule.parameters(), lr=cfg['gate_lr'])
    order = []
    groups = []
    for _ in range(cfg['gate_steps']):
        if not order:
            order = torch.randperm(len(keys),generator=generator).tolist()
        batch, order = order[:32], order[32:]
        groups.append(batch)
        people = torch.tensor([i for j in batch for i in rows[j]],device='cuda')
        scores,_ = rule(z.new_empty((1,0)))
        obj = loss(scores,people,len(batch)) + .001*rule.bias.square().mean()
        opt.zero_grad(set_to_none=True)
        obj.backward()
        if not torch.isfinite(rule.bias.grad).all():
            raise FloatingPointError('Invalid fusion gradient')
        opt.step()
    final,_ = rule(z.new_empty((1,0)))
    return dict(scores=final[0].detach().tolist(), images=len(keys), people=len(ids), steps=len(groups),
                init_image_bce=float(objective.detach()), derivative=gradient[0,1:].tolist(),
                final_image_bce=float(loss(final,torch.arange(len(ids),device='cuda'),len(keys)).detach()),
                cohort=digest([ids,y.tolist(),face.tolist()]), batches=digest(groups))


def train(root, smoke, joint=False, placement="split"):
    paths = input_paths()
    cfg = dict(seed=1, mode='fixed', protect_branches=True, online_first=True, online_rules=list(RULES),
               smoke=smoke, epochs=3 if smoke else 30, warm=1 if smoke else 5, tasks=2 if smoke else 8,
               batch_size=4 if smoke else 64, micro_batch_size=4 if smoke else 64, workers=2,
               gate_steps=4 if smoke else 300, gate_lr=.02, precision='bf16', placement=placement,
               clip_checkpoint=str(paths.clip_checkpoint), branches=branch_configs(paths))
    if joint:
        cfg.update(online_rules=['before', 'joint'], joint_from_epoch=cfg['warm']+2,
                   joint_bce_weight=1., joint_bce_reduction='person_class_mean')
    if (root/'config.json').exists() and read(root/'config.json')!=cfg:
        raise ValueError('Run configuration differs')
    write(root/'config.json',cfg)
    set_seed(1,True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model=make_model(cfg)
    if placement == "split":
        model.parallel_views=ParallelViews(model)
    source=build_joint_source(paths,'train')
    deterministic=fusion_source(source)
    previous=set()
    recovery=root/'recovery.pth'
    for t in range(cfg['tasks']):
        classes=task_indices(t)
        indices,_=fit_calibration_indices(source,classes,0.)
        if smoke:
            subset=set(ranked({image_key(source.sample_ids[i]) for i in indices},f'smoke/{t}')[:12])
            indices=[i for i in indices if image_key(source.sample_ids[i]) in subset]
        people=[str(source.sample_ids[i]) for i in indices]
        keys=[image_key(p) for p in people]
        schedule=DelayedSchedule(keys,previous,t,cfg['warm'],cfg['seed'])
        cohort=dict(selected=schedule.images, people=[people[j] for j in schedule.positions],
                    eligible_images=len(set(keys)), previous_images=sorted(set(keys)&previous),
                    selected_previous=sorted(set(schedule.images)&previous))
        write(root/'cohorts'/f'task{t}.json',cohort)
        dest=root/'compact_checkpoints'/f'task{t}.pth'
        if dest.exists():
            state=read_state(dest,cfg,t)
            restore(model,state,t)
            restore_rng(state['rng'])
            previous.update(keys)
            continue
        model.activate_task(t)
        model.online_heads.requires_grad_(False)
        model.online_heads[t].requires_grad_(True)
        primary,adapters,opt,sched=optimizer_for_task(model,cfg,t)
        joint_rule = model.online_heads[t]['joint'] if joint else None
        joint_opt = torch.optim.Adam(joint_rule.parameters(), lr=cfg['gate_lr']) if joint else None
        history=[]
        pair={}
        if recovery.exists():
            state=read_state(recovery,cfg)
            if state['task']==t:
                restore(model,state,t)
                restore_rng(state['rng'])
                opt.load_state_dict(state['optimizer'])
                sched.load_state_dict(state['scheduler'])
                history,pair=state['history'],state['pair']
                if joint:
                    joint_opt.load_state_dict(state['joint_optimizer'])
                if state['cohort']!=digest(cohort):
                    raise ValueError('Recovered cohort differs')
            del state
        start=len(history)+1
        dataset=LabelView(source,indices,classes,True)
        held=LabelView(deterministic,[indices[j] for j in schedule.positions],classes,True)
        cache=(BatchCache(dataset,t,start,cfg['epochs'],1,cfg['batch_size'],schedule.maps)
               if start<=cfg['epochs'] and placement == 'split' else None)
        try:
            for e in range(start,cfg['epochs']+1):
                when={cfg['warm']+1:'before',2*cfg['warm']+1:'after'}.get(e)
                if joint and when=='before':
                    pair['before'] = teach(joint_rule, observe(model,held,cfg), cfg, t, joint_opt)
                    model.online_heads[t]['before'].load_state_dict(joint_rule.state_dict())
                elif when and not joint:
                    pair[when]=teach(model.online_heads[t][when],observe(model,held,cfg),cfg,t)
                    if when=='after' and any(pair['before'][k]!=pair['after'][k] for k in
                                             ('cohort','batches','steps','people','images')):
                        raise ValueError('Paired gate supervision differs')
                joint_update = joint and e >= cfg['joint_from_epoch']
                if joint_update and 'before' not in pair:
                    raise ValueError('Joint fusion requires its warmed initialization')
                actual=Counter()
                row=train_epoch(model,source,indices,t,e,cfg,primary,adapters,opt,{},batch_cache=cache,
                                count_ids=actual,joint_fusion=(joint_rule,joint_opt) if joint_update else None,
                                row_map=schedule.maps.get(e) if placement == 'single' else None)
                if joint:
                    row['joint_updates'] = row['updates'] if joint_update else 0
                    with torch.no_grad():
                        scores, _ = joint_rule(joint_rule.bias.new_empty((1,0)))
                        row['joint_scores'] = scores[0].tolist()
                    if joint_update and row['gate_gradient_max'] == 0.:
                        raise RuntimeError('Joint fusion received zero gradients over the whole epoch')
                expected=Counter({people[i]:n for i,n in schedule.counts(e,len(indices)).items()})
                if actual!=expected:
                    raise ValueError('Actual branch visits disagree with the exposure schedule')
                row['delayed_person_visits']=sum(actual[people[i]] for i in schedule.positions)
                row['visit_counts_sha256']=digest(sorted(actual.items()))
                history.append(row)
                sched.step()
                state=dict(config=cfg,task=t,history=history,pair=pair,rng=rng_state(),cohort=digest(cohort),**snapshot(model))
                state.update(optimizer=opt.state_dict(),scheduler=sched.state_dict())
                if joint:
                    state['joint_optimizer'] = joint_opt.state_dict()
                save_atomic(recovery,state)
                write(root/'progress.json',row)
                print(t,e,row['updates'],row['delayed_person_visits'],round(row['seconds'],2),flush=True)
        finally:
            if cache:
                cache.close()
        if joint:
            steps = sum(row['joint_updates'] for row in history)
            adam_steps = joint_opt.state[joint_rule.bias]['step']
            if int(adam_steps)!=cfg['gate_steps']+steps:
                raise ValueError('Joint Adam update count differs from the experiment schedule')
            pair['joint'] = dict(scores=history[-1]['joint_scores'], steps=steps,
                                 initial_scores=pair['before']['scores'])
        if set(pair)!=set(cfg['online_rules']) or len(history)!=cfg['epochs']:
            raise ValueError('Incomplete fusion training')
        state=dict(config=cfg,task=t,history=history,pair=pair,rng=rng_state(),cohort=digest(cohort),**snapshot(model))
        write(root/'history'/f'task{t}.json',dict(epochs=history,pair=pair))
        save_atomic(dest,state)
        previous.update(keys)
        del cache,state
        torch.cuda.empty_cache()
    write(root/'training_complete.json',dict(tasks=cfg['tasks'],code=git_metadata(Path.cwd())))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',choices=('formal','smoke'))
    p.add_argument('--joint',action='store_true')
    p.add_argument('--placement', choices=('single', 'split'), default='split')
    args=p.parse_args()
    root=(JOINT_OUT if args.joint else OUT)/args.run
    root.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    with (root/'.train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(root,args.run=='smoke',args.joint,args.placement)
