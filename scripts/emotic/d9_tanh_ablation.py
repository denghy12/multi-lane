"""Compare three score functions on the original unexposed-TRAIN observations."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch import nn

from multi_lane.track_a.online_first import OnlineRule
from multi_lane.track_a.r1_crossvit import restore_rng
from multi_lane.track_a.r1_crossvit_experiment import read, sha, write
from multi_lane.track_a.runner import LabelView, TASK_SIZES, fit_calibration_indices, set_seed, task_indices
from multi_lane.track_a.summary_logit_fusion import masked_weights
from scripts.emotic.d9_delayed_eval import report
from scripts.emotic.d9_delayed_schedule import DelayedSchedule
from scripts.emotic.d9_delayed_train import digest, observe, teach
from scripts.emotic.d9_sample_training import fusion_source, image_key
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import weighted_logits
from scripts.emotic.run_d9_relation_training import (
    build_joint_source, input_paths, make_model, optimizer_for_task, read_state, restore, train_epoch,
)

SOURCE = Path('../multi-lane-main-d9-delayed-pair/output/d9_delayed_pair/seed1/formal')
OUT = Path('output/d9_tanh_ablation/seed1')
METHODS = ('asymmetric', 'half_tanh', 'tanh')


class SymmetricRule(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.bias = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        aux = (self.scale * self.bias.tanh()).expand(len(x), 2)
        return torch.cat((aux.new_ones((len(x), 1)), aux), dim=1), None


def replay(task):
    cfg = read(SOURCE/'config.json')
    checkpoint = SOURCE/'compact_checkpoints'/f'task{task-1}.pth' if task else None
    cohort = read(SOURCE/'cohorts'/f'task{task}.json')
    history_path = SOURCE/'history'/f'task{task}.json'
    original = read(history_path)
    identity = dict(config=sha(SOURCE/'config.json'), history=sha(history_path),
                    checkpoint=sha(checkpoint) if checkpoint else None, code=sha(__file__))
    path = OUT/'fit'/f'task{task}.json'
    if path.exists():
        if read(path)['identity'] != identity:
            raise ValueError('Existing fit has a different protocol')
        return
    set_seed(cfg['seed'], True)
    torch.use_deterministic_algorithms(True)
    model = make_model(cfg)
    source = build_joint_source(input_paths(),'train')
    indices,_ = fit_calibration_indices(source,task_indices(task),0.)
    ids = [str(source.sample_ids[i]) for i in indices]
    keys = [image_key(i) for i in ids]
    previous = set(cohort['previous_images'])
    schedule = DelayedSchedule(keys,previous,task,cfg['warm'],cfg['seed'])
    if schedule.images != cohort['selected'] or [ids[i] for i in schedule.positions] != cohort['people']:
        raise ValueError('Delayed images differ from the reference')
    if checkpoint:
        state = read_state(checkpoint,cfg,task-1)
        restore(model,state,task-1)
        # CPU and GPU 0 RNG states suffice for a single-device exact replay.
        rng = state['rng']
        restore_rng(dict(rng,cuda=rng['cuda'][:1]))
        del state
    model.activate_task(task)
    primary, adapters, optimizer, scheduler = optimizer_for_task(model,cfg,task)
    for epoch in range(1,cfg['warm']+1):
        actual = Counter()
        row = train_epoch(model,source,indices,task,epoch,cfg,primary,adapters,optimizer,{},
                          count_ids=actual,row_map=schedule.maps[epoch])
        ref = original['epochs'][epoch-1]
        if digest(sorted(actual.items())) != ref['visit_counts_sha256'] or row['updates'] != ref['updates']:
            raise ValueError(f'Task {task} epoch {epoch} has different branch visits')
        for k, v in ref['mean_batch_losses'].items():
            if row['mean_batch_losses'][k] != v:
                raise ValueError(f'Task {task} epoch {epoch}: {k} differs: {row["mean_batch_losses"][k]} vs {v}')
        scheduler.step()
        print(f'task {task} epoch {epoch} matches original ({row["seconds"]:.1f}s)',flush=True)
    held = LabelView(fusion_source(source),[indices[i] for i in schedule.positions],task_indices(task),True)
    observed = observe(model,held,cfg)
    rules = dict(asymmetric=OnlineRule(False),half_tanh=SymmetricRule(.5),tanh=SymmetricRule(1.))
    fits = {name:teach(rule.cuda(),observed,cfg,task) for name,rule in rules.items()}
    for name,fit in fits.items():
        for k in ('cohort','batches','steps'):
            if fit[k] != original['pair']['before'][k]:
                raise ValueError(f'{name} used different fusion supervision')
    np.testing.assert_allclose(fits['asymmetric']['scores'],original['pair']['before']['scores'],atol=1e-7,rtol=0)
    write(path,dict(identity=identity,methods=fits))
    print(task,{m:[round(v*100,2) for v in torch.tensor(f['scores']).softmax(0).tolist()]
                for m,f in fits.items()},flush=True)


def assess(split):
    val_seal = OUT/'val_seal.json'
    if split=='test':
        seal=read(val_seal)
        if seal['summary']!=sha(OUT/'val_summary.json'):
            raise ValueError('Validation seal no longer matches')
        for t, h in enumerate(seal['fits']):
            if h!=sha(OUT/'fit'/f'task{t}.json'):
                raise ValueError('A certified fusion fit changed')
    fits = [read(OUT/'fit'/f'task{t}.json')['methods'] for t in range(8)]
    originals = read(SOURCE/f'{split}_summary.json')
    stages = []
    for t in range(8):
        native = SOURCE/split/f'task{t}.npz'
        identity = read(native.with_suffix('.json'))
        if identity['predictions']!=sha(native):
            raise ValueError('Reference predictions changed')
        with np.load(native) as data:
            z,y,face,owner = [torch.from_numpy(data[k]) for k in ('branch_logits','targets','reliable','inverse')]
            outputs = {m: torch.from_numpy(data[m]) for m in ('fixed','initial')}
            for method in METHODS:
                ws = []
                for h in range(t+1):
                    score = torch.tensor(fits[h][method]['scores']).expand(len(z),3)
                    ws.append(masked_weights(score,face))
                outputs[method] = weighted_logits(z,torch.stack(ws,1),TASK_SIZES[:t+1])
            torch.testing.assert_close(outputs['asymmetric'],torch.from_numpy(data['before']),atol=1e-6,rtol=0)
            result = {m:report(pred,y,owner) for m,pred in outputs.items()}
            for m,k in [('fixed','fixed'),('initial','initial'),('asymmetric','before')]:
                if abs(result[m]['mAP']-originals[k]['stages'][t])>1e-8:
                    raise ValueError('Reference evaluation differs')
            stages.append(result)
            save_npz(OUT/split/f'task{t}.npz',targets=y.numpy(),inverse=owner.numpy(),
                     **{m:p.numpy() for m,p in outputs.items()})
            write(OUT/split/f'task{t}.json',result)
    summary = {}
    for m in stages[0]:
        vals = [r[m]['mAP'] for r in stages]
        summary[m] = dict(final=vals[-1],average=float(np.mean(vals)),stages=vals,
                          final_image_bce=stages[-1][m]['image_bce'])
    path = OUT/f'{split}_summary.json'
    write(path,summary)
    if split=='val':
        winner = max(METHODS,key=lambda m:(summary[m]['average'],summary[m]['final']))
        write(val_seal,dict(summary=sha(path),selected=winner,
                            fits=[sha(OUT/'fit'/f'task{t}.json') for t in range(8)]))
    else:
        write(OUT/'complete.json',dict(test=sha(path),val=sha(val_seal)))
    print(split, summary,flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('fit','val','test'))
    p.add_argument('--task',type=int,choices=range(8))
    args=p.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.phase=='fit':
        if args.task is None:
            p.error('fit requires --task')
        with (OUT/f'.task{args.task}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            replay(args.task)
    else:
        assess(args.phase)
