"""Learn all task-specific rules on held-out TRAIN; verify adjustments on unseen folds."""
from pathlib import Path
import argparse
import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn import functional as F

from multi_lane.track_a.final_patch_fusion import FinalPatchFusion
from multi_lane.track_a.task_patch_execution import PreparedDescriptor
from multi_lane.track_a.task_patch_fusion import bounded_score
from multi_lane.track_a.summary_logit_fusion import fused_logits
from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_attention_capture import CFG, OLD, OUT
from scripts.emotic.d9_final_patch_readout import inputs, subset
from scripts.emotic.d9_task_patch_extract import load_features
from scripts.emotic.d9_summary_readout import availability, folds, metrics, save_npz
from scripts.emotic.evaluate_d9_relation import write_json

METHODS = ('common', 'metadata', 'attention', 'patch')
SOURCES = ('equal90', 'full')
L2, VARIATION = .001, .01


def attention(name, split, task, base):
    path = OUT/'attention'/name/split/f'task{task}.npz'
    meta = read(path.with_suffix('.json'))
    require_digest(path, meta['sha256'])
    if meta['identity']['checkpoint'] != base.provenance['checkpoint_sha256'] or meta['identity']['native'] != base.provenance['native_sha256']:
        raise ValueError('Attention and original logits differ in provenance')
    with np.load(path) as z:
        for k, val in [('image_ids', base.ids), ('counts', base.counts), ('reliable_counts', base.reliable_counts),
                       ('heads', [task] if split == 'train' else list(range(task+1)))]:
            np.testing.assert_array_equal(z[k], val)
        values = torch.from_numpy(z['features'].copy()).flatten(2)
        if not torch.isfinite(values).all() or values.shape != (len(base.ids), len(z['heads']), 6):
            raise ValueError('Invalid attention')
        return values


def scores(raw):
    return torch.cat((raw.new_ones((len(raw),1)), bounded_score(raw, .50)), 1)


def losses(base, s):
    pred = fused_logits(base.logits.to(s), s, base.inverse.to(s.device), base.reliable.to(s.device))
    person = F.binary_cross_entropy_with_logits(pred, base.targets.to(s), reduction='none').mean(1)
    return person


def common_fit(base):
    counts = torch.bincount(base.inverse)[base.inverse]
    def obj(x):
        b = torch.tensor(x, dtype=torch.double, requires_grad=True)
        person = losses(base, scores(b.expand(len(base.ids), -1)))
        value = (person/counts).sum()/len(base.ids) + L2*b.square().mean()
        value.backward()
        return value.item(), b.grad.numpy().copy()
    res = minimize(obj, np.zeros(2), jac=True, method='BFGS', options=dict(gtol=1e-9, maxiter=200))
    grid = [obj(res.x + [i,j])[0] for i in (-.1,0,.1) for j in (-.1,0,.1)]
    if np.max(np.abs(res.jac)) > 1e-6 or min(grid) < res.fun - 1e-9:
        raise ValueError('Common TRAIN objective did not converge')
    return dict(bias=res.x.tolist(), objective=float(res.fun), start=obj([0.,0.])[0],
                gradient=res.jac.tolist(), iterations=int(res.nit), grid=grid)


def direction(base, bias):
    raw = torch.tensor(bias).expand(len(base.ids), -1)
    gaps = []
    for v in range(2):
        step = torch.zeros_like(raw)
        step[:,v] = .1
        delta = losses(base,scores(raw-step)) - losses(base,scores(raw+step))
        per_image = torch.zeros(len(base.ids)).index_add_(0, base.inverse, delta)
        gaps.append(per_image / torch.bincount(base.inverse))
    return torch.stack(gaps, 1)


def metadata(base):
    n = torch.from_numpy(base.counts).float()
    fraction = torch.from_numpy(base.reliable_counts).float()/n
    return torch.stack((fraction,n/(n+1)),1)


def reader_for(method, stage, att, device, state=None):
    if method == 'patch':
        gate = FinalPatchFusion('cls_patch').to(device)
        if state is not None:
            gate.readers.load_state_dict(state)
        prepared = PreparedDescriptor(gate, *inputs(stage,device))
        return prepared, gate.readers
    desc = metadata(stage.base)
    if method == 'attention':
        desc = torch.cat((desc,att),1)
    desc = desc.to(device)
    return lambda: desc, torch.nn.ModuleDict()


def fit_dynamic(method, stage, att, common, steps):
    base = stage.base
    device = 'cuda'
    descriptor, readers = reader_for(method,stage,att,device)
    with torch.no_grad():
        x = descriptor()
        scale = x.std(0,unbiased=False)
        scale = torch.where(scale > 1e-6,scale,torch.ones_like(scale))
    matrix = torch.nn.Parameter(x.new_zeros((x.shape[1],2)))
    bias = x.new_tensor(common['bias'])
    params = [matrix, *readers.parameters()]
    opt = torch.optim.Adam(params, lr=.001)
    logits, targets = base.logits.cuda(), base.targets.cuda()
    inv, flags = base.inverse.cuda(), base.reliable.cuda()
    counts = torch.bincount(base.inverse)[base.inverse].cuda()
    history = []
    for step in range(steps+1):
        x = descriptor()
        center = x.mean(0)
        u = ((x-center)/scale) @ matrix
        pred = fused_logits(logits, scores(bias+u), inv, flags)
        person = F.binary_cross_entropy_with_logits(pred,targets,reduction='none').mean(1)
        bce = (person/counts).sum()/len(base.ids)
        reg = sum(p.square().sum() for p in params)/sum(p.numel() for p in params)
        loss = bce + L2*reg + VARIATION*u.square().mean()
        if step in (0,steps):
            history.append(float(bce.detach()))
        if step == steps:
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite dynamic objective')
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return dict(bias=bias.cpu(), center=center.detach().cpu(), scale=scale.detach().cpu(),
                matrix=matrix.detach().cpu(), readers={k:v.detach().cpu() for k,v in readers.state_dict().items()},
                bce=history, parameters=sum(p.numel() for p in params))


@torch.no_grad()
def predict(method, stage, att, state):
    if method == 'common':
        return scores(torch.tensor(state['bias']).expand(len(stage.base.ids),-1))
    desc,_ = reader_for(method,stage,att,'cuda',state['readers'])
    raw = (desc()-state['center'].cuda()) / state['scale'].cuda() @ state['matrix'].cuda()
    result = scores(raw+state['bias'].cuda()).cpu()
    if not torch.isfinite(result).all():
        raise FloatingPointError('Nonfinite learned scores')
    return result


def summarize_direction(adjust, gap, base):
    result = []
    kind = availability(base)
    for v in range(2):
        for k in (0,1,2):
            rows = np.flatnonzero(kind == k)
            if v == 1 and k == 0 or len(rows)<4:
                continue
            order = rows[np.argsort(adjust[rows,v],kind='stable')]
            size = max(1,len(rows)//4)
            values = gap[order,v]
            result.append(dict(view=['person','face'][v], availability=k, images=len(rows), quartile_images=size,
                               low=float(values[:size].mean()), high=float(values[-size:].mean()),
                               spread=float(np.ptp(adjust[rows,v]))))
    return result


def fit(task, smoke=False):
    torch.set_num_threads(2)
    stage = load_features(CFG,'equal90',OLD/'equal90','train',task)
    base = stage.base
    att = attention('equal90','train',task,base)[:,0]
    split = folds(base.ids)
    if set(split) != {0,1,2}:
        raise ValueError('Empty TRAIN fold')
    steps = 4 if smoke else 300
    out = OUT/('smoke_fits' if smoke else 'fits')
    out.mkdir(parents=True,exist_ok=True)
    final, diagnostics = {}, {}
    oof = {m:torch.empty_like(base.targets) for m in METHODS}
    changes = {m:np.zeros((len(base.ids),2)) for m in METHODS}
    gaps = np.zeros((len(base.ids),2))
    for fold in (0,1,2,None):
        train_indices = np.arange(len(split)) if fold is None else np.flatnonzero(split!=fold)
        training = stage if fold is None else subset(stage,train_indices)
        a = att[train_indices]
        common = common_fit(training.base)
        if fold is not None:
            hold = np.flatnonzero(split==fold)
            held = subset(stage,hold)
            gaps[hold] = direction(held.base,common['bias']).numpy()
            ref = predict('common',held,att[hold],common)
        for method in METHODS:
            state = common if method=='common' else fit_dynamic(method,training,a,common,steps)
            if fold is None:
                final[method] = state
            else:
                s = predict(method,held,att[hold],state)
                changes[method][hold] = (s-ref)[:,1:].numpy()
                oof[method][split[base.inverse.numpy()]==fold] = fused_logits(held.base.logits,s,held.base.inverse,held.base.reliable)
        diagnostics[str(fold)] = common
    path = out/f'task{task}.pt'
    temp = path.with_suffix('.tmp')
    torch.save(final, temp)
    temp.replace(path)
    save_npz(out/f'task{task}_oof.npz',image_ids=base.ids, person_ids=base.person_ids, fold=split,
             gap=gaps, **{'change_'+m:v for m,v in changes.items()}, **{m:v.numpy() for m,v in oof.items()})
    write_json(out/f'task{task}.json',dict(task=task, fit_sha256=sha256_file(path), common=diagnostics,
               train_images=len(base.ids), train_people=len(base.person_ids), patch_sha256=stage.feature_sha256,
               oof={m:metrics(oof[m],base.targets) for m in METHODS},
               direction={m:summarize_direction(changes[m],gaps,base) for m in METHODS[1:]}))
    print('fit',task,len(base.ids),steps,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', type=int, choices=range(8))
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    fit(args.task,args.smoke)
