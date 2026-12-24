"""Inference-only EMOTIC sweep: one shared step chosen before opening Test."""
import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_vi_schedules as schedules
from scripts.emotic import d9_vi_repair_teacher as teacher
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_b_order_predict import LEGACY
from scripts.emotic.d9_cocoer_eight_metrics import _paired_bootstrap, image_means
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_k7_consistent_fit import prepare_pair
from scripts.emotic.d9_oof_shrink_model import build
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json

ROOT = Path('output/d9_vi_step/seed1')
FIRST = Path('../multi-lane-main-d9-vi-repair/output/d9_vi_repair/seed1')
OTHER = Path('../multi-lane-main-d9-vi-schedules/output/d9_vi_schedules/seed1')
SIZES = {'b5c3': (5,) + (3,)*7, **schedules.SIZES}
GRID = [i / 2000 for i in range(61)] + [.035, .04, .05, .06]
BASE = .003
SEAL = ROOT/'selection.json'


def select(curves):
    if set(curves) != set(SIZES):
        raise ValueError('Incomplete validation')
    matrix = np.array([[row['last'] for row in curves[p]] for p in SIZES])
    if not np.isfinite(matrix).all() or any([r['step'] for r in rows] != GRID for rows in curves.values()):
        raise ValueError('Invalid validation scores or step order')
    def best(values):
        return GRID[max(range(len(GRID)), key=lambda j: (values[j], -abs(GRID[j]-BASE), -GRID[j]))]
    return dict(selected=best(matrix.mean(0)), mean=matrix.mean(0).tolist(),
                per_protocol={p:best(v) for p,v in zip(SIZES,matrix)}, grid=GRID)


def identity():
    return {str(p):sha256_file(p) for p in [Path(__file__), *[ROOT/n/'val.json' for n in SIZES]]}


def load_gate(path, first, train_step=BASE):
    meta = read(path.with_suffix('.json'))
    require_digest(path, meta['sha256'])
    state = torch.load(path, weights_only=True, map_location='cpu')
    if first:
        if meta['family'] != 'direct_soft' or meta['step'] != train_step:
            raise ValueError('Expected the original continuous correction')
        state = state['state']
    model = build(state['head_weights'],state['head_biases'],1.)
    model.load_state_dict(state)
    return model.eval()


def legacy_inputs(split):
    folder = FIRST/'formal'
    record = read(folder/f'{split}_summary.json')
    path = folder/f'{split}_predictions.npz'
    require_digest(path, record['prediction_sha256'])
    features = LEGACY/f'{split}.npz'
    require_digest(features,read(features.with_suffix('.json'))['sha256'])
    with np.load(features) as src, np.load(path) as saved:
        np.testing.assert_array_equal(src['roster_ids'],saved['roster_ids'])
        ids, counts, face = src['image_ids'], src['counts'], src['roster_reliable']
        owners = np.repeat(np.arange(len(ids)),counts)
        np.testing.assert_array_equal(ids[owners], saved['image_ids'])
        rows = np.flatnonzero(saved['row_ids']>=0)
        rows = rows[np.argsort(saved['row_ids'][rows])]
        target, old, q = saved['targets26'][rows], saved['G'][rows], saved['q_fixed_G']
        people = saved['roster_ids'][rows]
        cls = src['cls']
    for t,k in enumerate(SIZES['b5c3']):
        start = sum(SIZES['b5c3'][:t])
        model = load_gate(FIRST/'G/formal/fit'/f'task{t}.pt',True)
        stage = SimpleNamespace(cls=torch.from_numpy(cls[:,t]), roster_reliable=torch.from_numpy(face),
                                image_ids=ids, roster_inverse=torch.from_numpy(owners))
        yield stage, model, q[:,start:start+k], rows, (people, ids[owners[rows]],target,old,
              record['aggregate']['G']['final_mAP'])


def other_inputs(protocol,split):
    run = schedules.Run(protocol)
    folder = OTHER/protocol
    teacher.ROOT = folder
    teacher.FITS = folder/'teachers'
    teacher.FEATURES = schedules.CLIP
    teacher.VARIANTS = {"strict": "align"}
    teacher.task_indices = partial(schedules.columns,protocol)
    data = teacher.context(split)
    x = teacher.inputs(data,'align',split)
    order = {p:i for i,p in enumerate(data['ids'])}
    record = read(folder/f'{split}_metrics.json')
    last = record['stages'][-1]
    path = folder/f'{split}_predictions'/f"task{last['task']}.npz"
    require_digest(path,last['prediction_sha256'])
    with np.load(path) as ref:
        reference = (ref['sample_ids'],ref['image_ids'][ref['inverse']],ref['targets'],
                     ref['corrected'],record['aggregate']['corrected']['final_mAP'])
    for t in run.tasks:
        stage,heads = run.capture(split,t)
        model = load_gate(folder/'fit'/f'task{t}.pt',False)
        for native,source in zip(heads,(model.head_weights,model.head_biases)):
            np.testing.assert_array_equal(native,source.numpy())
        ix = [order[p] for p in stage.roster_ids]
        np.testing.assert_array_equal(data['face'][ix],stage.roster_reliable.numpy())
        np.testing.assert_array_equal(stage.sample_ids,reference[0])
        np.testing.assert_array_equal(stage.targets.numpy(),reference[2])
        np.testing.assert_array_equal(stage.image_ids[stage.inverse.numpy()],reference[1])
        q = teacher.deploy('strict',t,x[ix])
        yield stage,model,q,stage.score_rows.numpy(),reference


def all_steps(stage,model,q,rows,grid):
    stage = SimpleNamespace(**{**vars(stage),'inverse':stage.roster_inverse,
                               'score_rows':torch.arange(len(q))})
    heads = model.head_weights.numpy(),model.head_biases.numpy()
    # For a single BCE step, both projected features and pooled means are affine
    # in the step. Always re-run the nonlinear gate, never interpolate logits.
    raw, corrected = prepare_pair(stage,model,heads,q,'direct_soft',BASE)
    diff = corrected.aligned-raw.aligned
    pool_diff = corrected.image_means-raw.image_means
    out = []
    for step in grid:
        if step == BASE:
            updated = corrected
        elif step == 0:
            updated = raw
        else:
            scale = step/BASE
            updated = replace(raw, aligned=raw.aligned+scale*diff,
                              image_means=raw.image_means+scale*pool_diff)
        z = model.forward_prepared(updated)[0].numpy()
        if step in (.009,.06) or (len(grid)<=3 and step!=BASE):
            _, direct = prepare_pair(stage,model,heads,q,'direct_soft',step)
            exact = model.forward_prepared(direct)[0].numpy()
            np.testing.assert_allclose(z,exact,rtol=0,atol=1e-9)
            z = exact
        out.append(z[rows])
    return np.stack(out)


def metrics(z,y,images,sizes,grid):
    stages = []
    for width in np.cumsum(sizes):
        ix = np.flatnonzero(y[:,:width].any(1))
        stages.append(batch_map(z[:,ix,:width],y[ix,:width]))
    _,owners,counts = np.unique(images, return_inverse=True,return_counts=True)
    terms = np.logaddexp(0.,np.where(y[None],-z,z)).mean(axis=2)
    losses = np.stack([image_means(row,owners,counts) for row in terms])
    ybool = y.astype(bool)
    result = []
    for i,step in enumerate(grid):
        preds = torch.from_numpy(z[i]).float().sigmoid().gt(.5).numpy()
        hits = 2*(preds & ybool).sum(0)
        den = preds.sum(0)+ybool.sum(0)
        maps = np.array(stages)[:,i]
        result.append(dict(step=step,last=float(maps[-1]),average=float(maps.mean()),
                           stages=maps.tolist(),bce=float(losses[i].mean()),
                           cF1=float(100*np.mean(hits/np.maximum(1,den))),
                           oF1=float(100*hits.sum()/den.sum())))
    return result, owners, counts, losses


@torch.inference_mode()
def evaluate(p,phase):
    if phase == 'test':
        lock = read(SEAL)
        if lock['files'] != identity():
            raise ValueError('Changed validation inputs')
        grid = [BASE,lock['selected']]
    else:
        if SEAL.exists():
            raise ValueError('Already locked')
        grid = [BASE,.009,.06] if phase == 'smoke' else GRID
    split = 'test' if phase=='test' else 'val'
    out = ROOT/p
    out.mkdir(parents=True,exist_ok=True)
    blocks = legacy_inputs(split) if p=='b5c3' else other_inputs(p,split)
    parts = []
    for t,(stage,model,q,rows,reference) in enumerate(blocks):
        parts.append(all_steps(stage,model,q,rows,grid))
        print(p,phase,'task',t,'done',flush=True)
    ids,images,y,old,old_map = reference
    z = np.concatenate(parts,axis=2)
    np.testing.assert_allclose(z[grid.index(BASE)],old,atol=1e-9,rtol=0)
    results,owners,counts,loss = metrics(z,y,images,SIZES[p],grid)
    np.testing.assert_allclose(old_map,results[grid.index(BASE)]['last'],atol=1e-8,rtol=0)
    summary = dict(protocol=p,phase=phase,people=len(ids),images=len(counts),seed=1,results=results,
                   replay_error=float(np.max(np.abs(z[grid.index(BASE)]-old))))
    if phase == 'test':
        names = ['baseline','chosen']
        scores = {key:dict(mAP=r['last'],image_bce=r['bce']) for key,r in zip(names,results)}
        summary['diff'] = _paired_bootstrap(z,y,owners,counts,loss,scores,400,names,
                      {'paired':{'chosen':1.,'baseline':-1.}})['paired']
        summary['seal_sha256'] = sha256_file(SEAL)
    if phase != 'smoke':
        path = out/f'{phase}.npz'
        save_npz(path,ids=ids,images=images,targets=y,steps=np.asarray(grid),logits=z)
        summary['prediction_sha256'] = sha256_file(path)
    write_json(out/f'{phase}.json',summary)
    print(p,phase,'replay',summary['replay_error'],'best Validation' if split=='val' else 'locked Test',
          max(results,key=lambda r:r['last']) if split=='val' else results[-1],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['smoke','val','seal','test'])
    parser.add_argument('protocol',nargs='?',choices=tuple(SIZES))
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.phase=='seal':
        selection=select({p:read(ROOT/p/'val.json')['results'] for p in SIZES})
        if selection['selected']==max(GRID) or SEAL.exists():
            raise ValueError('Review boundary or existing seal before Test')
        write_json(SEAL,dict(selection,files=identity()))
        print('Locked',selection['selected'],selection['per_protocol'])
    else:
        evaluate(args.protocol,args.phase)
