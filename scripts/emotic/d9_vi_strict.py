"""EMOTIC B5-C3. Learn only from the visual task's scored TRAIN people."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import sha256_file as digest
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_vi_repair_teacher as teacher
from scripts.emotic import d9_k7_consistent_fit as gates
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_vi_repair_capture import context, PRIOR
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_d9_relation_training import save_atomic

ROOT = Path('output/d9_vi_strict/seed1')
SOURCE = Path('../multi-lane-main-d9-vi-repair/output/d9_vi_repair/seed1')
OLD = SOURCE/'G'
ARMS = ('negative', 'calibration', 'trust')
WEIGHT = 1.5
STEP = .003
TASKS = (3, 0, 1, 4, 5, 7, 2, 6)
FOLDS = gates.K7/'folds.json'


def params():
    return dict(training=teacher.TRAINING, protocol='B5-C3', seed=1, folds=7, step=STEP,
                negative=WEIGHT, class_temperature=[1., 10.], bias=[-2., 2.],
                trust='one minus balanced Brier loss; unsupported classes keep default',
                gate_steps=100, gate_lr=.003, selection='final Validation mAP including baseline',
                manifest=digest(FOLDS), validation_source=digest(SOURCE/'formal/validation_seal.json'),
                code={Path(p).name: digest(Path(p)) for p in [__file__, teacher.__file__, gates.__file__]})


def adjust(z, y, original_temperature):
    """Estimate each policy from inner validation only, or seven TRAIN folds for deployment."""
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    if z.ndim != 2 or z.shape != y.shape or not np.isfinite(z).all() or not np.isin(y,[0,1]).all():
        raise ValueError('Invalid calibration input')
    slopes, biases, trust, fallback = [], [], [], []
    for j, (s, t) in enumerate(zip(z.T, y.T)):
        start = [1./original_temperature, 0.]
        if min(t.sum(), len(t)-t.sum()) < 2:
            slope, bias = start
            confidence = 1.
            fallback.append(j)
        else:
            def objective(ab):
                u = s*ab[0]+ab[1]
                err = expit(u)-t
                loss = np.logaddexp(0., np.where(t, -u, u)).mean()
                return loss, np.array([(err*s).mean(), err.mean()])
            result = minimize(objective, start, jac=True, method='L-BFGS-B',
                              bounds=[(.1, 1.), (-2., 2.)])
            if not result.success or not np.isfinite(result.fun):
                raise ValueError(str(result.message))
            slope, bias = result.x
            # Trust uses the unchanged teacher, not the class-calibrated one.
            sq = (expit(s/original_temperature)-t)**2
            confidence = 1.-.5*(sq[t==1].mean()+sq[t==0].mean())
        slopes.append(float(slope))
        biases.append(float(bias))
        trust.append(float(confidence))
    return dict(slope=slopes, bias=biases, trust=trust, fallback=fallback)


def split_indices(rows, fold, outer):
    if outer not in range(7) or np.any((fold[rows]<0) | (fold[rows]>6)):
        raise ValueError('Invalid fold')
    train = rows[fold[rows] != outer]
    inner = (outer+1)%7
    valid = train[fold[train] == inner]
    fit = train[fold[train] != inner]
    if not len(valid) or not len(fit) or np.intersect1d(valid, fit).size:
        raise ValueError('Invalid inner split')
    return train, fit, valid


def check_rows(ids, rows, y, slot, manifest, task):
    slot = np.asarray(slot)
    owners = {im:f['fold'] for f in manifest['folds'] for im in f['holdout_images']}
    if len(owners) != sum(len(f['holdout_images']) for f in manifest['folds']):
        raise ValueError('Original image assigned twice')
    np.testing.assert_array_equal(slot, [owners[str(p).rsplit('#person=',1)[0]] for p in ids])
    cohort = manifest['tasks'][str(task)]
    np.testing.assert_array_equal(ids[rows], cohort['all_score_ids'])
    if len(set(ids)) != len(ids) or len(set(rows)) != len(rows) or not y[rows].any(1).all():
        raise ValueError('Unexpected scored person')
    for f in manifest['folds']:
        held = f['task_holdouts'][str(task)]
        people = ids[rows[slot[rows] == f['fold']]]
        np.testing.assert_array_equal(np.sort(people), sorted(held['holdout_score_ids']))


def inputs(split):
    data = context(split)
    return data, teacher.inputs(data, 'align', split, features=SOURCE/'features')


@lru_cache(maxsize=1)
def training():
    return inputs('train')


@lru_cache(maxsize=8)
def task_data(task):
    data, x = training()
    file = SOURCE/f'teachers/cohort{task}.npz'
    with np.load(file) as saved:
        rows, slot = saved['rows'], saved['fold']
        # Non-scored people can participate in existing image pooling, never in a loss.
        y = np.zeros_like(saved['y'])
        y[rows] = saved['y'][rows]
    manifest = read(FOLDS)
    check_rows(data['ids'], rows, y, slot, manifest, task)
    signed = read(gates.K7/'eight/validation_seal.json')['inputs']
    fit = gates.K7/f'fit/task{task}.json'
    require_digest(fit, signed[f'fit/task{task}.json'])
    require_digest(FOLDS, read(fit)['identity']['sources'][str(FOLDS.relative_to(gates.FOLD_REPO))])
    old_meta = OLD/f'teacher/task{task}.json'
    require_digest(old_meta, read(OLD/f'formal/fit/task{task}.json')['teacher_seal'])
    meta = read(old_meta)
    require_digest(old_meta.with_suffix('.npz'), meta['sha256'])
    with np.load(old_meta.with_suffix('.npz')) as a:
        np.testing.assert_array_equal(data['ids'], a['ids'])
        np.testing.assert_array_equal(slot, a['slot'])
        q = a['q']
    return x, torch.from_numpy(data['text'][list(task_indices(task))]), rows, slot, torch.from_numpy(y), meta, q


def fit_fold(job):
    task, outer, smoke = job
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    x, text, rows, slot, y, meta, _ = task_data(task)
    root = ROOT/('quick' if smoke else 'parts')/f'task{task}'
    dest = root/f'fold{outer}.pt'
    record = dest.with_suffix('.json')
    src = SOURCE/f'teachers/align/task{task}/fold{outer}.pt'
    require_digest(src.with_suffix('.json'), meta['folds'][str(outer)])
    history = read(src.with_suffix('.json'))
    require_digest(src, history['sha256'])
    old_params = history['params']
    require_digest(SOURCE/f'teachers/cohort{task}.npz', old_params['cohort'])
    require_digest(SOURCE/'features/train.npz', old_params['crops'])
    require_digest(PRIOR/'features/train.npz', old_params['full'])
    config = dict(params=params(), task=task, outer=outer, smoke=smoke, source=digest(src))
    if record.exists():
        data = read(record)
        if data['config'] != config:
            raise ValueError('Refuse to reuse stale training fold')
        require_digest(dest, data['sha256'])
        return
    epochs = 1 if smoke else teacher.TRAINING['epochs']

    def model(ix, weight):
        return teacher.fit_model('align', x[ix], y[ix], text, 'cpu', epochs, negative_weight=weight)

    train = rows if outer == -1 else split_indices(rows,slot,outer)[0]
    if len(train) != history['train'] or history['device'] != 'cpu':
        raise ValueError('Unexpected training source')
    updated = model(train, WEIGHT)
    old = torch.load(src, map_location='cpu', weights_only=True)
    if not smoke:
        torch.testing.assert_close(updated.projection.weight, old['state']['projection.weight'], atol=1e-6, rtol=1e-6)
    info = {}
    if outer >= 0:
        _, fit, valid = split_indices(rows, slot, outer)
        if history['inner'] != (outer+1)%7:
            raise ValueError('Different inner split')
        normal = model(fit, 1.)
        weighted = model(fit, WEIGHT)
        targets = y[valid].numpy()
        with torch.no_grad():
            z = normal(x[valid]).numpy()
            zw = weighted(x[valid]).numpy()
        t = teacher.temperature(z, targets)
        if not smoke:
            np.testing.assert_allclose(t, history['temperature'], atol=1e-4, rtol=1e-4)
        info = adjust(z, targets, history['temperature'])
        info.update(negative_temp=teacher.temperature(zw,targets), inner=history['inner'],
                    inner_people=len(valid), inner_fit=len(fit))
    with torch.no_grad():
        logits = updated(x[slot == outer]) if outer >= 0 else torch.empty(0)
    save_atomic(dest, dict(state=updated.state_dict(), logits=logits))
    write_json(record, dict(config=config, sha256=digest(dest), train=len(train), **info))
    print('verified', task, outer, 'train', len(train), flush=True)

def assemble(task, smoke=False):
    data, _ = training()
    _, _, rows, slot, y, meta, original = task_data(task)
    y = y.numpy()
    z = np.full(y.shape, np.nan, dtype=float)
    zw, q_neg, q_cal = [z.copy() for _ in range(3)]
    gains, records = [], {}
    for f in range(-1,7):
        path = ROOT/('quick' if smoke else 'parts')/f'task{task}/fold{f}.pt'
        info = read(path.with_suffix('.json'))
        require_digest(path, info['sha256'])
        records[str(f)] = digest(path.with_suffix('.json'))
        if f < 0:
            continue
        ix = slot == f
        source = SOURCE/f'teachers/align/task{task}/fold{f}.pt'
        z[ix] = torch.load(source, weights_only=True, map_location='cpu')['logits'].numpy()
        zw[ix] = torch.load(path, weights_only=True, map_location='cpu')['logits'].numpy()
        q_cal[ix] = expit(z[ix]*info['slope']+info['bias'])
        q_neg[ix] = expit(zw[ix]/info['negative_temp'])
        gains.append(info['trust'])
    if not np.isfinite(q_cal).all() or not np.isfinite(q_neg).all():
        raise ValueError('Incomplete out-of-fold probabilities')
    final = adjust(z[rows], y[rows], meta['temperature'])
    final['negative_temp'] = teacher.temperature(zw[rows],y[rows])
    for name, q in zip(ARMS, [q_neg, q_cal, original]):
        out = (ROOT/'quick' if smoke else ROOT)/name/f'teacher/task{task}.npz'
        save_npz(out, ids=data['ids'], face=data['face'], q=q, slot=slot)
        write_json(out.with_suffix('.json'), dict(name=name, task=task, sha256=digest(out),
                   people=len(rows), folds=records, fold_gains=gains if name=='trust' else None,
                   deployment=final, source=digest(OLD/f'teacher/task{task}.json')))
    print('assembled task',task,len(rows),final,flush=True)


def fit_gate(job):
    name, task, smoke = job
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = (ROOT/'quick' if smoke else ROOT)/name
    path = root/f'teacher/task{task}.json'
    record = read(path)

    def load(t):
        if t != task:
            raise ValueError('Wrong task')
        require_digest(path.with_suffix('.npz'), record['sha256'])
        with np.load(path.with_suffix('.npz')) as a:
            return {p:i for i,p in enumerate(a['ids'])}, a['face'], a['q'], a['slot']

    gates.train(task, smoke, 'direct_soft', step=STEP, root=root,
                teacher_loader=load, teacher_record=path, fold_gains=record['fold_gains'])
    audit = root/('smoke' if smoke else 'formal')/f'fit/task{task}.npz'
    detail = read(audit.with_suffix('.json'))
    require_digest(audit, detail['audit_sha256'])
    if detail['scored'] != record['people']:
        raise ValueError('Supervised person count mismatch')
    with np.load(audit) as saved:
        np.testing.assert_array_equal(saved['teacher_fold'], saved['visual_fold'])
        prior = OLD/f'formal/fit/task{task}.npz'
        require_digest(prior, read(prior.with_suffix('.json'))['audit_sha256'])
        with np.load(prior) as old:
            for key in ('ids','visual_fold','teacher_fold'):
                np.testing.assert_array_equal(saved[key],old[key])
    print('gate verified',name,task,detail['scored'],flush=True)


def run(smoke, workers):
    torch.set_num_threads(1)
    tasks = [6] if smoke else TASKS
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit_fold, [(t,f,smoke) for t in tasks for f in range(7)] +
                                 [(t,-1,smoke) for t in tasks]))
    for task in tasks:
        assemble(task,smoke)
    with ProcessPoolExecutor(max_workers=min(12,workers)) as pool:
        list(pool.map(fit_gate, [(n,t,smoke) for t in tasks for n in ARMS]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=18)
    args = parser.parse_args()
    run(args.smoke, args.workers)
