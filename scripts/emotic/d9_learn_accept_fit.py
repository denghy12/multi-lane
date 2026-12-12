"""Train correction selectors on the original seven-fold scored TRAIN roster only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_accept_policy as policy
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_vi_repair import checked_gate
from scripts.emotic.d9_vi_strict import OLD, STEP, digest, gates
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_d9_relation_training import save_atomic

ROOT = Path('output/d9_learn_accept/seed1')
SOURCE = Path('../multi-lane-main-d9-vi-strict/output/d9_vi_strict/seed1/formal')
K7 = gates.K7


def directory(smoke):
    return ROOT/('smoke' if smoke else 'formal')


def base_config():
    return dict(seed=policy.SEED, protocol='B5-C3', step=STEP, inputs=list(policy.INPUTS),
                policies=list(policy.POLICIES), optimizer='AdamW', lr=policy.LEARNING_RATE,
                decay=policy.DECAY, hidden=policy.HIDDEN, steps=policy.STEPS,
                batch='full task, equal image weight', folds=digest(K7/'folds.json'),
                source=digest(SOURCE/'validation_seal.json'),
                code=[digest(Path(p)) for p in (__file__,policy.__file__)])


def gate_and_files(task):
    sig = read(K7/'eight/validation_seal.json')['inputs']
    base = K7/f'fit/task{task}.pt'
    require_digest(base,sig[f'fit/task{task}.pt'])
    require_digest(base.with_suffix('.json'),sig[f'fit/task{task}.json'])
    sources = read(base.with_suffix('.json'))['identity']['sources']
    require_digest(K7/'folds.json',sources[str((K7/'folds.json').relative_to(gates.FOLD_REPO))])
    frozen = torch.load(base,map_location='cpu',weights_only=True)['models']['B']
    heads = (frozen['head_weights'], frozen['head_biases'])
    meta = OLD/f'formal/fit/task{task}.json'
    seal = read(SOURCE/'validation_seal.json')
    if seal['selected']!='baseline' or seal['config']['step']!=STEP:
        raise ValueError('Expected the strict three-view baseline')
    require_digest(meta,seal['config']['fits'][task*4])
    model,_,sha = checked_gate(OLD,task,heads,sig)
    teacher = OLD/f'teacher/task{task}.npz'
    require_digest(teacher,read(teacher.with_suffix('.json'))['sha256'])
    require_digest(meta.with_suffix('.npz'),read(meta)['audit_sha256'])
    return model.requires_grad_(False).eval(),sources,sha,teacher,meta.with_suffix('.npz')


def load_training(task):
    model,sources,sha,path,audit = gate_and_files(task)
    folds = read(K7/'folds.json')
    cohort = folds['tasks'][str(task)]
    ids,labels,images,parts,scored,fold_ids = [],[],[],[],[],[]
    with np.load(path,allow_pickle=False) as f:
        index = {p:i for i,p in enumerate(f['ids'])}
        face,q,slot = f['face'],f['q'],f['slot']
    offset = 0
    for i,entry in enumerate(folds['folds']):
        held = entry['task_holdouts'][str(task)]
        root = K7 if task else gates.FOLD_REPO/'output/d9_fold_count/seed1/k7/formal'
        cap = root/f'capture/fold{i}'/(f'train/task{task}.npz' if task else 'train.npz')
        require_digest(cap, sources[str(cap.relative_to(gates.FOLD_REPO))])
        with np.load(cap,allow_pickle=False) as a:
            select = np.isin(a['image_ids'],held['holdout_images'])
            keep = np.repeat(select,a['counts'])
            counts = a['counts'][select]
            keys = a['image_ids'][select]
            roster = a['roster_ids'][keep]
            ix = [index[p] for p in roster]
            np.testing.assert_array_equal(np.sort(keys),sorted(held['holdout_images']))
            np.testing.assert_array_equal([group_key(p,'train') for p in roster],np.repeat(keys,counts))
            np.testing.assert_array_equal(slot[ix],np.full(len(ix),i))
            np.testing.assert_array_equal(face[ix],a['roster_reliable'][keep])
            positions = {p:j for j,p in enumerate(roster)}
            select_labels = np.isin(a['sample_ids'],roster)
            people = a['sample_ids'][select_labels]
            np.testing.assert_array_equal(np.sort(people),sorted(held['holdout_score_ids']))
            local = np.array([positions[p] for p in people])
            native = a['head_weight'],a['head_bias']
            raw = a['cls'][keep]
            data = policy.Batch.make(model,raw,face[ix],counts,q[ix],native)
            # Replay the unchanged full-strength teacher step in this fold's
            # native frame, then compare to the differentiable implementation.
            stage = SimpleNamespace(cls=torch.from_numpy(raw),image_ids=keys,
                                    roster_reliable=data.face,roster_inverse=data.owner,
                                    inverse=data.owner,score_rows=torch.arange(len(roster)))
            _, original = gates.prepare_pair(stage,model,native,q[ix],'direct_soft',STEP)
            ref = model.forward_prepared(original)[0]
            torch.testing.assert_close(data.predict(model,torch.ones_like(ref)),ref,rtol=0,atol=1e-9)
            parts.append(data)
            scored.extend(local+offset)
            ids.extend(roster)
            offset += len(roster)
            fold_ids.extend(slot[ix])
            images.extend(keys)
            labels.append(a['targets'][select_labels])
    rows = np.array(scored)
    ids = np.array(ids)
    np.testing.assert_array_equal(np.sort(ids[rows]),sorted(cohort['all_score_ids']))
    np.testing.assert_array_equal(np.sort(images),sorted(cohort['all_image_ids']))
    if len(set(ids))!=len(ids) or len(set(images))!=len(images) or len(parts)!=7:
        raise ValueError('Duplicate roster or wrong fold count')
    with np.load(audit,allow_pickle=False) as original:
        for key,values in [('ids',ids),('visual_fold',fold_ids),('teacher_fold',fold_ids)]:
            np.testing.assert_array_equal(original[key],values)
    y = torch.as_tensor(np.concatenate(labels),dtype=torch.double)
    if y.shape!=(len(rows),len(task_indices(task))) or not y.any(1).all():
        raise ValueError('Ineligible task supervision')
    return policy.Batch.join(parts),model,torch.from_numpy(rows),y,ids,np.array(fold_ids),sha


def run_task(job):
    task,smoke = job
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = directory(smoke)/'fit'
    root.mkdir(parents=True,exist_ok=True)
    dest = root/f'task{task}.pt'
    meta = dest.with_suffix('.json')
    audit = dest.with_suffix('.npz')
    config = dict(base_config(),task=task,smoke=smoke)
    if meta.exists():
        record = read(meta)
        if record['config'] != config:
            raise ValueError('Stale fit record')
        require_digest(dest,record['sha256'])
        require_digest(audit,record['audit'])
        return
    data,model,rows,y,ids,slots,sha = load_training(task)
    result,trace,delta = policy.fit(data,model,rows,y,3 if smoke else policy.STEPS)
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError('Frozen parameters received gradients')
    save_atomic(dest,result)
    save_npz(audit,ids=ids,score_rows=rows.numpy(),folds=slots,benefit=delta.numpy())
    details = dict(config=config,sha256=digest(dest),audit=digest(audit),gate=sha,
                   images=len(data.features),supervised=len(rows),visible=len(ids),trace=trace,
                   by_fold=np.bincount(slots[rows.numpy()],minlength=7).tolist(),
                   train_positive_gain=float((delta>0).double().mean()))
    write_json(meta,details)
    print('finished',task,details,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    tasks = [6] if args.smoke else [3,0,1,4,5,7,2,6]
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(run_task,[(t,args.smoke) for t in tasks]))
    total = sum(read(directory(args.smoke)/f'fit/task{t}.json')['supervised'] for t in tasks)
    if total != (627 if args.smoke else 29580):
        raise ValueError('Supervision count changed')
    print('verified training roster',total,flush=True)
