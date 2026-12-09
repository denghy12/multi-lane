"""Continue the signed K=3/7 Task 0 models and evaluate B gates over eight tasks."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import torch
from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic import d9_full_train_oof_eight_partition as partition
from scripts.emotic import d9_full_train_oof_eight_stage1 as stage1
from scripts.emotic import d9_full_train_oof_eight_capture as capture
from scripts.emotic import d9_full_train_oof_eight_fit as assemble
from scripts.emotic import d9_fold_count_eval as task0_compare
from scripts.emotic import d9_cls_anchored_gate_eval as anchor
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_oof_shrink_model as gate
from scripts.emotic import d9_oof_shrink_eval as evaluation
from scripts.emotic import d9_pca_width_fit as pca
from scripts.emotic.d9_fold_queue import train_queue
from scripts.emotic.run_r1_frozen_cross_view import queue

ROOT = Path('output/d9_fold_count_eight/seed1')
LOGS = Path('logs/d9_fold_count_eight/seed1')
SOURCE = Path('../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1')
ANCHOR = task0_compare.ANCHOR


def paths(k, mode):
    return ROOT / f'k{k}' / mode, Path(f'output/d9_fold_count/seed1/k{k}') / mode


def configure(k):
    # These legacy implementations expose FOLDS as a module-level protocol constant.
    # Every subprocess sets it before reading a manifest; manifests also bind K.
    partition.FOLDS = stage1.FOLDS = capture.FOLDS = k
    gate.ARMS = {'B': ('oof', 1.)}
    evaluation.ARMS = ('B',)


def prepare(k, mode):
    out, prior = paths(k, mode)
    files = [prior / 'folds.json']
    for fold in range(k):
        files.extend((prior / f'capture/fold{fold}/train.{s}') for s in ('json', 'npz'))
    seal = dict(mode=mode, n_folds=k, purpose='TRAIN-only continuation identity; no validation selection',
                files={str(p.relative_to(prior)): sha256_file(p) for p in files})
    path = prior / 'validation_seal.json'
    if path.exists():
        assert read(path) == seal
    else:
        write_json(path, seal)
    partition.run(SimpleNamespace(source=SOURCE / mode, task0_source=ANCHOR / mode,
                                 previous_task0=prior, mode=mode, out=out))


def train(k, mode, fold):
    out, prior = paths(k, mode)
    destination = out / 'branches' / f'fold{fold}'
    destination.mkdir(parents=True, exist_ok=True)
    if mode == 'smoke':
        # Tiny smoke complements can exhaust the safe tail of a supplement pass.
        # Swap positions only: preserve exposure counts, batch sizes and TRAIN roles.
        import hashlib
        import numpy as np
        from scripts.emotic import d9_equal_update_sampler as sampler_module
        base_sampler = sampler_module.EqualUpdateSampler
        class SmokeSampler(base_sampler):
            def __iter__(self):
                order = list(super().__iter__())
                b = self.batch_size
                for start in range(0, len(order), b):
                    end = min(start + b, len(order))
                    seen = set()
                    for pos in range(start, end):
                        if order[pos] in seen:
                            for other in range(len(order)):
                                if start <= other < end:
                                    continue
                                a, z = (other // b) * b, min((other // b + 1) * b, len(order))
                                if order[other] not in order[start:end] and order[pos] not in order[a:other] + order[other+1:z]:
                                    order[pos], order[other] = order[other], order[pos]
                                    break
                            else:
                                raise ValueError('Cannot form unique-person smoke batches')
                        seen.add(order[pos])
                batches = [order[i:i+b] for i in range(0, len(order), b)]
                self.audit.update(duplicate_within_batches=sum(len(x)-len(set(x)) for x in batches),
                    extra_indices=order[self.size:],
                    sequence_sha256=hashlib.sha256(np.asarray(order,dtype='<i8').tobytes()).hexdigest())
                assert self.audit['duplicate_within_batches'] == 0
                yield from order
        sampler_module.EqualUpdateSampler = SmokeSampler
    original = stage1.reference_configuration
    def config(*args):
        result = original(*args)
        result['image_split'] = f'eight_task_{k}fold_whole_original'
        return result
    stage1.reference_configuration = config
    with (destination / 'stage1.lock').open('a') as mutex:
        fcntl.flock(mutex.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage1.train(SimpleNamespace(mode=mode, manifest=out/'folds.json', fold=fold,
                                    output=destination, task0_root=prior, workers=2))


def fit(k, mode, task):
    out, prior = paths(k, mode)
    manifest = capture.check_manifest(out, mode)
    if task == 0:
        stage = anchor.read_stage(ANCHOR/mode, 'train', mode=='smoke')
        heads = anchor.load_heads(stage)
    else:
        block, stage = eight.read_capture(SOURCE/mode, 'train', task, mode=='smoke')
        heads = eight.head_rows(eight.checkpoint_state(block.identity), task)
    model = gate.build(*heads, 1.)
    full = model.prepare(stage)
    center, basis, _ = pca.shared_pca(full)
    model.pca_center.copy_(center)
    model.pca_basis.copy_(basis[:, :model.pca_basis.shape[1]])
    source_files = [out/'folds.json', prior/'validation_seal.json']
    if task == 0:
        prepared, _ = task0_compare.collect(mode, k, stage, model, None)
        source_files += [prior/f'capture/fold{f}/train.{s}' for f in range(k) for s in ('json','npz')]
    else:
        prepared = assemble.assemble_train(out, task, stage, model, manifest)['oof']
        source_files += [p for f in range(k) for p in capture.capture_paths(out,f,'train',task)]
    identity = dict(k=k, task=task, mode=mode, wrapper_sha256=sha256_file(Path(__file__)),
                    sources={str(p):sha256_file(p) for p in source_files},
                    source_seal=sha256_file(SOURCE/mode/'validation_seal.json'),
                    anchor_seal=sha256_file(ANCHOR/mode/'validation_seal.json'))
    dest = out/'fit'/f'task{task}.pt'
    if dest.with_suffix('.json').exists():
        meta=read(dest.with_suffix('.json'));assert meta['identity']==identity
        require_digest(dest,meta['weights_sha256']);return
    assert not (out/'eight/validation_seal.json').exists()
    history = gate.train_prepared(prepared,model,stage.targets,5 if mode=='smoke' else 100)
    with torch.no_grad():
        _, raw=model.forward_prepared(prepared)
        means=anchor.training_mean_gates(anchor.face_patterns(stage),raw)
    parity=None
    if task==0:
        reference=torch.load(task0_compare.COMPARISON/mode/'fit.pt',map_location='cpu',weights_only=True)
        parity=task0_compare.state_parity(model.state_dict(),reference['models'][f'k{k}'],'Task0 continuation')
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix('.tmp');torch.save(dict(models={'B':model.state_dict()},means={'B':means}),temp);temp.replace(dest)
    write_json(dest.with_suffix('.json'),dict(task=task,phase=mode,identity=identity,history=history,
               train_images=len(stage.image_ids),train_people=len(stage.sample_ids),weights_sha256=sha256_file(dest),task0_parity=parity))
    print('FIT',k,task,history['final_bce'],flush=True)


def evaluate(k,mode,split):
    run,_=paths(k,mode);out=run/'eight';source=SOURCE/mode;tasks=tuple(range(8))
    lock=out/'validation_seal.json'
    def identity():
        return dict(evaluation.identity(run,out,source,tasks),wrapper_sha256=sha256_file(Path(__file__)),k=k)
    if split=='test' or lock.exists():
        assert read(lock)==identity()
        if split=='val':return
    report=evaluation.evaluate(run,out,source,tasks,split)
    if split=='test':report['validation_seal_sha256']=sha256_file(lock)
    write_json(out/f'{split}_metrics.json',report)
    if split=='val':write_json(lock,identity())


def command(action,k,mode,**kw):
    cmd=[sys.executable,'-u','-m','scripts.emotic.d9_fold_count_eight',action,'--k',str(k),'--mode',mode]
    for key,value in kw.items():cmd += ['--'+key,str(value)]
    return cmd


def run(mode,concurrency):
    LOGS.mkdir(parents=True,exist_ok=True);root=ROOT/'queue'/mode;root.mkdir(parents=True,exist_ok=True)
    write_json(root/'run_status.json',dict(status='running',started_at=time.time(),mode=mode,folds=[3,7],concurrency=concurrency))
    try:
        jobs=[]
        for k in (3,7):subprocess.run(command('prepare',k,mode),check=True)
        for fold in range(7):
            for k in (3,7):
                if fold>=k:continue
                out,_=paths(k,mode)
                jobs.append(dict(name=f'{mode}_k{k}_fold{fold}',memory_mib=7168,
                    progress=out/f'branches/fold{fold}/progress.json',command=command('train',k,mode,fold=fold)))
        train_queue(jobs,LOGS,root,concurrency)
        jobs=[dict(name=f'{mode}_capture_k{k}_fold{f}',memory_mib=7168,command=command('capture',k,mode,fold=f))
              for k in (3,7) for f in range(k)]
        queue(jobs,LOGS,root,'capture',concurrency=2)
        for k in (3,7):
            for task in range(8):subprocess.run(command('fit',k,mode,task=task),check=True)
        for split in ('val','test'):
            for k in (3,7):subprocess.run(command('eval',k,mode,split=split),check=True)
        write_json(root/'run_status.json',dict(status='complete',mode=mode,finished_at=time.time(),folds=[3,7]))
    except Exception as e:
        write_json(root/'run_status.json',dict(status='failed',error=repr(e),time=time.time()));raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','train','capture','fit','eval','run'])
    p.add_argument('--k',type=int,choices=[3,7],default=3)
    p.add_argument('--mode',choices=['smoke','formal'],required=True)
    p.add_argument('--fold',type=int,default=0);p.add_argument('--task',type=int,default=0)
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--concurrency',type=int,choices=[1,2,3],default=3)
    a=p.parse_args();configure(a.k)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    if a.action=='run':run(a.mode,a.concurrency)
    elif a.action=='prepare':prepare(a.k,a.mode)
    elif a.action=='train':train(a.k,a.mode,a.fold)
    elif a.action=='fit':fit(a.k,a.mode,a.task)
    elif a.action=='eval':evaluate(a.k,a.mode,a.split)
    elif a.action=='capture':
        out,_=paths(a.k,a.mode)
        from multi_lane.track_a.runner import set_seed
        set_seed(1,True)
        for task in range(1,8):capture.capture(out,out/f'branches/fold{a.fold}',SOURCE/a.mode,a.fold,'train',task,a.mode,None,64,2)

if __name__=='__main__':main()
