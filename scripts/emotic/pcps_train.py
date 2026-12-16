"""Paired eight-way B5-C3 visual training. Holdout identity comes from the original K7 run."""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import deque

import numpy as np
from PIL import Image
import torch

from multi_lane.track_a.d9_joint_data import JointEMOTIC
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES, set_seed
from multi_lane.track_a.pcps import FULL
from scripts.emotic import d9_full_train_oof_partition as partition
partition.FOLDS = 7
from scripts.emotic import d9_stack_protocol_train as stack
from scripts.emotic import run_d9_relation_training as train
from scripts.emotic.d9_tenfold_prefetch import move, record
from scripts.emotic.d9_full_train_oof_stage1 import write_identity
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.run_r1_frozen_cross_view import input_paths

BASE = Path('output/pcps_b5c3/seed1')
ARCHIVE = Path('../multi-lane-main-d9-vi-repair/output/d9_vi_repair/seed1')
K7 = Path('../multi-lane-main-d9-fold-count/output/d9_fold_count_eight/seed1/k7/formal')
stack.SCHEDULES['pcps'] = TASK_SIZES


def conditions(split):
    path = ARCHIVE / 'features' / f'{split}.npz'
    digest = read(path.with_suffix('.json'))['sha256']
    require_digest(path, digest)
    with np.load(path, allow_pickle=False) as a:
        ids, crops = a['ids'].tolist(), a['crops']
    if (len(set(ids)) != len(ids) or crops.shape != (len(ids), 2, 512) or
            not np.isfinite(crops).all() or not np.all(crops[:, 0].any(1))):
        raise ValueError('Malformed frozen local conditions')
    return dict(zip(ids, crops)), digest


def decode(path):
    with Image.open(path) as img:
        rgb = img.convert('RGB')
    return rgb.size, rgb.tobytes()


def prepare():
    source = JointEMOTIC(input_paths(), 'train')
    manifest = read(K7/'folds.json')
    if manifest['n_folds'] != 7 or manifest['task_sizes'] != list(TASK_SIZES):
        raise ValueError('Expected original B5-C3 K7 manifest')
    manifest['protocol'] = 'pcps'
    write_identity(BASE/'formal/folds.json', manifest)
    out = BASE/'rgb'
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(set(str(p) for p in source.file_paths))
    if (out/'index.json').exists():
        meta = read(out/'index.json')
        assert sorted(meta['files']) == paths and (out/'train.rgb').stat().st_size == meta['size']
        return
    index = {}
    with ThreadPoolExecutor(max_workers=14) as pool, (out/'train.tmp').open('wb') as stream:
        for start in range(0, len(paths), 96):
            group = paths[start:start+96]
            for name, (size, data) in zip(group, pool.map(decode, group)):
                index[name] = [stream.tell(), len(data), size]
                stream.write(data)
        size = stream.tell()
    (out/'train.tmp').replace(out/'train.rgb')
    write_identity(out/'index.json', dict(files=index, size=size))
    print('Shared RGB decode cache',len(paths),size,flush=True)


class CachedTrain(JointEMOTIC):
    def __init__(self, inputs, cache):
        super().__init__(inputs, 'train')
        table, self.condition_sha = conditions('train')
        self.conditions = torch.from_numpy(np.stack([table[p] for p in self.sample_ids]))
        np.testing.assert_array_equal(self.conditions[:, 1].numpy().any(1), self.face_reliable)
        self.cache = None
        if cache:
            self.cache = read(BASE/'rgb/index.json')['files']
            self.fd = os.open(BASE/'rgb/train.rgb', os.O_RDONLY)

    def __getitem__(self, i):
        path = str(self.file_paths[i])
        if self.cache is None:
            with Image.open(path) as photo:
                full = photo.convert('RGB')
        else:
            offset, length, size = self.cache[path]
            full = Image.frombytes('RGB',tuple(size),os.pread(self.fd,length,offset))
        crops = (full, self._crop_person(full, self.body_bboxes[i]), self._crop_face(full,i))
        images = {v: self.transforms_by_view[v][0](x) for v,x in zip(('full','person','face'),crops)}
        images['condition'] = self.conditions[i]
        images['evidence_face_reliable'] = torch.tensor(self.face_reliable[i],dtype=torch.bool)
        images['face_training_valid'] = torch.tensor(self.face_training_valid[i],dtype=torch.bool)
        target = torch.zeros(len(self.classes), dtype=torch.long)
        target[self.targets[i]] = 1
        return images, target


class Lookahead:
    """Enqueue real augmented batches as they become ready. Never wait to fill an entire queue."""
    def __init__(self, loader, depth):
        self.loader, self.depth = loader, depth

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        batches = iter(self.loader)
        stream = torch.cuda.Stream()
        def fetch():
            cpu = next(batches, None)
            if cpu is None:
                return None
            with torch.cuda.stream(stream):
                batch = move(cpu, stream)
                event = torch.cuda.Event()
                event.record()
            return batch, event

        # One producer thread owns the loader. The CUDA copy stream overlaps compute.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = deque(pool.submit(fetch) for _ in range(min(self.depth, len(self))))
            for i in range(len(self)):
                batch, event = pending.popleft().result()
                if i+self.depth < len(self):
                    pending.append(pool.submit(fetch))
                torch.cuda.current_stream().wait_event(event)
                record(batch, torch.cuda.current_stream())
                yield batch


def smoke(inputs):
    source = CachedTrain(inputs,True)
    ref = JointEMOTIC(inputs, 'train')
    for i in [0,17,319,2088]:
        set_seed(4,False)
        cached, y = source[i]
        set_seed(4,False)
        raw, truth = ref[i]
        assert torch.equal(y,truth)
        for k in ('full','person','face'):
            torch.testing.assert_close(cached[k],raw[k],rtol=0,atol=0)
    selected = np.flatnonzero(source.face_training_valid)[:8]
    data = [source[i] for i in selected]
    batch = {k: torch.stack([row[0][k] for row in data]) for k in data[0][0]}
    labels = torch.stack([row[1] for row in data]).float()
    cfg = dict(seed=1, mode='sample_full', branches_only=True, epochs=30,
               micro_batch_size=8, pcps=True, branches=train.branch_configs(inputs),
               clip_checkpoint=str(inputs.clip_checkpoint))
    for v in ('person','face'):
        cfg['branches'][v].update(r1_kind='native',r1_frozen_mode=None)
    set_seed(1,False)
    model = train.make_model(cfg)
    inputs_gpu = {k:v.cuda() for k,v in batch.items()}
    model.activate_task(0)
    branch = model.branches['full']
    with torch.no_grad():
        raw = branch.encode_lanes(inputs_gpu['full'],False)
        new = model.encode(inputs_gpu)
        for key in FULL:
            torch.testing.assert_close(raw,new[key],rtol=0,atol=1e-6)
    for t in (0,1):
        if t:
            model.activate_task(t)
        pri,ad,opt,sch = train.optimizer_for_task(model,cfg,t)
        classes = train.task_indices(t)
        for _ in range(3):
            train.update_batch(model,(batch,labels[:,list(classes)]),classes,cfg,pri,ad,opt,'bf16',{})
        for k in FULL:
            mod = model.branches[k].pcps[t]
            assert all(p.grad is not None and p.grad.abs().sum()>0 for p in mod.parameters()), k
        with torch.no_grad():
            out = model.encode(inputs_gpu,True)['full']
            if t:
                torch.testing.assert_close(old,out[:,0],atol=2e-5,rtol=2e-5)
                torch.testing.assert_close(out[:,1],model.encode(inputs_gpu)['full'][:,0],atol=2e-5,rtol=2e-5)
                assert not branch.pcps[0].up.weight.requires_grad
            else:
                old = out[:,0].clone()
    state=train.snapshot(model)
    model=train.make_model(cfg)
    train.restore(model,state,1)
    with torch.no_grad():
        torch.testing.assert_close(out,model.encode(inputs_gpu,True)['full'],rtol=0,atol=0)
    print('PASS cache pixel parity / zero query / gradient routing / two tasks / restore')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('arm')
    parser.add_argument('--depth', type=int, default=64)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.arm=='prepare':
        return prepare()
    inputs=input_paths()
    if args.arm=='smoke':
        return smoke(inputs)
    assert args.arm in ['full',*(f'fold{f}' for f in range(7))]
    args.root=BASE/'formal'
    args.protocol='pcps'
    args.mode='formal'
    args.workers=2
    root=args.root/'branches'/args.arm
    if (root/'training_complete.json').exists():
        return
    source=CachedTrain(inputs,True)
    if args.depth:
        train.DataLoader=lambda *a,**kw: Lookahead(torch.utils.data.DataLoader(*a,**kw),args.depth)
    print('GPU',torch.cuda.get_device_name(),'prefetch',args.depth,flush=True)
    try:
        stack.train(args, source, inputs)
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(75)


if __name__=='__main__':
    main()
