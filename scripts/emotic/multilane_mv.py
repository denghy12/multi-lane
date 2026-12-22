"""Native MULTI-LANE on two independent local views. Reuse the paired scene run."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.model import MultiLaneModel
from multi_lane.track_a.openai_clip_loader import load_openai_clip_visual, sha256_file
from multi_lane.track_a.r1_crossvit import compact
from multi_lane.track_a.r1_crossvit_experiment import read, write, single_thread_worker
from multi_lane.track_a.runner import (TASK_SIZES, LabelView, set_seed, task_indices,
    fit_calibration_indices, compute_training_loss, build_optimizer_groups)
from scripts.emotic.d9_equal_update_sampler import EqualUpdateSampler
from scripts.emotic.d9_sample_training import describe_cohort
from scripts.emotic.run_d9_relation_training import save_atomic
from scripts.emotic.run_r1_frozen_cross_view import input_paths

ROOT = Path('output/multilane_mv/seed1')
SCENE = Path('../multi-lane-main-d9-full-adapter-bce/output/d9_full_adapter_bce/seed1/no_adapter/formal')
MATCH = Path('../multi-lane-main-d9-k7-nocvc/output/d9_k7_nocvc/seed1/b5nocvc/formal/branches/full')
CLIP_SHA = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'


def native_model():
    set_seed(1, tf32=True)
    ck = input_paths().clip_checkpoint
    if sha256_file(ck) != CLIP_SHA or tuple(TASK_SIZES) != (5,3,3,3,3,3,3,3):
        raise ValueError('Wrong CLIP or schedule')
    model = MultiLaneModel(load_openai_clip_visual(ck), TASK_SIZES, num_selectors=10,
                           num_prompts=10, num_prompt_layers=5, normalize='pre-head',
                           adapter_mode='disabled').float().cuda()
    model.assert_visual_frozen()
    assert model.adapter_bank is None and model.selector_conditioner is None
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 689178
    return model


class ResizeLocal(Dataset):
    def __init__(self, source, rows, view):
        self.s, self.rows, self.view = source, rows, view
        self.resize = transforms.Compose(source.transforms_by_view[view][0].transforms[:2])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        s, j = self.s, self.rows[i]
        with Image.open(s.file_paths[j]) as f:
            rgb = f.convert('RGB')
        crop = s._crop_person(rgb, s.body_bboxes[j]) if self.view == 'person' else s._crop_face(rgb, j)
        return np.array(self.resize(crop)), np.array(rgb.size)


class LocalTrain(Dataset):
    """Cache deterministic resize only. Replay discarded views' RNG draws in order."""
    def __init__(self, source, rows, view):
        self.s, self.view = source, view
        self.slot = {j:i for i,j in enumerate(rows)}
        ops = source.transforms_by_view['full'][0].transforms
        self.rrc = ops[0]
        assert isinstance(self.rrc, transforms.RandomResizedCrop)
        assert isinstance(ops[1], transforms.RandomHorizontalFlip)
        self.body = transforms.Compose(source.transforms_by_view['person'][0].transforms[2:])
        self.face = transforms.Compose(source.transforms_by_view['face'][0].transforms[2:])
        self.pixels = np.empty((len(rows),224,224,3), dtype=np.uint8)
        self.sizes = np.empty((len(rows),2), dtype=np.int32)
        start = 0
        for pix, sizes in DataLoader(ResizeLocal(source, rows, view), batch_size=64, num_workers=4):
            self.pixels[start:start+len(pix)] = pix.numpy()
            self.sizes[start:start+len(pix)] = sizes.numpy()
            start += len(pix)
        assert start == len(rows)
        # Check pixel identity and all RNG draws against the actual three-view loader.
        with torch.random.fork_rng(devices=[]):
            for i in np.linspace(0,len(rows)-1,min(32,len(rows)),dtype=int):
                j = rows[i]
                state = torch.get_rng_state()
                original, y = source[j]
                after = torch.get_rng_state()
                torch.set_rng_state(state)
                (x, valid), labels = self[j]
                assert torch.equal(original[view],x) and torch.equal(y,labels)
                assert valid == bool(original['face_training_valid']) and torch.equal(after, torch.get_rng_state())
        print(view, 'verified original crop and RNG; train rows', len(rows), flush=True)

    def __len__(self):
        return len(self.s)

    def __getitem__(self, j):
        slot = self.slot[j]
        w,h = map(int,self.sizes[slot])
        # Only dimensions are needed by get_params, not scene pixels.
        self.rrc.get_params(torch.empty(1).expand(3,h,w), self.rrc.scale, self.rrc.ratio)
        torch.rand(1)
        image = Image.fromarray(self.pixels[slot])
        # Discarding the body transform still draws jitter/flip randomness for Face.
        body = self.body(image)
        if self.view == 'person':
            x = body
            torch.rand(1)
        else:
            x = self.face(image)
        y = torch.zeros(len(self.s.classes), dtype=torch.long)
        y[self.s.targets[j]] = 1
        return (x, bool(self.s.face_training_valid[j])), y


def check_old(before, after, task):
    k = sum(TASK_SIZES[:task])
    for name, a in before.items():
        b = after[name]
        if name.startswith('prompts.'):
            a,b = a[:,:task], b[:,:task]
        elif name == 'selectors':
            a,b = a[:task], b[:task]
        elif name.startswith('head.'):
            a,b = a[:k], b[:k]
        if not torch.equal(a,b):
            raise ValueError('Old parameters moved: '+name)


def train(view, smoke):
    out = ROOT / ('smoke' if smoke else 'formal') / view
    out.mkdir(parents=True,exist_ok=True)
    batch, epochs, tasks = (8,1,2) if smoke else (64,30,8)
    cfg = dict(view=view,seed=1,batch=batch,epochs=epochs,tasks=tasks,lr=.0125,wd=0,
               optimizer='Adam',scheduler='CosineAnnealingLR',precision='bf16',clip=CLIP_SHA,
               loss='legacy_full_zero',adapter=False,cvc=False,folds=0)
    src = build_joint_source(input_paths(),'train')
    all_rows = []
    for t in range(tasks):
        rows,_ = fit_calibration_indices(src, task_indices(t),0.)
        if describe_cohort(src,rows,task_indices(t)) != read(MATCH/'cohorts'/f'task{t}.json')['branch']:
            raise RuntimeError('Training sample IDs, positives or face masks differ')
        all_rows.append(rows[:16] if smoke else rows)
    write(out/'config.json',cfg)
    dataset = LocalTrain(src, sorted(set().union(*all_rows)),view)
    model = native_model()
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unsupported')
    for t,rows in enumerate(all_rows):
        final = out/f'task{t}.pth'
        resume = out/'recovery.pth'
        model.activate_task(t)
        if final.exists():
            load_state(model,final,t,cfg)
            continue
        before = compact(model)
        params, adapters, groups = build_optimizer_groups(model,0.)
        assert not adapters
        optim = torch.optim.Adam(groups,lr=.0125,weight_decay=0.)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=epochs)
        hist = []
        if resume.exists():
            state = torch.load(resume,map_location='cpu',weights_only=False)
            if state['task'] == t:
                load_state(model,resume,t,cfg)
                hist = state['history']
                optim.load_state_dict(state['optimizer'])
                scheduler.load_state_dict(state['scheduler'])
        ref = read(MATCH/'history'/f'task{t}.json')['epochs']
        classes = task_indices(t)
        data = LabelView(dataset,rows,classes)
        for ep in range(len(hist)+1,epochs+1):
            start = time.monotonic()
            seed = 1+10000*t+ep
            set_seed(seed, tf32=True)
            gen = torch.Generator().manual_seed(seed)
            sampler = EqualUpdateSampler(len(rows),len(rows),batch,gen,1+10000*t,ep)
            loader = DataLoader(data,batch_size=batch,sampler=sampler,generator=gen,num_workers=2,
                                worker_init_fn=single_thread_worker,pin_memory=True,prefetch_factor=3)
            model.train()
            loss_sum, n, valid_n, updates = 0.,0,0,0
            for (image,valid), y in loader:
                n += len(y)
                valid_n += int(valid.sum())
                x, y = image.cuda(non_blocking=True),y.cuda(non_blocking=True)
                if view == 'face' and not valid.any():
                    continue
                optim.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z = model.current_all_logits(x)
                    if view == 'face':
                        mask = valid.cuda()
                        z,y = z[mask],y[mask]
                    loss = compute_training_loss(z,y,classes,1.,'legacy_full_zero')
                torch.autograd.backward(loss,inputs=params)
                norms = torch.stack(torch._foreach_norm([p.grad for p in params]))
                if not torch.isfinite(norms).all() or not torch.isfinite(loss):
                    raise FloatingPointError((view,t,ep,updates))
                optim.step()
                loss_sum += loss.item()
                updates += 1
            if n != len(rows) or not updates:
                raise ValueError('Missing examples or empty epoch')
            if not smoke:
                r = ref[ep-1]
                if sampler.audit!=r['sampling'] or valid_n!=r['valid_face'] or n!=r['examples']:
                    raise ValueError('Unmatched shuffle, face flags or sample count')
            row = dict(task=t,epoch=ep,people=n,valid_face=valid_n,updates=updates,
                       empty_face_batches=len(loader)-updates,lr=optim.param_groups[0]['lr'],
                       loss=loss_sum/updates,seconds=time.monotonic()-start,
                       order=sampler.audit['sequence_sha256'])
            hist.append(row)
            scheduler.step()
            st = dict(task=t,config=cfg,model=compact(model),history=hist)
            check_old(before,st['model'],t)
            save_atomic(resume,dict(**st,optimizer=optim.state_dict(),scheduler=scheduler.state_dict()))
            write(out/'progress.json',row)
            print(json.dumps(row),flush=True)
        save_atomic(final,dict(task=t,config=cfg,model=compact(model),history=hist))
        write(out/f'task{t}.json',dict(history=hist,sha256=sha256_file(final)))
    write(out/'complete.json',dict(tasks=tasks,epochs=epochs,view=view))


def load_state(model,path,task,cfg):
    payload = torch.load(path,map_location='cpu',weights_only=False)
    assert payload['task']==task and payload['config']==cfg
    msg = model.load_state_dict(payload['model'],strict=False)
    assert not msg.unexpected_keys and all(k.startswith('visual_encoder.') for k in msg.missing_keys)
    model.restore_task(task)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('view',choices=['person','face'])
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    train(args.view,args.smoke)
