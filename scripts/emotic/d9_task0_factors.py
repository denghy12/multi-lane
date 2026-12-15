"""Task 0 Full-only, 2 x 2 x 2 input / sampling / training precision audit."""
import argparse
import hashlib
import itertools
import os
from pathlib import Path
import time
from dataclasses import asdict
import subprocess

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from multi_lane.track_a import runner as r
from multi_lane.track_a.d9_joint_data import build_joint_source
from multi_lane.track_a.r1_crossvit_experiment import read, write, source_runs
from multi_lane.track_a.r1_crossvit import compact
from scripts.emotic.run_r1_frozen_cross_view import input_paths

BASE = Path('output/d9_task0_factors/seed1')
OLD = Path('../emotic_benchmark_runs/multi_lane_main_track_a_v0.1/multi_lane_main_track_a_seed012_20260811_132448/seed1')
D9 = Path('../multi-lane-main-d9-full-adapter-bce/output/d9_full_adapter_bce/seed1')
ARMS = [''.join(x) for x in itertools.product('01', repeat=3)]
COUNTS = {'train': 5353, 'val': 2285, 'test': 3142}
CLASSES = r.task_indices(0)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def init_model():
    r.set_seed(1, True)
    model = r.MultiLaneModel(r.load_openai_clip_visual(input_paths().clip_checkpoint),
                             r.TASK_SIZES, adapter_mode='disabled').float().cuda()
    model.activate_task(0)
    params = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 689178
    return model, digest(b''.join(p.detach().cpu().numpy().tobytes() for p in params))


class FullTransform:
    """Keep original random draws. Auxiliary crops only affect the worker RNG."""
    def __init__(self, norm, joint):
        self.transform = r.build_transforms(norm)[0]
        self.random_ops = []
        if joint:
            refs = source_runs(input_paths().reference_root)
            for v in ('person', 'face'):
                c = read(refs[v] / 'config.json')
                aug = r.build_transforms(c['input_normalization'], c['train_crop_scale'],
                                         **{k: c[k] for k in ('input_mode', 'person_transform_mode',
                                            'person_color_jitter_strength', 'person_color_jitter_probability')})[0]
                for op in aug.transforms:
                    if isinstance(op, (transforms.RandomHorizontalFlip, transforms.RandomApply)):
                        self.random_ops.append(op)
                    elif not isinstance(op, (r.PadToSquare, transforms.Resize, transforms.ToTensor, transforms.Normalize)):
                        raise ValueError(f'Unknown operation in sender transform: {op}')
        self.stub = Image.new('RGB', (2, 2))

    def __call__(self, image):
        x = self.transform(image)
        for op in self.random_ops:
            op(self.stub)  # independent of contents for flip and ColorJitter
        return x


def data(split, norm, joint=False):
    transform = FullTransform(norm, joint) if split == 'train' else r.build_transforms(norm)[1]
    source = r.EMOTIC(str(input_paths().data_root.parent), train=split == 'train', input_mode='full',
                      eval_splits=(split,), transform=transform)
    assert tuple(source.classes) == r.CLASS_ORDER
    view = r.dataset_view(source, CLASSES, include_sample_id=True)
    assert len(view) == COUNTS[split]
    return view


def loader(view, joint=False, epoch=0):
    gen = None
    if epoch and joint:
        r.set_seed(1 + epoch, True)
        gen = torch.Generator().manual_seed(1 + epoch)
    return DataLoader(view, batch_size=64, shuffle=bool(epoch), num_workers=2, generator=gen,
                      pin_memory=True, prefetch_factor=1)


def check_stream():
    """Compare complete batches with the actual three-view dataset and signed reference."""
    actual = r.dataset_view(build_joint_source(input_paths(), 'train'), CLASSES, include_sample_id=True)
    fast = data('train', 'clip', True)
    assert actual.indices == fast.indices
    first = read(D9 / 'first_batch.json')
    for i, (full, live) in enumerate(zip(loader(fast, True, 1), loader(actual, True, 1))):
        x, y, ids = full
        z, t, people = live
        assert ids == people and torch.equal(y, t) and torch.equal(x, z['full'])
        if i == 0:
            assert digest(x.numpy().tobytes()) == first['full_input_sha256']
            assert digest('\n'.join(ids).encode()) == first['sample_ids_sha256']
        if i == 3:
            break
    print('Four batches match original joint pipeline; archived first input and IDs match.', flush=True)


@torch.no_grad()
def evaluate(model, root, split, norm, smoke):
    model.eval()
    ids, ys, probs = [], [], []
    for i, (x, y, names) in enumerate(loader(data(split, norm))):
        with torch.cuda.amp.autocast():
            z = model.seen_logits(x.cuda(non_blocking=True))
        ids.extend(names)
        ys.append(y)
        probs.append(z.float().sigmoid().cpu())
        if smoke and i == 1:
            break
    p, y = torch.cat(probs), torch.cat(ys)
    assert p.isfinite().all() and len(set(ids)) == len(ids)
    result = asdict(r.compute_metrics(0, p, y, .5))
    np.savez_compressed(root / (split + '.npz'), ids=np.asarray(ids), targets=y.numpy(), scores=p.numpy())
    write(root / (split + '.json'), result)
    print(split, result['mAP'], flush=True)
    return result


def fit(phase, arm):
    smoke = phase == 'smoke'
    root = BASE / phase / arm
    root.mkdir(parents=True, exist_ok=False)
    norm = 'clip' if arm[0] == '1' else 'none'
    joint, bf16 = arm[1] == '1', arm[2] == '1'
    model, init = init_model()
    train = data('train', norm, joint)
    params = [model.selectors, *list(model.prompts)]
    optimizer = torch.optim.Adam([{'params': params}, {'params': list(model.head.parameters())}],
                                 lr=.0125, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    scaler = torch.cuda.amp.GradScaler(enabled=not bf16)
    config = dict(phase=phase, arm=arm, normalization=norm, joint_random_stream=joint,
                  train_precision='bf16' if bf16 else 'fp16', eval_precision='fp16', seed=1,
                  init_sha256=init, batch_size=64, workers=2, epochs=1 if smoke else 30,
                  head='pre-head', selectors=10, prompts=10, prompt_layers=5, adapter=False,
                  backbone_sha256=r.OPENAI_VIT_B16_SHA256, classes=r.CLASS_ORDER[:5],
                  loss='legacy_full_zero BCE', optimizer='Adam', lr=.0125, schedule='cosine30',
                  git=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                  gpu=os.environ.get('CUDA_VISIBLE_DEVICES'))
    write(root / 'config.json', config)
    history = []
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        order, pixels, losses, skipped = [], hashlib.sha256(), [], 0
        start = time.monotonic()
        for i, (x, y, ids) in enumerate(loader(train, joint, epoch)):
            order.extend(ids)
            # Recover the original uint8 Full pixels at sparse locations before hashing.
            probe = x[:, :, ::16, ::16]
            if norm == 'clip':
                probe = (probe * torch.tensor(r.CLIP_IMAGE_STD)[None, :, None, None]
                         + torch.tensor(r.CLIP_IMAGE_MEAN)[None, :, None, None])
            pixels.update((probe*255).round().byte().numpy().tobytes())
            if i == 0 and epoch == 1:
                write(root / 'first.json', dict(ids=ids, input_sha=digest(x.numpy().tobytes())))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16 if bf16 else torch.float16):
                logits = model.current_all_logits(x.cuda(non_blocking=True))
                loss = r.compute_training_loss(logits, y.cuda(non_blocking=True), CLASSES, 1., 'legacy_full_zero')
            before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < before)
            losses.append(loss.detach().item())
            if smoke and i == 1:
                break
        if not np.isfinite(losses).all() or len(set(order)) != (128 if smoke else 5353):
            raise ValueError('Invalid loss or training population')
        scheduler.step()
        history.append(dict(epoch=epoch, batches=len(losses), skipped=skipped, seconds=time.monotonic()-start,
                            loss=float(np.mean(losses)), order=digest('\n'.join(order).encode()),
                            pixel_probe=pixels.hexdigest()))
        write(root / 'history.json', history)
        print(arm, epoch, history[-1], flush=True)
    state = compact(model)
    torch.save(state, root / 'task0.pt')
    result = {split: evaluate(model, root, split, norm, smoke) for split in ('val','test')}
    if not smoke and arm in ('000','111'):
        if arm == '000':
            source = torch.load(OLD/'checkpoints/task0.pth', map_location='cpu')['model']
            baseline = [read(OLD/'training_history.json')['0'][-1]['validation_current_mAP'],
                        read(OLD/'task_metrics.json')[0]['mAP']]
        else:
            ref = D9 / 'no_adapter/formal'
            source = torch.load(ref / 'compact_checkpoints/task0.pth', map_location='cpu')['branches']['full']
            baseline = [read(ref / f'evaluation/{s}/task0.json')['metrics']['full']['all']['mAP'] for s in ('val','test')]
        errors = {k: float((v.float()-source[k].float()).abs().max()) for k,v in state.items()}
        write(root/'anchor.json', dict(original_val_test=baseline, max_abs_parameter_errors=errors,
              replay_delta=[result[s]['mAP'] - b for s,b in zip(('val','test'),baseline)]))
    write(root / 'complete.json', dict(scores={s:v['mAP'] for s,v in result.items()},
                                       skipped=sum(row['skipped'] for row in history)))


def audit(phase):
    root = BASE / phase
    scores = {a:read(root/a/'complete.json') for a in ARMS}
    assert len({read(root/a/'config.json')['init_sha256'] for a in ARMS}) == 1
    for stream in '01':
        histories = [read(root/a/'history.json') for a in ARMS if a[1]==stream]
        for rows in zip(*histories):
            assert len({(row['order'],row['pixel_probe']) for row in rows}) == 1
    assert read(root/'000/first.json')['ids'] != read(root/'111/first.json')['ids']
    for split in ('val', 'test'):
        with np.load(root/'000'/(split+'.npz')) as ref:
            for arm in ARMS:
                with np.load(root/arm/(split+'.npz')) as row:
                    for key in ('ids', 'targets'):
                        np.testing.assert_array_equal(ref[key],row[key])
    paired = {}
    for bit, name in enumerate(('clip','stream','bf16')):
        pairs = {}
        for a in ARMS:
            if a[bit]=='0':
                b = a[:bit]+'1'+a[bit+1:]
                pairs[a+'->'+b] = {s:scores[b]['scores'][s]-scores[a]['scores'][s] for s in ('val','test')}
        paired[name] = pairs
    result = dict(scores=scores, paired=paired, anchors={} if phase=='smoke'
                  else {a:read(root/a/'anchor.json') for a in ('000','111')})
    write(root/'summary.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['smoke','formal'])
    parser.add_argument('action', choices=['stream','audit']+ARMS)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.action=='stream':
        check_stream()
    elif args.action=='audit':
        audit(args.phase)
    else:
        fit(args.phase, args.action)
