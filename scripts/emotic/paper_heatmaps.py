"""B8-C6 seed 1. Qualitative inspection only. No training or metric selection."""
import argparse
import copy
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFilter
from scipy.special import expit
import torch
from torch.nn import functional as F

OUT = Path('output/paper_heatmaps')
BASE = Path('../emotic_benchmark_runs/seed1_42_20261211/runs/b8c6_multi_lane/attemptfill/'
            'benchmarks/emotic_b8c6_v0.1/A/MULTI-LANE/seed1')
ROOT = Path('../multi-lane-main-d9-vi-schedules/output/d9_vi_schedules/seed1')
VIEWS = ('full', 'person', 'face')


def shortlist(data, limit):
    y = data['targets'].astype(bool)
    a, b = (expit(data[k]) for k in ('original', 'corrected'))
    people = {}
    for i, key in enumerate(data['inverse']):
        people.setdefault(int(key), []).append(i)
    pool = {k: [] for k in ('pair', 'face', 'missing', 'miss', 'false_positive')}
    for im, rows in people.items():
        if len(rows) > 4:
            continue
        for i in rows:
            for c in np.flatnonzero(y[i]):
                gain = b[i,c] - a[i,c]
                if b[i,c] > .45:
                    key = 'face' if data['reliable'][i] else 'missing'
                    pool[key].append((gain + .18*b[i,c], i, c))
                if a[i,c] >= .5 > b[i,c]:
                    pool['miss'].append((-gain, i, c))
                for j in rows:
                    if i != j and not y[j,c]:
                        margin = b[i,c] - b[j,c]
                        if margin > .18:
                            pool['pair'].append((margin + .65*(margin-a[i,c]+a[j,c]), i, c))
            for c in np.flatnonzero(~y[i] & (a[i]<.5) & (b[i]>=.5)):
                pool['false_positive'].append((b[i,c]-a[i,c], i, c))
    result, seen = [], set()
    for kind, values in pool.items():
        counts = {}
        for score, i, c in sorted(values, reverse=True):
            key = data['image_ids'][data['inverse'][i]]
            if key in seen or counts.get(c,0) >= max(2, limit//3):
                continue
            result.append(dict(kind=kind, image=str(key), person=str(data['sample_ids'][i]),
                               emotion=int(c), rank=float(score)))
            seen.add(key)
            counts[c] = counts.get(c,0)+1
            if sum(counts.values()) == limit:
                break
    return result


def windows(size, step):
    w, h = size
    side = round(.20*min(size))
    stride = max(1, round(step*min(size)))
    def positions(n):
        return np.rint(np.linspace(0, n-side, int(np.ceil((n-side)/stride))+1)).astype(int)
    return np.array([(x,y,x+side,y+side) for y in positions(h) for x in positions(w)])


def perturb(image, boxes):
    blur = image.filter(ImageFilter.GaussianBlur(radius=min(image.size)*.04))
    yield image
    for box in boxes:
        masked = image.copy()
        masked.paste(blur.crop(tuple(box)), tuple(box))
        yield masked


def baseline_ref():
    d = torch.load(BASE/'scores/task3_scores.pt', map_location='cpu', weights_only=False)
    return {p.replace('emotic:test:cvpr_emotic/', 'test:').replace(':person=', '#person='): s.numpy()
            for p,s in zip(d['sample_ids'], d['scores'])}


class Engine:
    def __init__(self, split, names):
        from multi_lane.track_a import openai_clip_model
        from multi_lane.track_a.model import MultiLaneModel
        from scripts.emotic.d9_image_gate_extract import OriginalImages
        from scripts.emotic.d9_cocoer_vi_teacher import ContextImages
        from scripts.emotic.run_d9_relation_training import load_evaluation_model
        from scripts.emotic.run_r1_frozen_cross_view import input_paths
        paths = input_paths()
        vs.ROOT = ROOT
        vs.teacher.ROOT = ROOT/'b8c6'
        vs.teacher.FITS = vs.teacher.ROOT/'teachers'
        vs.teacher.VARIANTS = {'strict':'align'}
        vs.teacher.task_indices = lambda t: vs.columns('b8c6', t)
        self.run = vs.Run('b8c6')
        self.data = OriginalImages(paths, split, np.array([],str), np.array([],bool), False,
                                   original_ids=sorted(set(names)))
        self.tr = ContextImages(None, []).transform
        self.bt = runner.build_transforms()[1]
        print('Preprocessing', self.data.transforms, flush=True)
        self.student = load_evaluation_model(self.run.src/'branches/full',3).requires_grad_(False)
        state = torch.load(BASE/'checkpoints/task3.pth', map_location='cpu', weights_only=False)
        self.base = MultiLaneModel(copy.deepcopy(self.student.branches['full'].visual_encoder),
                                   (8,6,6,6)).cuda().eval().requires_grad_(False)
        self.base.load_state_dict(state['model'])
        self.base.restore_task(3)
        jit = torch.jit.load(str(paths.clip_checkpoint), map_location='cpu').eval()
        self.clip = openai_clip_model.build_model(jit.state_dict()).float().eval().requires_grad_(False).cuda()
        self.gates = {}
        for t in range(4):
            stage, heads = self.run.capture(split, t)
            old, new = [vs.gates.build(*(torch.from_numpy(h) for h in heads),1.) for _ in range(2)]
            old.load_state_dict(self.run.original(t))
            path = self.run.out/'fit'/f'task{t}.pt'
            vs.require_digest(path, vs.read(path.with_suffix('.json'))['sha256'])
            new.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            self.gates[t] = stage, heads, old.eval(), new.eval()

    def forward(self, images, rows, task, capture):
        from scripts.emotic.d9_attention_capture import observe
        from scripts.emotic.d9_signed_flip_capture import model_inputs
        data = self.data
        n, m = len(rows), len(images)
        person = [data._crop_person(im, data.body_bboxes[i]) for im in images for i in rows]
        face = [data._crop_face(im, i) for im in images for i in rows]
        flags = torch.tensor([data.face_reliable[i] for i in rows]*m, dtype=torch.bool)
        owners = torch.arange(m).repeat_interleave(n)
        stack = lambda tr, ims: torch.stack([tr(im) for im in ims]).cuda()
        pixels = {v: stack(data.transforms[v], ims) for v,ims in zip(VIEWS,(images,person,face))}
        pixels['full'] = pixels['full'][owners]
        reads, cls = {v:{} for v in VIEWS}, {}
        def tap(v):
            def hook(_, args):
                cls[v] = args[0][:,task].float().cpu()
            return hook
        with torch.autocast('cuda'), ExitStack() as hooks:
            baseline = self.base.seen_logits(stack(self.bt,images)).float().cpu()[owners]
            for v in VIEWS:
                branch = self.student.branches[v]
                hooks.callback(branch.head.register_forward_pre_hook(tap(v)).remove)
                if capture:
                    hooks.enter_context(patch.object(branch,'_lane_block',observe(branch._lane_block,reads[v])))
            self.student(model_inputs(pixels, flags.cuda()), all_seen=True,
                         sample_branch_only=True, independent_branches=True)
        feat = torch.stack([cls[v] for v in VIEWS],1)
        if capture:
            self.att = torch.stack([reads[v][task] for v in VIEWS],1)[:n].cpu().numpy().reshape(n,3,14,14)
            np.testing.assert_allclose(self.att.sum((2,3)), 1., atol=2e-6)
            self.pixels = torch.stack([pixels[v][:n] for v in VIEWS],1).cpu().numpy()
        encoded = F.normalize(self.clip.encode_image(stack(self.tr,images+person+face)),dim=-1).cpu()
        x = torch.cat([encoded[owners],encoded[m:m+m*n],encoded[m+m*n:]*flags[:,None],flags[:,None]],dim=1)
        q = vs.teacher.deploy('strict',task,x)
        source, heads, old, new = self.gates[task]
        stage = replace(source, cls=feat, roster_reliable=flags, roster_inverse=owners,
                        score_rows=torch.arange(n*m), reliable=flags, inverse=owners,
                        image_ids=np.arange(m), roster_ids=np.arange(n*m), counts=np.full(m,n))
        a = old.forward_prepared(old.prepare(stage))[0].numpy()
        b = new.forward_prepared(self.run.corrected(stage,new,heads,q))[0].numpy()
        return np.stack([baseline[:,vs.columns('b8c6',task)].numpy(),a,b],axis=1).reshape(m,n,3,-1)

    def case(self, case, archive, ref, step, smoke, path):
        key, c = case['image'], case['emotion']
        task = next(t for t in range(4) if c in vs.columns('b8c6',t))
        col = c - vs.columns('b8c6',task)[0]
        rows = self.data.rows[self.data.names.index(key)]
        ids = [self.data.sample_ids[i] for i in rows]
        ix = [list(archive['sample_ids']).index(p) for p in ids]
        with Image.open(self.data.image_root/key.partition(':')[2]) as im:
            image = im.convert('RGB')
        boxes = windows(image.size, step)
        if smoke:
            boxes = boxes[:3]
        seq = perturb(image, boxes)
        from itertools import islice
        result = []
        while batch := list(islice(seq,max(1,16//len(rows)))):
            result.append(self.forward(batch, rows, task, not result)[:,:,:,col])
        z = np.concatenate(result)
        expected = np.stack([[ref[p][c] if ref else np.nan for p in ids],
                             expit(archive['original'][ix,c]),expit(archive['corrected'][ix,c])],axis=1)
        print(path.name,ids,runner.CLASS_ORDER[c],expit(z[0]).round(4),expected.round(4),flush=True)
        np.testing.assert_allclose(expit(z[0])[:,1:],expected[:,1:],atol=.006,rtol=0)
        if ref:
            np.testing.assert_allclose(expit(z[0])[:,0],expected[:,0],atol=.006,rtol=0)
        assert np.isfinite(z).all()
        np.savez_compressed(path, ids=ids, name=runner.CLASS_ORDER[c], task=task, target=ids.index(case['person']),
                            names=runner.CLASS_ORDER, gt=archive['targets'][ix], c=c, flags=archive['reliable'][ix],
                            body=np.array([self.data.body_bboxes[i] for i in rows]), pixels=self.pixels,
                            attention=self.att, boxes=boxes, logits=z, expected=expected, image=np.asarray(image))


def main():
    global vs, runner
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['select','smoke','run'])
    parser.add_argument('split', choices=['val','test'])
    parser.add_argument('--limit', type=int, default=10)
    parser.add_argument('--step', type=float, default=.08)
    parser.add_argument('--ids', type=int, nargs='+')
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    from multi_lane.track_a import runner
    runner.TASK_SIZES = (8,6,6,6)
    from scripts.emotic import d9_full_train_oof_partition as partition
    partition.FOLDS = 7
    from scripts.emotic import d9_vi_schedules as vs
    torch.set_num_threads(1)
    torch.manual_seed(1)
    with np.load(ROOT/'b8c6'/f'{args.split}_predictions/task3.npz') as f:
        archive = dict(f)
    dest = OUT/args.split
    dest.mkdir(exist_ok=True, parents=True)
    manifest = dest/'cases.json'
    if args.mode == 'select':
        cases = shortlist(archive,args.limit)
        manifest.write_text(json.dumps(cases,indent=2))
        print('Selected',len(cases),args.split)
        return
    cases = json.loads(manifest.read_text())
    jobs = args.ids or list(range(len(cases)))
    jobs = jobs[args.worker::args.workers]
    if args.mode == 'smoke':
        jobs = jobs[:1]
    if not jobs:
        return
    ref = baseline_ref() if args.split == 'test' else None
    with torch.no_grad():
        engine = Engine(args.split,[cases[i]['image'] for i in jobs])
        for i in jobs:
            path = dest/f'{args.mode}_{i:02d}.npz'
            engine.case(cases[i],archive,ref,args.step,args.mode=='smoke',path)


if __name__ == '__main__':
    main()
