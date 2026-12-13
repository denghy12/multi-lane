"""Replay benchmark checkpoints under the saved B8-C6 perturbations. No fitting."""
import argparse
from contextlib import ExitStack
from itertools import islice
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from scripts.emotic.paper_heatmaps import OUT, ROOT, VIEWS, perturb

DEST = OUT/'v2'
SCHEDULE = (8,6,6,6)
BENCH = Path('../emotic_benchmark_runs/seed1_42_20261211/runs')
ASSETS = Path('../CODE_DDP-benchmark-cocoer-ft/pretrained')
TOWERS = Path('../CODE_DDP-benchmark-cocoer-gpu-preprocess')


def native(person):
    split, tail = str(person).split(':', 1)
    return f'emotic:{split}:cvpr_emotic/'+tail.replace('#person=', ':person=')


def model_for(method, checkpoint):
    from clip import clip
    from multi_lane.track_a.openai_clip_loader import sha256_file
    from scripts.emotic.run_r1_frozen_cross_view import input_paths
    obj = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert obj['completed_task_id'] == 3 and tuple(obj.get('head_sizes',obj.get('task_sizes')))==SCHEDULE
    heads = None
    if method == 'cocoer_ft':
        from benchmarks.emotic_mlcil.methods.cocoer_ft.model import CocoERFTModel, NativeResNet50GridEncoder
        from benchmarks.emotic_mlcil.methods.cocoer_ft.method import _CLIPRN50ImageEncoder
        cache = ASSETS/'cocoer/emotic_head_boxes_v0.1.json'
        assert sha256_file(cache) == obj['head_box_cache_sha256']
        heads = json.loads(cache.read_text())['entries']
        vis = clip.load(str(ASSETS/'clip/RN50.pt'), device='cpu',jit=False)[0].visual.float()
        model = CocoERFTModel(26, *(NativeResNet50GridEncoder() for _ in range(3)),
                              _CLIPRN50ImageEncoder(vis))
        model.restore_heads(SCHEDULE)
    else:
        vis = clip.load(str(input_paths().clip_checkpoint),device='cpu',jit=False)[0].visual.float()
        if method == 'krt':
            from benchmarks.emotic_mlcil.methods.krt.model import KRTModel, CLIPVisualPatchEncoder
            model = KRTModel(CLIPVisualPatchEncoder(vis),512,384,8)
            model.restore_tasks(SCHEDULE)
        else:
            from benchmarks.emotic_mlcil.methods.l3a.model import L3AModel
            model = L3AModel(vis,512,4096)
            model.restore_analytic(SCHEDULE)
    model.load_state_dict(obj['model'],strict=True)
    return model.cuda().eval().requires_grad_(False), heads


@torch.no_grad()
def replay(method, split, cases, smoke):
    sys.path.insert(0,str(TOWERS.resolve()))
    from benchmarks.emotic_mlcil.methods.cocoer_ft.gpu_preprocess import CocoERGPUPreprocessor
    from src.helper_functions.emotic_loader import EMOTIC
    from multi_lane.track_a import runner
    transform = runner.build_transforms()[1]
    preprocess = CocoERGPUPreprocessor(torch.device('cuda'),seed=1)
    folder, = (BENCH/f'b8c6_{method}').glob('**/seed1/checkpoints/task3.pth')
    model, heads = model_for(method,folder)
    if split=='test':
        ref = torch.load(folder.parents[1]/'scores/task3_scores.pt',map_location='cpu',weights_only=False)
        ids = {v:i for i,v in enumerate(ref['sample_ids'])}
    dest = DEST/('smoke' if smoke else split)/method
    dest.mkdir(parents=True,exist_ok=True)
    for case in cases:
        with np.load(case) as d:
            image, boxes, c = Image.fromarray(d['image']), d['boxes'], int(d['c'])
            people, body, gt = list(map(native,d['ids'])),d['body'], d['gt']
        # All targets use the identical source image and occlusion coordinates across methods.
        if smoke:
            boxes = boxes[:3]
        n = len(people)
        if heads:
            geometry = torch.tensor([[EMOTIC._valid_bbox(image,b,'body'),
                                      EMOTIC._valid_bbox(image,heads[p],'head')]
                                     for b,p in zip(body,people)],dtype=torch.float32)
        seq = perturb(image, boxes)
        results = []
        while batch := list(islice(seq,16//n if heads else 16)):
            m = len(batch)
            if heads:
                images = [torch.from_numpy(np.array(im)).permute(2,0,1).contiguous()
                          for im in batch for _ in people]
                sizes = torch.tensor([image.size[::-1]]*(m*n))
                views, box = preprocess(images,geometry.repeat(m,1,1),sizes,train=False)
                with torch.autocast('cuda'):
                    z = model(views.float().cuda(),box.float().cuda())['logits'].float().reshape(m,n,-1)
            else:
                pixels = torch.stack([transform(im) for im in batch]).cuda()
                with torch.autocast('cuda',enabled=method=='krt'):
                    out = model(pixels)
                logits = out['logits'] if method=='krt' else out
                z = logits.float()[:,None,:].expand(-1,n,-1)
            results.append(z[:,:,c].cpu().numpy())
        logits = np.concatenate(results)
        assert logits.shape==(len(boxes)+1,n) and np.isfinite(logits).all()
        expected = np.full(n,np.nan)
        if split=='test':
            idx = [ids[p] for p in people]
            np.testing.assert_array_equal(gt,ref['targets'][idx].numpy())
            expected = ref['scores'][idx,c].numpy()
            np.testing.assert_allclose(expit(logits[0]),expected,rtol=0,atol=.006)
        print(method,case.stem,expit(logits[0]),expected,flush=True)
        np.savez_compressed(dest/case.name,logits=logits,expected=expected,boxes=boxes,ids=people,c=c)


def shortlist(split, limit):
    with np.load(ROOT/'b8c6'/f'{split}_predictions/task3.npz') as z:
        scores,gt,ids = expit(z['corrected']),z['targets'].astype(bool),z['sample_ids']
        face = z['reliable']
    # Balance categories and include unavailable faces. Never select individual attention heads.
    chosen = {}
    for rank in range(len(gt)):
        for c in (16,1,0,17,20,14,13,15,11,23,2,22,7,18,19,4):
            if rank >= len(gt):
                break
            rows = np.flatnonzero(gt[:,c] & (scores[:,c]>.43))
            rows = rows[np.argsort(-scores[rows,c])]
            if rank>=len(rows):
                continue
            i = rows[rank]
            key = ids[i].partition('#person=')[0]
            chosen.setdefault(key,(str(ids[i]),c,float(scores[i,c]),bool(face[i])))
            if len(chosen)==limit:
                return chosen
        if rank>=limit:
            break
    return chosen


@torch.no_grad()
def scan(split,limit,smoke):
    from multi_lane.track_a import runner
    runner.TASK_SIZES = SCHEDULE
    from scripts.emotic import d9_full_train_oof_partition as partition
    partition.FOLDS = 7
    from scripts.emotic import d9_vi_schedules as vs
    from scripts.emotic.d9_attention_capture import observe
    from scripts.emotic.d9_signed_flip_capture import model_inputs
    from scripts.emotic.d9_image_gate_extract import OriginalImages
    from scripts.emotic.run_d9_relation_training import load_evaluation_model
    from scripts.emotic.run_r1_frozen_cross_view import input_paths
    model = load_evaluation_model(vs.SOURCE/'b8c6/formal/branches/full',3).eval().requires_grad_(False)
    selected = shortlist(split,limit)
    data = OriginalImages(input_paths(),split,np.array([],str),np.array([],bool),False,
                          original_ids=sorted(selected))
    dest = DEST/('smoke' if smoke else split)/'selector'
    dest.mkdir(parents=True,exist_ok=True)
    tasks = np.repeat(np.arange(4),SCHEDULE)
    for start in range(0,len(data.names),16):
        records = []
        for k in range(start,min(start+16,len(data.names))):
            name,full,people,faces,mask = data[k]
            pid,c,prob,valid = selected[name]
            row = data.sample_ids.index(pid)
            j = data.rows[k].index(row)
            assert bool(mask[j])==valid
            records.append((torch.stack([full,people[j],faces[j]]),valid,tasks[c],pid,c,prob,
                            data.body_bboxes[row]))
        batch = torch.stack([r[0] for r in records])
        pixels = {v:batch[:,i].cuda() for i,v in enumerate(VIEWS)}
        inputs = model_inputs(pixels,torch.tensor([r[1] for r in records]).cuda())
        reads = {v:{} for v in VIEWS}
        with torch.autocast('cuda'), ExitStack() as stack:
            for v in VIEWS:
                branch = model.branches[v]
                stack.enter_context(patch.object(branch,'_lane_block',observe(branch._lane_block,reads[v])))
            model(inputs,all_seen=True,sample_branch_only=True,independent_branches=True)
        for i,(pixel,valid,t,pid,c,prob,body) in enumerate(records):
            a = torch.stack([reads[v][t][i] for v in VIEWS]).cpu().numpy().reshape(3,14,14)
            np.testing.assert_allclose(a.sum((1,2)),1.,atol=2e-6)
            rgb = pixel.permute(0,2,3,1).numpy()*runner.CLIP_IMAGE_STD+runner.CLIP_IMAGE_MEAN
            np.savez_compressed(dest/f'{start+i:03d}.npz',attention=a,face=valid,person=pid,body=body,
                                name=runner.CLASS_ORDER[c],task=t,score=prob,views=np.uint8(np.clip(rgb*255+.5,0,255)))
        print('selector',split,start,len(records),flush=True)


EXAMPLES = (327,169,67,71,45,152,250,63,181,178,134,86)


@torch.no_grad()
def extra(split,worker,workers):
    from multi_lane.track_a import runner
    runner.TASK_SIZES = SCHEDULE
    from scripts.emotic import d9_full_train_oof_partition as partition
    partition.FOLDS = 7
    from scripts.emotic import d9_vi_schedules as vs, paper_heatmaps as source
    source.runner,source.vs = runner,vs
    dest = DEST/split/'extra'
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT/'b8c6'/f'{split}_predictions/task3.npz') as data:
        archive = dict(data)
    cases = {}
    for i in range(worker,len(EXAMPLES),workers):
        code = EXAMPLES[i]
        with np.load(DEST/split/'selector'/f'{code:03d}.npz') as d:
            pid = str(d['person'])
            cases[50+i] = dict(person=pid,image=pid.partition('#person=')[0],
                               emotion=list(runner.CLASS_ORDER).index(str(d['name'])))
    ref = source.baseline_ref() if split=='test' else None
    engine = source.Engine(split,[item['image'] for item in cases.values()])
    for i,case in cases.items():
        engine.case(case,archive,ref,.08,False,dest/f'run_{i:02d}.npz')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('method',choices=['l3a','krt','cocoer_ft','selector','extra'])
    p.add_argument('split',choices=['val','test'])
    p.add_argument('--limit',type=int,default=240)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--ids',nargs='+',type=int)
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1)
    if args.method=='extra':
        extra(args.split,args.worker,args.workers)
    elif args.method=='selector':
        scan(args.split,4 if args.smoke else args.limit,args.smoke)
    else:
        files = sorted((OUT/args.split).glob('run_*.npz'))
        files += sorted((DEST/args.split/'extra').glob('run_*.npz'))
        if args.ids:
            files = [f for f in files if int(f.stem.split('_')[-1]) in args.ids]
        assert files
        replay(args.method,args.split,files[:1] if args.smoke else files,args.smoke)


if __name__=='__main__':
    main()
