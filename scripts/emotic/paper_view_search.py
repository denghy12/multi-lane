"""Search intact task-level Selector reads for context, action and expression examples."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.special import expit

from multi_lane.track_a import runner
from scripts.emotic.paper_heatmaps import OUT, ROOT, VIEWS
from scripts.emotic.paper_comparison import SCHEDULE

DEST = OUT/'v3'


def inputs(split):
    from scripts.emotic.d9_image_gate_extract import OriginalImages
    from scripts.emotic.run_r1_frozen_cross_view import input_paths
    with np.load(ROOT/'b8c6'/f'{split}_predictions/task3.npz') as z:
        keep = z['reliable'].astype(bool)
        ids = z['sample_ids'][keep]
        targets = z['targets'][keep].astype(bool)
        scores = expit(z['corrected'][keep])
    names = sorted({p.partition('#person=')[0] for p in ids})
    data = OriginalImages(input_paths(), split, np.array([],str), np.array([],bool),
                          False, original_ids=names)
    lookup = {p:i for i,p in enumerate(data.sample_ids)}
    rows = [lookup[p] for p in ids]
    assert all(data.face_reliable[r] for r in rows)
    return data,ids,targets,scores,rows


def read_image(data,i):
    with Image.open(data.image_root/data.sample_ids[i].partition(':')[2].partition('#person=')[0]) as im:
        full = im.convert('RGB')
    return full,data._crop_person(full,data.body_bboxes[i]),data._crop_face(full,i)


def pixels(data,images):
    return torch.stack([data.transforms[v](im) for v,im in zip(VIEWS,images)])


@torch.no_grad()
def capture(data,ids,rows,folder,smoke):
    from scripts.emotic import d9_vi_schedules as vs
    from scripts.emotic.d9_attention_capture import observe
    from scripts.emotic.d9_signed_flip_capture import model_inputs
    from scripts.emotic.run_d9_relation_training import load_evaluation_model
    model = load_evaluation_model(vs.SOURCE/'b8c6/formal/branches/full',3).eval().requires_grad_(False)
    blocks = []
    if smoke:
        rows = rows[:16]
    for start in range(0,len(rows),16):
        batch = torch.stack([pixels(data,read_image(data,i)) for i in rows[start:start+16]])
        x = model_inputs({v:batch[:,k].cuda() for k,v in enumerate(VIEWS)},
                         torch.ones(len(batch),dtype=torch.bool,device='cuda'))
        reads = {v:{} for v in VIEWS}
        with torch.autocast('cuda'), ExitStack() as stack:
            for v in VIEWS:
                branch = model.branches[v]
                stack.enter_context(patch.object(branch,'_lane_block',observe(branch._lane_block,reads[v])))
            model(x,all_seen=True,sample_branch_only=True,independent_branches=True)
        a = torch.stack([torch.stack([reads[v][t] for v in VIEWS],1) for t in range(4)],1)
        blocks.append(a.float().cpu().numpy().reshape(-1,4,3,14,14))
        if start%256==0:
            print(start,len(rows),flush=True)
    a = np.concatenate(blocks)
    np.testing.assert_allclose(a.sum((-1,-2)),1.,atol=2e-6)
    assert np.isfinite(a).all() and a.min()>=0
    if smoke:
        print('smoke',a.shape)
    else:
        np.savez_compressed(folder/'reads.npz',attention=a,ids=ids)
        print('complete',a.shape)


def project(coords,box):
    # Center-padding transform for ranking only. Geometry never changes the displayed weights.
    x,y,r,b = box
    w,h = r-x,b-y
    side = max(w,h)
    return (np.array(coords).reshape(-1,2)-[x,y]+[(side-w)//2,(side-h)//2])*14/side


def rank(data,ids,targets,scores,rows,maps):
    tasks = np.repeat(np.arange(4),SCHEDULE)
    result = []
    for i,r in enumerate(rows):
        rec = data.face_records[r]
        body = np.array(data.body_bboxes[r],float)
        x,y,u,v = body
        dx,dy = (u-x)*data.person_crop_margin,(v-y)*data.person_crop_margin
        box = np.array([max(0,np.floor(x-dx)),max(0,np.floor(y-dy)),
                        min(rec['image_width'],np.ceil(u+dx)),min(rec['image_height'],np.ceil(v+dy))])
        fl,fr = project(rec['face_bbox'],box)
        key = np.array(rec['face_keypoints'])[[0,1,3,4]]
        points = project(key,rec['face_crop_bbox'])
        points = np.vstack([points,points[2:].mean(0)])
        for t in np.unique(tasks[targets[i]]):
            choices = np.flatnonzero(targets[i] & (tasks==t))
            c = choices[np.argmax(scores[i,choices])]
            a = maps[i,t].reshape(3,196)
            h = -(a*np.log(a+1e-25)).sum(1)/np.log(196)
            peaks = a.max(1)
            xy = np.array([a.argmax(1)%14,a.argmax(1)//14]).T+.5
            gap = min(h[0]-h[1],h[0]-h[2])
            ratio = min(peaks[1:])/peaks[0]
            dist = np.linalg.norm(points-xy[2],axis=1).min()
            face_gap = np.linalg.norm(np.maximum(0,np.maximum(fl-xy[1],xy[1]-fr)))
            valid_action = face_gap>.35 and xy[1,1]>fl[1]
            edge = min(xy[1:].min(),14-xy[1:].max())
            focus = min(peaks[1:])/max(peaks[1:])
            score = (h[0]+gap+.35*(h[0]-h[1])+.04*np.log(ratio)+.045*focus
                     -.038*dist+.09*valid_action-.08*(edge<1)+.008*min(4,face_gap))
            result.append(dict(id=f'{i:04d}-{t}',person=str(ids[i]),name=runner.CLASS_ORDER[c],
                               task=int(t),prob=float(scores[i,c]),entropy=h.tolist(),peak=peaks.tolist(),
                               gap=float(gap),ratio=float(ratio),distance=float(dist),offface=bool(valid_action),
                               quality=float(score)))
    return sorted(result,key=lambda x:-x['quality'])


def display_field(weights, sigma, size=224):
    """Draw each patch's mass with the same Gaussian kernel, in patch units."""
    if sigma == 0:
        return weights
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError('Expected a nonnegative finite sigma')
    n = weights.shape[-1]
    centers = (np.arange(size)+.5)*n/size
    distance = centers[:,None]-(np.arange(n)+.5)
    kernel = np.exp(-.5*(distance/sigma)**2)
    # Only interpolate the spatial dimensions. All three views share the display scale.
    return kernel @ weights @ kernel.T


def panel(data,rows,maps,m,sigma=0.):
    from scripts.emotic.paper_panels import heat
    i,t = map(int,m['id'].split('-'))
    r = rows[i]
    ims = read_image(data,r)
    pixel = pixels(data,ims)
    rgb = pixel.permute(0,2,3,1).numpy()*runner.CLIP_IMAGE_STD+runner.CLIP_IMAGE_MEAN
    rgb = np.uint8(np.clip(rgb*255+.5,0,255))
    a = display_field(maps[i,t],sigma,rgb.shape[1])
    return [np.array(ims[0])]+[heat(im,w,a.max()) for im,w in zip(rgb,a)],data.body_bboxes[r]


def sheets(data,rows,maps,records,folder):
    for start in range(0,len(records),20):
        canvas = Image.new('RGB',(1040,1370),'white')
        draw = ImageDraw.Draw(canvas)
        for j,m in enumerate(records[start:start+20]):
            left,top = j%2*520,j//2*137
            views,body = panel(data,rows,maps,m)
            for k,view in enumerate(views):
                im = Image.fromarray(view)
                if k==0:
                    ImageDraw.Draw(im).rectangle(tuple(body),outline='#00ffd5',width=max(2,im.width//110))
                im.thumbnail((127,111))
                canvas.paste(im,(left+k*129,top))
            desc = f"{m['id']} {m['name']}  {m['prob']:.2f}  H {np.round(m['entropy'],2)}"
            draw.text((left+1,top+113),desc,fill='black')
        canvas.save(folder/f'sheet_{start:03d}.jpg',quality=92)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('split',choices=['val','test'])
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--capture',action='store_true')
    p.add_argument('--count',type=int,default=120)
    p.add_argument('--ids',nargs='+')
    p.add_argument('--name',default='selector')
    p.add_argument('--labels',action='store_true')
    p.add_argument('--sigma',type=float,default=0.,help='Display only, in patch units. Zero keeps bilinear rendering.')
    args = p.parse_args()
    runner.TASK_SIZES = SCHEDULE
    from scripts.emotic import d9_full_train_oof_partition as partition
    partition.FOLDS = 7
    torch.set_num_threads(1)
    torch.manual_seed(1)
    folder = DEST/args.split
    folder.mkdir(parents=True,exist_ok=True)
    data,ids,targets,scores,rows = inputs(args.split)
    if args.capture or args.smoke:
        capture(data,ids,rows,folder,args.smoke)
        if args.smoke:
            return
    with np.load(folder/'reads.npz') as raw:
        np.testing.assert_array_equal(raw['ids'],ids)
        maps = raw['attention']
    if args.ids:
        from scripts.emotic.paper_panels import render_panels
        records = json.loads((folder/'ranking.json').read_text())
        by_id = {r['id']:r for r in records}
        batch = []
        for key in args.ids:
            m = by_id[key]
            idx,task = map(int,key.split('-'))
            assert ids[idx]==m['person'] and m['task']==task
            views,box = panel(data,rows,maps,m,args.sigma)
            if args.sigma:
                m = dict(m,display_sigma_patches=args.sigma,statistics='original weights')
            batch.append((views,box,m))
        render_panels(batch,('Original','Full','Person','Face'),folder/args.name,
                      att=True,clean=True,show_names=args.labels)
        return
    ranking = rank(data,ids,targets,scores,rows,maps)
    (folder/'ranking.json').write_text(json.dumps(ranking,indent=1))
    selected = [m for m in ranking if m['gap']>0 and m['ratio']>1]
    print('eligible',len(selected),'of',len(ranking),flush=True)
    sheets(data,rows,maps,selected[:args.count],folder)


if __name__=='__main__':
    main()
