"""Render actual Selector reads and signed class-specific occlusion measurements."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageDraw
from scipy.special import expit

ROOT = Path('output/paper_heatmaps')
INK = '#142b40'
TEAL = '#007667'
RED = '#b23626'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':INK})


def load(split, code):
    i, _, row = code.partition('.')
    with np.load(ROOT/split/f'run_{int(i):02d}.npz') as raw:
        d = dict(raw)
    j = int(row) if row else int(d['target'])
    z = d['logits'][:,j]
    # Each pixel receives the mean logit change over windows covering it.
    h,w = d['image'].shape[:2]
    acc = np.zeros((h,w,3))
    count = np.zeros((h,w,1))
    for box,delta in zip(d['boxes'],z[0]-z[1:]):
        x,y,r,b = box
        acc[y:b,x:r] += delta
        count[y:b,x:r] += 1
    assert count.min() and len(z)==len(d['boxes'])+1
    raw = acc/count
    change = raw[:,:,2]-raw[:,:,1]
    d.update(maps=raw,change=change,score=expit(z[0]),j=j,code=code,
             scale=np.abs(raw).max(),diff_scale=np.abs(change).max())
    return d


def view(d,v):
    # Invert the exact CLIP normalization used by the student, preserving letterbox padding.
    arr = d['pixels'][d['j'],v].transpose(1,2,0)
    return np.clip(arr*[.26862954,.26130258,.27577711]+[.48145466,.4578275,.40821073],0,1)


def color(img, field, scale, attention=False):
    h,w = img.shape[:2]
    x = np.asarray(Image.fromarray(field.astype('float32')).resize((w,h), Image.Resampling.BILINEAR))
    x = np.clip(x/max(scale,1e-10),-1,1)
    if attention:
        x = np.sqrt(np.maximum(0,x))
        heat = plt.get_cmap('inferno')(x)[:,:,:3]
        alpha = .22+.62*x**.65
    else:
        heat = plt.get_cmap('RdBu_r')(.5+.5*np.sign(x)*np.abs(x)**.45)[:,:,:3]
        alpha = .82*np.abs(x)**.45
    alpha = alpha[:,:,None]
    return np.uint8(np.clip(255*(img*(1-alpha)+heat*alpha),0,255))


def maps(d):
    return [color(d['image']/255., d['maps'][:,:,k],d['scale']) for k in range(3)] + [
            color(d['image']/255.,d['change'],d['diff_scale'])]


def selector(d):
    a = d['attention'][d['j']]
    n = 3 if d['flags'][d['j']] else 2
    return [color(view(d,k),a[k],a[:n].max(),True) for k in range(n)]


def contact(split):
    folder = ROOT/split
    names = sorted(folder.glob('run_*.npz'))
    for start in range(0,len(names),10):
        preview = Image.new('RGB',(1110,120*len(names[start:start+10])),'white')
        draw = ImageDraw.Draw(preview)
        for r,p in enumerate(names[start:start+10]):
            code = p.stem.split('_')[-1]
            d = load(split,code)
            j = d['j']
            orig = Image.fromarray(d['image'])
            ImageDraw.Draw(orig).rectangle(tuple(d['body'][j]),outline='cyan',width=3)
            for k,im in enumerate([orig]+[Image.fromarray(q) for q in maps(d)+selector(d)]):
                im.thumbnail((132,94))
                preview.paste(im,(138*k,120*r))
            cor = np.corrcoef(d['maps'][:,:,1:].reshape(-1,2).T)[0,1]
            draw.text((1,120*r+96),f"{code}.{j} {d['name']} {d['score'].round(3)}   "
                      f"corr {cor:.2f}  diff {d['diff_scale']:.2f}   scale {d['scale']:.2f}",fill='black')
        preview.save(folder/f'contact_{start:02d}.jpg',quality=92)


def original(ax,d):
    ax.imshow(d['image'])
    x,y,r,b = d['body'][d['j']]
    for edge,lw in [('#082e35',3),('#43ffdc',1.7)]:
        ax.add_patch(Rectangle((x,y),r-x,b-y,fill=False,edgecolor=edge,linewidth=lw))


def write(fig,dest):
    for suffix in ['pdf','png']:
        fig.savefig(str(dest)+'.'+suffix,dpi=300 if suffix=="png" else 150,bbox_inches='tight',pad_inches=.09)
    plt.close(fig)
    with Image.open(str(dest)+'.png') as img:
        img.thumbnail((1450,1500))
        img.convert('RGB').save(str(dest)+'_preview.jpg',quality=95)


def text(fig,x,y,s,sz=11,weight='normal',color=INK):
    fig.text(x,y,s,fontsize=sz,fontweight=weight,ha='center',va='center',color=color)


def draw(split, codes, att=False, difference=False, alternative=False):
    data = [load(split,c) for c in codes]
    # Use one scale even across repeated rows of the same source photograph.
    for d in data:
        peers = [q for q in data if q['ids'][0] == d['ids'][0]]
        for k in ('scale','diff_scale'):
            d[k] = max(q[k] for q in peers)
    labels = (['Target person','Full','Person','Face'] if att else
              ['Target person','MULTI-LANE','Visual Fusion','Ours']+(['Ours − Visual'] if difference else [])+['GT'])
    widths = np.ones(len(labels))
    if not att:
        widths[-1] = .73
    widths /= widths.sum()
    centers = widths.cumsum()-widths/2
    n = len(data)
    row = 2.55 if att else 2.14
    height = row*n+.91
    fig = plt.figure(figsize=((10 if att else (13.7 if difference else 11.4)),height))
    for x,label in zip(centers,labels):
        text(fig,x,1-.18/height,label,13,'bold',TEAL if label=='Ours' else INK)
    notes = []
    for i,d in enumerate(data):
        j = d['j']
        positive = bool(d['gt'][j,d['c']])
        name = str(d['name'])
        y = 1-(.40+(i+1)*row)/height
        renders = selector(d) if att else maps(d)[:3+int(difference)]
        for k,x in enumerate(centers):
            if k==len(labels)-1 and not att:
                mid = y+.55*row/height
                text(fig,x,mid+.15/height,name,11,'bold')
                text(fig,x,mid-.13/height,'Labeled' if positive else 'Unlabeled',10)
                if positive and d['score'][2] <= .5:
                    text(fig,x,mid-.41/height,'Miss @ 0.5',10,'bold',RED)
                if not positive and d['score'][2] > .5:
                    text(fig,x,mid-.41/height,'FP @ 0.5',10,'bold',RED)
                continue
            ax = fig.add_axes([x-widths[k]/2+.004,y+.33/height,widths[k]-.008,(row-.38)/height])
            ax.set_axis_off()
            if k==0:
                original(ax,d)
                txt = name if att else 'Target '+chr(65+i)
                if not att and not d['flags'][j]:
                    txt += ' · Face off'
                text(fig,x,y+.17/height,txt,10,'bold')
            elif k>len(renders):
                ax.text(.5,.53,'Unavailable',transform=ax.transAxes,ha='center',fontsize=13,color='#597083')
                ax.text(.5,.41,'Face excluded',transform=ax.transAxes,ha='center',fontsize=10,color='#597083')
            else:
                ax.imshow(renders[k-1])
                if not att:
                    txt = f"{d['score'][k-1]:.3f}" if k<=3 else f"±{d['diff_scale']:.2f} logit"
                    text(fig,x,y+.17/height,txt,11,'bold' if k==3 else 'normal',TEAL if k==3 else INK)
        notes.append(dict(code=d['code'],person=str(d['ids'][j]),emotion=name,task=int(d['task']),
                          gt=[str(s) for s,b in zip(d['names'],d['gt'][j]) if b],
                          face_used=bool(d['flags'][j]),scores=d['score'].tolist(),
                          archived=d['expected'][j].tolist() if split=='test' else None,
                          logit_scale=float(d['scale']),difference_scale=float(d['diff_scale']),
                          windows=len(d['boxes'])))
    if att:
        text(fig,.5,.22/height,'Selector weights at layer 10   ·   Brightness indicates weight   ·   Shared scale within each row',10)
    else:
        text(fig,.5,.28/height,'Red indicates a drop after blurring      •      Blue indicates a rise      •      Same logit scale across the three models per row',10)
        if difference:
            text(fig,.5,.065/height,'The last heatmap shows the difference in occlusion effects on a separate scale.',9)
    folder = ROOT/'alternative' if alternative else ROOT
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/('selector' if att else ('attribution_delta' if difference else 'attribution'))
    write(fig,dest)
    dest.with_suffix('.json').write_text(json.dumps(notes,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',default='test')
    parser.add_argument('--alternative',action='store_true')
    parser.add_argument('--contact',action='store_true')
    parser.add_argument('--selector',nargs='+')
    parser.add_argument('--attribution',nargs='+')
    args = parser.parse_args()
    if args.contact:
        contact(args.split)
    if args.selector:
        draw(args.split,args.selector,True)
    if args.attribution:
        draw(args.split,args.attribution,alternative=args.alternative)
        draw(args.split,args.attribution,difference=True,alternative=args.alternative)
