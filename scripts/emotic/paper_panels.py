"""Simple, matched panels. Keep numerical provenance and diagnostics outside the figure."""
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

from scripts.emotic.paper_comparison import DEST, OUT, native

SOURCE = Path('../multi-lane-main/datasets/EMOTIC/cvpr_emotic')
LABELS = ('Original', 'L3A', 'KRT', 'CocoER-FT', 'MULTI-LANE', 'Ours')
VIEWS = ('Original','Full','Person','Face')
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':'#131e30'})
# A single continuous transfer function, with cool low values and a bright warm maximum.
PALETTE = np.array([[12,19,102],[15,49,201],[0,180,255],[32,244,204],
                    [255,229,34],[255,107,0],[255,38,5]],float)


def heat(rgb, response, scale):
    # No masks derived from target geometry, best-head selection or peak relocation.
    img = np.asarray(rgb).astype(float)
    h,w = img.shape[:2]
    plane = Image.fromarray(np.asarray(response,dtype='float32'))
    v = np.asarray(plane.resize((w,h),Image.Resampling.BILINEAR))
    r = np.clip(v/max(float(scale),1e-9),0,1)
    colors = np.stack([np.interp(r,[0,.13,.27,.40,.57,.76,1],col) for col in PALETTE.T],axis=2)
    alpha = r[:,:,None]
    result = img*(.39-.16*alpha)+colors*(.52+.32*np.sqrt(alpha))
    return np.clip(result,0,255).astype(np.uint8)


def original(pid):
    relative = pid.partition(':')[2].partition('#person=')[0]
    with Image.open(SOURCE/relative) as im:
        return np.asarray(im.convert('RGB'))


def selector(split,code):
    with np.load(DEST/split/'selector'/f'{int(code):03d}.npz') as data:
        d = dict(data)
    pid = str(d['person'])
    n = 3 if d['face'] else 2
    raw = d['attention'][:n]
    # Each view is shown in its own processed input coordinates.
    panels = [original(pid)]+[heat(d['views'][j],a,a.max()) for j,a in enumerate(raw)]
    meta = dict(code=code,person=pid,name=str(d['name']),task=int(d['task']),face=bool(d['face']),
                view_peaks=raw.max((1,2)).tolist(),score=float(d['score']))
    return panels,d['body'],meta


def rank(d):
    # Rank examples by concentration in every available view. Retain all spatial weights.
    a = d['attention'][:3 if d['face'] else 2].reshape(-1,196)
    maxima = a.argmax(1)
    border = np.minimum.reduce([maxima//14,13-maxima//14,maxima%14,13-maxima%14])
    top = np.sort(a,axis=1)[:,-5:].sum(1)
    return float(top.min()+.45*top.mean()-.15*(border==0).sum())


def comparison(split,code,common=False):
    idx,_,row = code.partition('.')
    name = f'run_{int(idx):02d}.npz'
    root = OUT/split if int(idx)<50 else DEST/split/'extra'
    with np.load(root/name) as f:
        d = dict(f)
    j = int(row) if row else int(d['target'])
    raw = []
    for method in ('l3a','krt','cocoer_ft'):
        with np.load(DEST/split/method/name) as b:
            np.testing.assert_array_equal(d['boxes'],b['boxes'])
            assert int(b['c'])==int(d['c']) and native(d['ids'][j])==b['ids'][j]
            raw.append(b['logits'][:,j])
    raw.extend([d['logits'][:,j,k] for k in (0,2)])
    z = np.stack(raw,axis=1)
    boxes = d['boxes']
    w,h = d['image'].shape[1],d['image'].shape[0]
    xs,ys = np.unique(boxes[:,0]),np.unique(boxes[:,1])
    np.testing.assert_array_equal(boxes[:,:2],np.array([(x,y) for y in ys for x in xs]))
    side = boxes[0,2]-boxes[0,0]
    xs = xs+side/2
    ys = ys+side/2
    gx,gy = np.meshgrid(np.interp(np.arange(w)+.5,xs,np.arange(len(xs))),
                        np.interp(np.arange(h)+.5,ys,np.arange(len(ys))))
    from scipy.ndimage import map_coordinates
    response = np.maximum(0,z[:1]-z[1:]).reshape(len(ys),len(xs),-1)
    peaks = response.max((0,1))
    scales = np.full_like(peaks,peaks.max()) if common else peaks
    images = [d['image']]
    for k in range(len(raw)):
        m = map_coordinates(response[:,:,k],(gy,gx),order=1,mode='nearest')
        images.append(heat(d['image'],m,scales[k]))
    meta = dict(code=code,person=str(d['ids'][j]),name=str(d['name']),positive=bool(d['gt'][j,d['c']]),
                gt=d['names'][d['gt'][j].astype(bool)].tolist(),face=bool(d['flags'][j]),
                scores=dict(zip(LABELS[1:],expit(z[0]).tolist())),peaks=peaks.tolist(),
                scale=scales.tolist(),windows=len(boxes))
    return images,d['body'][j],meta


def contact(split,kind):
    att = kind=='selector'
    if att:
        ranked = []
        for path in sorted((DEST/split/'selector').glob('*.npz')):
            with np.load(path) as a:
                ranked.append((rank(a),path.stem))
        codes = [k for _,k in sorted(ranked,reverse=True)]
    else:
        codes = [p.stem[-2:] for p in sorted((DEST/split/'cocoer_ft').glob('run_*.npz'))]
    cols = 2 if att else 1
    width = 109 if att else 154
    width_row = width*(4 if att else 6)
    dest = DEST/split/'contact'
    dest.mkdir(exist_ok=True)
    for start in range(0,len(codes),cols*10):
        canvas = Image.new('RGB',(cols*width_row,1210),'white')
        draw = ImageDraw.Draw(canvas)
        for i,code in enumerate(codes[start:start+cols*10]):
            views,body,m = (selector if att else comparison)(split,code)
            left,top = (i%cols)*width_row,(i//cols)*121
            for k,view in enumerate(views):
                im = Image.fromarray(view)
                if k==0:
                    ImageDraw.Draw(im).rectangle(tuple(body),outline='#00ffd5',width=max(2,im.width//110))
                im.thumbnail((width-3,97))
                canvas.paste(im,(left+k*width,top))
            desc = '' if att else ' '.join(f'{v:.2f}' for v in m['scores'].values())
            draw.text((left+1,top+99),f"{code}  {m['name']}  {desc}",fill='black')
        canvas.save(dest/f'{kind}_{start:03d}.jpg',quality=92)


def render(split,codes,kind,common=False,clean=False):
    att = kind=='selector'
    data = [(selector(split,c) if att else comparison(split,c,common)) for c in codes]
    labels = VIEWS if att else LABELS
    suffix = '_shared' if common else '_clean' if clean and not att else ''
    render_panels(data, labels, DEST/(kind+suffix), att=att, clean=clean)


def render_panels(data, labels, dest, *, att=False, clean=False, show_names=True):
    n = len(data)
    width = 2.3*len(labels)
    heights = [2.22 if att else min(2.24,2.26*im[0].shape[0]/im[0].shape[1]) for im,_,_ in data]
    line = .29 if not clean else .08
    height = .39+sum(heights)+n*line
    fig = plt.figure(figsize=(width,height),facecolor='white')
    for k,label in enumerate(labels):
        fig.text((k+.5)/len(labels),1-.18/height,label,ha='center',va='center',
                 fontsize=13,weight='bold' if k==0 or label=='Ours' else 'medium')
    top = .39
    for i,(panels,box,m) in enumerate(data):
        for k in range(len(labels)):
            x = (k+.5)/len(labels)
            y = 1-(top+heights[i])/height
            ax = fig.add_axes([(2.3*k+.025)/width,y,2.25/width,heights[i]/height])
            ax.set_axis_off()
            if k>=len(panels):
                ax.text(.5,.5,'N/A',transform=ax.transAxes,ha='center',va='center',fontsize=16)
                continue
            ax.imshow(panels[k],interpolation='bilinear')
            if not k:
                l,t,r,b = box
                for color,lw in [('#002833',2.5),('#37ffda',1.6)]:
                    ax.add_patch(Rectangle((l,t),r-l,b-t,fill=False,edgecolor=color,lw=lw))
            if att or clean:
                if not k and show_names:
                    ax.text(.04,.045,m['name'],transform=ax.transAxes,color='white',size=10,
                            va='bottom',bbox=dict(facecolor='#07172d',alpha=.86,pad=2,edgecolor='none'))
            else:
                label = m['name'] if not k else f"{100*m['scores'][labels[k]]:.1f}%"
                fig.text(x,y-.125/height,label,ha='center',va='center',fontsize=11,
                         weight='bold' if k in (0,len(labels)-1) else 'normal')
        top += heights[i]+line
    for ext,dpi in (('png',300),('pdf',155),('jpg',105)):
        fig.savefig(str(dest)+'.'+ext,dpi=dpi,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
    dest.with_suffix('.json').write_text(json.dumps([m for _,_,m in data],indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--split',default='test',choices=['val','test'])
    p.add_argument('--contact',choices=['selector','comparison'])
    p.add_argument('--selector',nargs='+')
    p.add_argument('--comparison',nargs='+')
    args=p.parse_args()
    if args.contact:
        contact(args.split,args.contact)
    if args.selector:
        render(args.split,args.selector,'selector',clean=True)
    if args.comparison:
        render(args.split,args.comparison,'comparison')
        render(args.split,args.comparison,'comparison',common=True)
        render(args.split,args.comparison,'comparison',clean=True)
