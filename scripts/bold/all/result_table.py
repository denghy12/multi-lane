"""Render validated BoLD score tables directly from the two-population CSV."""
import csv
import math
import sys
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont

from .common import ROOT,SIZES,BASELINES,VAL,read

METHODS=[('joint','Joint'),('emotionclip_ft','EmotionCLIP-FT'),('benet_ft','BENet-FT'),
         ('emot_net_ft','EMOT-Net-FT'),('emot_net_ccim_ft','EMOT-Net\n+CCIM-FT'),
         ('cocoer_ft','CocoER-FT'),('er','ER'),('prs','PRS'),('derpp','DER++'),('krt','KRT'),
         ('agcn','AGCN'),('finetune','Fine-Tuning'),('ewc','EWC'),('lwf','LwF'),('csc','CSC'),
         ('l3a','L3A'),('multi_lane','MULTI-LANE'),('ours','Ours')]
PROTOCOLS=[('b5c3','B5-C3'),('b10c4','B10-C4'),('b6c5','B6-C5'),('b8c6','B8-C6')]
REPLAY={'er','prs','derpp','krt'}
KEYS=['Last_mAP','cF1','oF1','Avg_mAP']


def scores(final):
    expected={(p,m) for p,_ in PROTOCOLS for m in list(BASELINES)+['ours']}|{('joint26','ours')}
    assert {m for m,_ in METHODS}==set(BASELINES)|{'joint','ours'}
    tables={'cumulative':{},'all_val':{}}
    with (ROOT/'results.csv').open() as f:
        for r in csv.DictReader(f):
            p,m=r['protocol'],r['method']
            group=r['population']
            dst=tables[group]
            assert (p,m) in expected and (p,m) not in dst
            metrics=read(ROOT/'formal'/p/m/'metrics.json')[group]
            stages=metrics['stages']
            assert len(stages)==len(SIZES[p])==int(r['stages'])
            assert [s['samples'] for s in stages]==(VAL[p] if group=='cumulative' else [1153]*len(stages))
            assert int(r['persons'])==stages[-1]['samples']
            values=[stages[-1][k] for k in ['mAP','cF1','oF1']]
            if p!='joint26':
                values.append(sum(x['mAP'] for x in stages)/len(stages))
            else:
                assert not r['Avg_mAP']
            for key,num in zip(KEYS,values):
                assert math.isfinite(num) and 0<=num<=100 and abs(float(r[key])-num)<1e-7
            dst[p,m]=[f'{x:.1f}' for x in values]+(['-'] if p=='joint26' else [])
    for table in tables.values():
        assert expected-set(table)==(set() if final else {('b8c6','ours')})
    return tables


@lru_cache(None)
def face(size,bold):
    return ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',size*2)


def draw(table,group,final):
    blue='#4472C4'
    dark='#0E1726'
    a,b,col=278,150,112
    first=a+b
    w=first+16*col
    rows=[72 if m=='emot_net_ccim_ft' else 47 for m,_ in METHODS]
    h=170+sum(rows)
    canvas=Image.new('RGB',((w+24)*2,(h+78)*2),'white')
    plot=ImageDraw.Draw(canvas)
    def box(x,y,width,height,color):
        plot.rectangle(((x+12)*2,(y+12)*2,(x+12+width)*2,(y+12+height)*2),fill=color)
    def line(x,y,x1,y1,width=2,color=dark):
        plot.line(((x+12)*2,(y+12)*2,(x1+12)*2,(y1+12)*2),fill=color,width=width*2)
    def text(x,y,width,height,label,size=24,bold=False,color=dark,left=False):
        font=face(size,bold)
        l,t,r,bt=plot.multiline_textbbox((0,0),label,font=font,spacing=5)
        assert r-l<=(width-4)*2 and bt-t<height*2,(label,r-l,width)
        px=2*(12+x)+(24 if left else (width-(r-l)/2))
        py=2*(12+y)+height-(bt-t)/2
        plot.multiline_text((px-l,py-t),label,font=font,spacing=5,fill=color)
    box(0,0,w,170,blue)
    box(first,76,w-first,47,'#CED6EB')
    box(first,123,w-first,47,'#E9EDF6')
    text(0,0,a,170,'Method',25,True,'white')
    text(a,0,b,170,'Memory',24,True,'white')
    for j,(_,title) in enumerate(PROTOCOLS):
        x=first+j*4*col
        text(x,0,4*col,76,'BoLD '+title,31,True,'white')
        text(x,76,3*col,47,'Last',24,True)
        text(x+3*col,76,col,47,'Avg.',24,True)
        for c,k in enumerate(['mAP','cF1','oF1','mAP']):
            text(x+c*col,123,col,47,k,24,True)
    y=170
    for i,((m,label),rh) in enumerate(zip(METHODS,rows)):
        box(0,y,w,rh,'#CFD7EB' if i%2==0 else '#E8ECF6')
        text(0,y,a,rh,label,23,True,left=True)
        text(a,y,b,rh,'20/class' if m in REPLAY else '0',23)
        for j,(p,_) in enumerate(PROTOCOLS):
            x=first+j*4*col
            key=('joint26','ours') if m=='joint' else (p,m)
            if key not in table:
                box(x,y,col*4,rh,'#FFF0CE')
                text(x,y,col*4,rh,'Pending',22,True,'#835009')
                continue
            for c,val in enumerate(table[key]):
                if c:
                    line(x+c*col,y,x+c*col,y+rh,1,'#FFFFFF')
                text(x+c*col,y,col,rh,val,25,m=='ours')
        line(0,y,w,y)
        y+=rh
    for x in [0,a,first]+[first+4*col*i for i in range(1,5)]:
        line(x,0,x,h)
    for c in range(1,16):
        if c%4:
            line(first+c*col,76 if c%4==3 else 123,first+c*col,170)
    for y in [76,123]:
        line(first,y,w,y)
    line(0,0,w,0)
    line(0,h,w,h)
    total=sum(len(SIZES[p]) for p,m in table)
    status=f'{len(table)}/69 results    |    {total}/375 stages'
    cohort='cumulative, final n = 1,122' if group=='cumulative' else 'all persons, n = 1,153'
    text(0,h,w,54,f'BoLD Validation    |    {cohort}    |    seed 1    |    scores in %    |    {status}    |    Joint evaluated once across all 26 classes',20,False,'#314668',True)
    dest=ROOT/('BoLD_'+group+('_final.png' if final else '_progress.png'))
    tmp=dest.with_suffix('.part')
    canvas.save(tmp,'PNG')
    tmp.replace(dest)
    print(dest,len(table),total,flush=True)


if __name__=='__main__':
    assert sys.argv[1] in ('final','progress')
    final=sys.argv[1]=='final'
    for group,table in scores(final).items():
        draw(table,group,final)
