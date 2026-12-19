"""Lossless, label-free TRAIN pixel cache. No changes to worker assignment or RNG."""
from pathlib import Path
import os
import struct
from multiprocessing import get_context
import time

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from scripts.emotic.d9_fair_partition import ROOT, build_joint_source, input_paths, read, sha, digest

CACHE=ROOT/'pixels'
VIEWS=('full','person','face')
WH=(224,224)
N=224*224*3


def key(source):
    return digest(dict(code=sha(Path(__file__)),ids=list(map(str,source.sample_ids)),
                       transforms={k:repr(v) for k,v in source.transforms_by_view.items()}))


class Cached(torch.utils.data.Dataset):
    def __init__(self,src):
        self.s=src
        self.train=src.transforms_by_view['full'][0]
        self.local=[transforms.Compose(src.transforms_by_view[k][0].transforms[2:]) for k in VIEWS[1:]]
        for k in VIEWS[1:]:
            train,evidence=src.transforms_by_view[k]
            assert repr(train.transforms[:2])==repr(evidence.transforms[:2])
            assert isinstance(train.transforms[1],transforms.Resize)

    def __len__(self):
        return len(self.s)

    def __getitem__(self,i):
        src=self.s
        with (CACHE/f'{i}.bin').open('rb') as fp:
            width,height=struct.unpack('<II',fp.read(8))
            full=Image.frombytes('RGB',(width,height),fp.read(width*height*3))
            person,face=(Image.frombytes('RGB',WH,fp.read(N)) for _ in range(2))
            evidence=torch.from_numpy(np.fromfile(fp,dtype='<f4',count=3*N).reshape(3,3,224,224))
        data=dict(full=self.train(full),person=self.local[0](person),face=self.local[1](face))
        data.update({'evidence_'+v:x for v,x in zip(VIEWS,evidence)})
        data['evidence_face_reliable']=torch.tensor(src.face_reliable[i],dtype=torch.bool)
        data['face_training_valid']=torch.tensor(src.face_training_valid[i],dtype=torch.bool)
        y=torch.zeros(len(src.classes),dtype=torch.long)
        y[src.targets[i]]=1
        return data,y


def pack(i):
    src=cache.s
    with Image.open(src.file_paths[i]) as original:
        full=original.convert('RGB')
    person=src._crop_person(full,src.body_bboxes[i])
    face=src._crop_face(full,i)
    path=CACHE/f'{i}.bin'
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as fp:
        fp.write(struct.pack('<II',*full.size))
        fp.write(full.tobytes())
        for v,crop in zip(VIEWS[1:],(person,face)):
            local=transforms.Compose(src.transforms_by_view[v][0].transforms[:2])(crop)
            assert local.mode=='RGB' and local.size==WH
            fp.write(local.tobytes())
        for v,crop in zip(VIEWS,(full,person,face)):
            signal=src.transforms_by_view[v][1](crop)
            fp.write(signal.numpy().tobytes())
    tmp.replace(path)
    torch.random.default_generator.manual_seed(100000+i)
    initial=torch.get_rng_state()
    begin=time.monotonic()
    a,y=src[i]
    t=time.monotonic()-begin
    after=torch.get_rng_state()
    torch.set_rng_state(initial)
    begin=time.monotonic()
    b,z=cache[i]
    u=time.monotonic()-begin
    assert torch.equal(torch.get_rng_state(),after)
    assert torch.equal(y,z) and a.keys()==b.keys()
    for k in a:
        assert torch.equal(a[k],b[k]),(i,k)
    return t,u,path.stat().st_size


def fast_source(src):
    meta=CACHE/'ready.json'
    if not meta.is_file():
        return src
    info=read(meta)
    if info['key']!=key(src) or info['speedup']<=1:
        return src
    print('lossless input cache active',info,flush=True)
    return Cached(src)


if __name__=='__main__':
    from multi_lane.track_a.r1_crossvit_experiment import write
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source=build_joint_source(input_paths(),'train')
    CACHE.mkdir(parents=True,exist_ok=True)
    if (CACHE/'ready.json').exists():
        assert read(CACHE/'ready.json')['key']==key(source)
    else:
        cache=Cached(source)
        with get_context('fork').Pool(10) as pool:
            results=list(pool.imap_unordered(pack,range(len(source)),chunksize=16))
        normal,fast,size=np.sum(results,axis=0)
        info=dict(key=key(source),checked=len(results),bytes=int(size),speedup=normal/fast)
        print('CPU augmentation parity',info,flush=True)
        if normal>fast:
            write(CACHE/'ready.json',info)
