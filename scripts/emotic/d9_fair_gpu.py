"""Stage-local, detached CLIP sender caches and actual upcoming training batches."""
import os
import queue
import struct
import threading
import time
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from scripts.emotic.d9_fair_pixels import CACHE, Cached, N, WH, VIEWS

MIB=1024*1024


def evidence(i):
    with (CACHE/f'{i}.bin').open('rb') as fp:
        fp.seek(-12*N,2)
        return torch.from_numpy(np.fromfile(fp,dtype='<f4',count=3*N).reshape(3,3,224,224))


class Augmented:
    def __init__(self,src,rows):
        self.src=src
        self.slots={r:j for j,r in enumerate(rows)}

    def __len__(self):
        return len(self.src)

    def __getitem__(self,i):
        s=self.src
        with (CACHE/f'{i}.bin').open('rb') as fp:
            width,height=struct.unpack('<II',fp.read(8))
            full=Image.frombytes('RGB',(width,height),fp.read(width*height*3))
            person,face=(Image.frombytes('RGB',WH,fp.read(N)) for _ in range(2))
        x=dict(full=s.train(full),person=s.local[0](person),face=s.local[1](face),
               slot=torch.tensor(self.slots[i],dtype=torch.long),
               evidence_face_reliable=torch.tensor(s.s.face_reliable[i],dtype=torch.bool),
               face_training_valid=torch.tensor(s.s.face_training_valid[i],dtype=torch.bool))
        y=torch.zeros(len(s.s.classes),dtype=torch.long)
        y[s.s.targets[i]]=1
        return x,y


class Lookahead:
    """Copy as the loader produces real batches, never delay batch 1 to fill a queue."""
    def __init__(self,loader,depth,stream):
        self.loader,self.depth,self.stream=loader,depth,stream

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        it=iter(self.loader)
        pending=queue.Queue(self.depth)
        stream=self.stream
        stop=threading.Event()
        def send(x):
            while not stop.is_set():
                try:
                    pending.put(x,timeout=.5)
                    return
                except queue.Full:
                    pass
        def producer():
            try:
                for x,y in it:
                    if stop.is_set():
                        break
                    with torch.cuda.stream(stream):
                        images={k:(v.cuda(non_blocking=True) if v.ndim==4 else v) for k,v in x.items()}
                        done=stream.record_event()
                    send((images,y,done))
                send(None)
            except BaseException as exc:
                send(exc)
        worker=threading.Thread(target=producer,daemon=True)
        worker.start()
        try:
            while True:
                item=pending.get()
                if isinstance(item,BaseException):
                    raise item
                if item is None:
                    return
                x,y,event=item
                torch.cuda.current_stream().wait_event(event)
                for v in x.values():
                    if v.is_cuda:
                        v.record_stream(torch.cuda.current_stream())
                yield x,y
        finally:
            stop.set()
            worker.join()


class Bank:
    @torch.no_grad()
    def __init__(self,model,rows,budget):
        start=time.monotonic()
        self.rows=rows
        self.branch=model.branches['person']
        assert self.branch.visual_encoder is model.branches['face'].visual_encoder
        assert not any(p.requires_grad for p in self.branch.visual_encoder.parameters())
        self.blocks=list(self.branch.visual_encoder.transformer.resblocks)
        model.train()
        layers=tuple(self.branch.frozen_cross_active_layers)
        assert layers==(8,) and len(rows)>=64 and len(set(rows))==len(rows)
        padded=rows+rows[:(-len(rows))%64]
        e=DataLoader(padded,batch_size=64,num_workers=2,prefetch_factor=1,pin_memory=True,
                     generator=torch.Generator().manual_seed(1),
                     collate_fn=lambda batch:torch.stack([evidence(i) for i in batch],dim=1))
        for j,px in enumerate(e):
            for v in range(3):
                z=self.encode(px[v].cuda(non_blocking=True))
                if v==0 and j==0:
                    assert z.shape==(64,196,768)
                    size=len(rows)*196*768*z.element_size()
                    self.ngpu=min(3,int(budget*MIB//size))
                    self.banks=[torch.empty((len(rows),196,768),dtype=z.dtype,
                                device='cuda' if k<self.ngpu else 'cpu') for k in range(3)]
                    self.mib=self.ngpu*size/MIB
                target=self.banks[v][j*64:(j+1)*64]
                assert target.dtype==z.dtype and torch.isfinite(z).all()
                target.copy_(z[:len(target)])
        # Compare a reshuffle, including the padded final group, to a fresh native forward.
        ids=torch.linspace(0,len(rows)-1,64).long()
        self.lookup(ids,True)
        torch.cuda.empty_cache()
        print('sender_cache',len(rows),str(z.dtype),'gpu_views',self.ngpu,
              'gpu_mib',round(self.mib),'build_seconds',round(time.monotonic()-start,2),flush=True)

    @torch.no_grad()
    def encode(self,image):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.branch._sender_patches(image,self.blocks,{8})[8]

    def direct(self,ids):
        px=torch.stack([evidence(self.rows[i]) for i in ids.tolist()],dim=1)
        return {'evidence_'+v:px[j] for j,v in enumerate(VIEWS)}

    def lookup(self,ids,check=False):
        cuda=ids.cuda(non_blocking=True)
        result={}
        for view,bank in zip(VIEWS,self.banks):
            z=bank.index_select(0,cuda if bank.is_cuda else ids).cuda(non_blocking=True)
            if check:
                px=self.direct(ids)['evidence_'+view].cuda()
                torch.testing.assert_close(z,self.encode(px),rtol=0,atol=0)
            result['sender_'+view]=z
        return result


def install(train,model,source,rows,collate,*,probe=False):
    if not isinstance(source,Cached) or len(rows)<64:
        return source
    free=torch.cuda.mem_get_info()[0]//MIB
    budget=min(4370,free-7000)
    if budget<800:
        print('Using direct sender path: GPU headroom',free,flush=True)
        return source
    cache=Bank(model,rows,budget)
    depth=max(1,min(14,int((budget-cache.mib)//112)))
    print('lookahead_limit',depth,'batches',flush=True)
    original=train.update_batch
    def update(model,batch,classes,config,primary,adapters,optimizer,precision,*args,**kwargs):
        x,y=batch
        slots=x['slot']
        # Tails and FP32 retries keep their exact native batch shapes and precision.
        extra=cache.lookup(slots) if len(y)==64 and precision=='bf16' else cache.direct(slots)
        current={k:v for k,v in x.items() if k!='slot'}
        current.update(extra)
        return original(model,(current,y),classes,config,primary,adapters,optimizer,precision,*args,**kwargs)
    train.update_batch=update
    # CUDA allocator blocks are specific to their stream. Reuse one queue across epochs.
    copies=torch.cuda.Stream()
    train.DataLoader=lambda *a,**kw: Lookahead(DataLoader(*a,collate_fn=collate,**kw),depth,copies)
    return Augmented(source,rows)
