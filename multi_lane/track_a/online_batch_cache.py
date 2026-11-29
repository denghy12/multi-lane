"""Prepare real future training batches concurrently, preserving the two original worker RNG streams."""
import math
import random
import threading
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, default_collate, get_worker_info
from torch.utils.data._utils.worker import _generate_state

VIEWS = ('full','person','face')
MIB = 1024**2


class EpochLane(IterableDataset):
    def __init__(self, data, epochs, seed_offset, size, start, row_maps=None):
        self.data, self.epochs = data, epochs
        self.row_maps = row_maps or {}
        self.seed_offset, self.size, self.start = seed_offset, size, start

    def __iter__(self):
        worker = get_worker_info()
        if worker.num_workers != 2:
            raise RuntimeError('The reference loader uses two workers')
        for epoch in self.epochs:
            # The reference DataLoader draws its worker base seed before RandomSampler iterates.
            g = torch.Generator().manual_seed(self.seed_offset+epoch)
            base = torch.empty((),dtype=torch.int64).random_(generator=g).item()
            random.seed(base+worker.id)
            torch.manual_seed(base+worker.id)
            np.random.seed(_generate_state(base,worker.id))
            order = torch.randperm(len(self.data),generator=g).tolist()
            if epoch in self.row_maps:
                mapping = self.row_maps[epoch]
                order = [mapping.get(i, i) for i in order]
            steps = math.ceil(len(order)/self.size)
            for step in range(worker.id, steps + steps%2, 2):
                if step == steps:
                    yield -1, None  # align worker alternation at the next epoch
                    continue
                rows = order[step*self.size:(step+1)*self.size]
                yield (epoch-self.start)*steps+step, default_collate([self.data[i] for i in rows])


def unchanged(item):
    return item


class BatchCache:
    def __init__(self, data, task, start, end, seed, batch_size, row_maps=None, max_lanes=4):
        self.start = start
        self.steps = math.ceil(len(data)/batch_size)
        self.cv = threading.Condition()
        self.ready = {}
        self.reuse = {}
        self.cursor = self.peak = 0
        self.error = None
        self.closed = False
        per_slot = 2*batch_size*3*224*224*4
        # 17.2 GiB of real eye/scene/body inputs per GPU at batch 64, plus model workspace.
        # Allow 4.5 GiB for as-yet-unallocated training activations and allocator/workspace.
        safe = min((torch.cuda.mem_get_info(i)[0]-4608*MIB)//per_slot for i in range(3))
        self.slots = min(math.ceil(17.2*1024*MIB/per_slot),safe,(end-start+1)*self.steps)
        if self.slots < 1:
            raise RuntimeError('Insufficient GPU memory even for one prefetched batch')
        self.buffers = {}
        lane_count = min(max_lanes,end-start+1)
        self.pool = ThreadPoolExecutor(max_workers=lane_count)
        self.jobs = []
        for lane in range(lane_count):
            dataset = EpochLane(data,range(start+lane,end+1,lane_count),seed+10000*task,batch_size,start,row_maps)
            loader = DataLoader(dataset,batch_size=None,num_workers=2,prefetch_factor=1,pin_memory=True,
                                multiprocessing_context='forkserver',collate_fn=unchanged,
                                generator=torch.Generator().manual_seed(lane+71))
            self.jobs.append(self.pool.submit(self._fill,loader,batch_size))

    def _fill(self,loader,batch_size):
        try:
            streams = [torch.cuda.Stream(device=i) for i in range(3)]
            for seq, batch in loader:
                if seq < 0:
                    continue
                slot = seq % self.slots
                with self.cv:
                    self.cv.wait_for(lambda:self.closed or seq < self.cursor+self.slots)
                    if self.closed:
                        return
                    previous = self.reuse.pop(slot,[])
                images,target,ids=batch
                flags = {k:v for k,v in images.items() if k not in VIEWS and not k.startswith('evidence_')}
                flags['evidence_face_reliable']=images['evidence_face_reliable']
                events=[]
                for dev,(view,stream) in enumerate(zip(VIEWS,streams)):
                    with torch.cuda.device(dev), torch.cuda.stream(stream):
                        if previous:
                            stream.wait_event(previous[dev])
                        key=(slot,dev)
                        if key not in self.buffers:
                            self.buffers[key]=torch.empty((2,batch_size,3,224,224),device=dev,dtype=torch.float32)
                        for idx,k in enumerate((view,'evidence_'+view)):
                            dest=self.buffers[key][idx,:len(ids)]
                            dest.copy_(images[k],non_blocking=True)
                            flags[k]=dest
                        events.append(stream.record_event())
                with self.cv:
                    self.ready[seq]=((flags,target,ids),events)
                    self.peak=max(self.peak,len(self.ready))
                    self.cv.notify_all()
        except BaseException as exc:
            with self.cv:
                self.error=exc
                self.cv.notify_all()

    def epoch(self,epoch):
        for step in range(self.steps):
            seq=(epoch-self.start)*self.steps+step
            with self.cv:
                self.cv.wait_for(lambda:self.error is not None or seq in self.ready)
                if self.error:
                    raise self.error
                batch,events=self.ready.pop(seq)
            for i,event in enumerate(events):
                torch.cuda.default_stream(i).wait_event(event)
            yield batch
            # All users are on each device's default stream (including the three branch threads).
            done=[torch.cuda.default_stream(i).record_event() for i in range(3)]
            with self.cv:
                self.reuse[seq%self.slots]=done
                self.cursor+=1
                self.cv.notify_all()

    def close(self):
        with self.cv:
            self.closed=True
            self.cv.notify_all()
        self.pool.shutdown(wait=True)
        self.buffers.clear()
        self.ready.clear()
