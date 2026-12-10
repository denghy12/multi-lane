"""Keep actual upcoming augmented batches on GPU, without changing their values/order.

The original DataLoader still owns its generator, worker seeds and batch sampler.
No examples are reused across epochs; random augmentations remain freshly drawn.
Only training inputs are queued, never unused padding tensors.
"""
from collections import deque
import os
import json
import torch
from torch.utils.data import DataLoader


def move(batch, stream):
    if torch.is_tensor(batch):
        return batch.cuda(non_blocking=True)
    if isinstance(batch, dict):
        return {k: move(v, stream) for k, v in batch.items()}
    if isinstance(batch, (tuple, list)):
        return type(batch)(move(v, stream) for v in batch)
    return batch


def record(batch, stream):
    if torch.is_tensor(batch) and batch.is_cuda:
        batch.record_stream(stream)
    elif isinstance(batch, dict):
        for v in batch.values():
            record(v, stream)
    elif isinstance(batch, (tuple, list)):
        for v in batch:
            record(v, stream)


class PrefetchedLoader:
    def __init__(self, loader, depth):
        self.loader, self.depth = loader, depth

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        source = iter(self.loader)
        stream = torch.cuda.Stream()
        pending = deque()
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < self.depth:
                try:
                    cpu = next(source)
                except StopIteration:
                    exhausted = True
                    break
                with torch.cuda.stream(stream):
                    gpu = move(cpu, stream)
                    event = torch.cuda.Event()
                    event.record(stream)
                # Retain pinned CPU storage until its copy is known to be complete.
                pending.append((gpu, cpu, event))
            if pending:
                gpu, cpu, event = pending.popleft()
                torch.cuda.current_stream().wait_event(event)
                record(gpu, torch.cuda.current_stream())
                yield gpu


def reserve_allocator_cache():
    """Explicit user-requested reusable allocation reserve, not compute utilization."""
    target_mib = int(os.environ.get('D9_ALLOCATOR_RESERVE_MIB', '0'))
    if target_mib <= 0:
        return
    held = []
    target = target_mib * 2**20
    while torch.cuda.memory_reserved() < target:
        free, _ = torch.cuda.mem_get_info()
        size = min(256*2**20, target-torch.cuda.memory_reserved())
        if free < size + 1536*2**20:
            break
        held.append(torch.empty(size, dtype=torch.uint8, device='cuda'))
    del held
    print(json.dumps(dict(kind='allocator_cache_reservation',
          target_mib=target_mib, reserved_mib=torch.cuda.memory_reserved()/2**20,
          allocated_mib=torch.cuda.memory_allocated()/2**20,
          note='reusable allocator cache; not additional computation')), flush=True)


def install(depth):
    from scripts.emotic import run_d9_relation_training as training
    if depth > 0:
        def loader(*args, **kwargs):
            return PrefetchedLoader(DataLoader(*args, **kwargs), depth)
        training.DataLoader = loader
    original = training.train_epoch
    def train_epoch(*args, **kwargs):
        result = original(*args, **kwargs)
        reserve_allocator_cache()
        return result
    training.train_epoch = train_epoch
    print('GPU input lookahead batches:', depth, flush=True)
