"""Time only the conditioned Full path. Do not treat this as end-to-end latency."""
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.emotic.pcps_capture import ROOT, OriginalImages, input_paths, read, write_json, train, conditions
from scripts.emotic.d9_cocoer_vi_teacher import ContextImages


def measure(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    runs=[]
    for _ in range(30):
        start=time.perf_counter()
        output=fn()
        torch.cuda.synchronize()
        runs.append(1000*(time.perf_counter()-start))
    assert torch.isfinite(output).all()
    return dict(median_ms_batch=float(np.median(runs)),p90_ms_batch=float(np.percentile(runs,90)),
                peak_mib=torch.cuda.max_memory_allocated()/2**20)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.use_deterministic_algorithms(True)
    paths=input_paths()
    directory=ROOT/'branches/full'
    cfg=read(directory/'config.json')
    state=train.read_state(directory/'compact_checkpoints/task7.pth',cfg,7)
    net=train.make_model(cfg).eval()
    train.restore(net,state,7)
    net.eval()
    ds=OriginalImages(paths,'val',np.array([],str),np.array([],bool),False,original_ids='all')
    n=32
    items=[ds[i] for i in range(n)]
    raw=torch.stack([item[1] for item in items])
    scene=raw.repeat_interleave(torch.tensor([len(item[-1]) for item in items]),0)[:n].cuda()
    ds.transforms=dict.fromkeys(ds.transforms,ContextImages(None,[]).transform)
    items=[ds[i] for i in range(n)]
    body,face,flags=(torch.cat([item[j] for item in items])[:n] for j in (2,3,4))
    pixels=torch.cat([body,face[flags]]).cuda()
    ids=torch.where(flags)[0].cuda()
    mask=flags.cuda()
    table,_=conditions('val')
    cache=torch.from_numpy(np.stack([table[s] for s in ds.sample_ids[:n]])).cuda()
    branch=net.branches['full']
    def live():
        z=F.normalize(branch.visual_encoder(pixels),dim=-1)
        f=z.new_zeros((n,512)).index_copy_(0,ids,z[n:])
        return torch.stack([z[:n],f],1)
    def forward(x):
        with torch.autocast('cuda'):
            return net.scene(scene,x,mask,list(range(8)),variants=('full',))['full']
    def plain():
        with torch.autocast('cuda'):
            return branch.encode_lanes(scene,True)
    z=live()
    cosine=F.cosine_similarity(z,cache,dim=-1)
    used=torch.stack([torch.ones_like(mask),mask],1)
    check=float(cosine[used].min())
    timing=dict(device=torch.cuda.get_device_name(),batch=n,faces=len(ids),lanes=8,
                scope='Full branch only, all lanes, resident tensors, no I/O, no CVC or PAF',
                condition_min_cosine=check,plain=measure(plain),cached=measure(lambda: forward(cache)),
                online=measure(lambda: forward(live())))
    write_json(ROOT/'full_profile.json',timing)
    print(timing)


if __name__=='__main__':
    main()
