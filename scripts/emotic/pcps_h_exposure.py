"""After locking, compare changes on TRAIN and held-out data, using identical class filters."""
import sys
import numpy as np
import torch

from scripts.emotic.pcps_eval import batch_map
from scripts.emotic.pcps_h_eval import (verify,output,setup,cf,gd,j,OUT,traced,dest,ARMS,MATCH,
                                        DIRECT,read_pair)


def record(y,logits):
    keep = y.any(1)
    a = np.stack([logits[k] for k in DIRECT])
    assert y[keep].sum(0).min()>0 and np.isfinite(a).all()
    return dict(people=int(keep.sum()),scores=dict(zip(DIRECT,batch_map(a[:,keep],y[keep]).tolist())))


@torch.no_grad()
def run(t):
    setup()
    verify(t)
    report = dict(task=t)
    cols = list(j.task_indices(t))
    for split in ('val','test'):
        p = output(split,t)
        gd.checked(p)
        with np.load(p) as a:
            report[split] = record(a['targets'][:,cols],{k:a['raw_'+k] for k in DIRECT})
    payload,rec = traced(t)
    src = gd.Source('train')
    s = j.read_data('train',t,archive_only=True).stage
    net,cache,cond,anchor,owner,sha,drift = cf.pack(None,src,t,-1,s)
    bank = cf.Shared(t).cuda().eval()
    bank.load_state_dict(payload['trace'][-1])
    raw = {}
    def add(k,x):
        w,b = net.head.weight[cols].cpu().double(),net.head.bias[cols].cpu().double()
        raw[k] = torch.nn.functional.linear(x[s.score_rows].double(),w,b).numpy()
    x = cache['native'][owner]
    z = read_pair(net,t,bank,cache,owner,cond,x)
    for i,k in enumerate(MATCH):
        add(k,z[i] if i<2 else x.cpu())
    del cache
    for i,k in enumerate(ARMS):
        p = dest(t,k)
        meta = gd.checked(p)
        assert meta['trace']==rec['sha256'] and meta['initial']==sha
        bad = net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=False)
        assert not bad.unexpected_keys and all(n.startswith('visual_encoder.') for n in bad.missing_keys)
        net.restore_task(t)
        net.eval().requires_grad_(False)
        cache = cf.cache_images(net,src,s.image_ids,t)
        x = cache['native'][owner]
        add(k,read_pair(net,t,bank,cache,owner,cond,x)[i] if i<2 else x.cpu())
        del cache
    report['train'] = record(s.targets.numpy(),raw)
    gd.write_json(OUT/f'analysis/exposure{t}.json',report)
    print('PASS',t,report,flush=True)


if __name__=='__main__':
    run(int(sys.argv[2]))
