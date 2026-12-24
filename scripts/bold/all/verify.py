"""Read-only cross-checks against the two committed B5-C3 configurations."""
import hashlib
import sys
import torch
import numpy as np
from .common import BASE,OLD,LEARNED,read,spec,ROOT,recipe,write


@torch.no_grad()
def check():
    from scripts.bold import data
    data.BASE=OLD
    from scripts.bold import fusion
    torch.set_num_threads(2)
    with np.load(LEARNED/'val_predictions.npz') as z:
        reference=z['scores'][z['variants'].tolist().index('correction')]
    ours=[]
    for t in range(8):
        val,heads=fusion.load('formal',t,'full','val')
        model=fusion.gates.build(*(torch.from_numpy(x) for x in heads),1.)
        path=OLD/f'formal/fit/task{t}.pt'
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        with np.load(OLD/f'formal/teachers/task{t}/val.npz') as f:
            prepared=fusion.corrected(val,model.eval(),heads,dict(f),-1,.009)
        ours.append(model.forward_prepared(prepared)[0].float().sigmoid().numpy())
    delta=float(np.max(np.abs(np.column_stack(ours)-reference)))
    assert delta<1e-6,delta
    print('B5-C3 correction max absolute deviation',delta)
    sys.path.insert(0,str(BASE.resolve()))
    from benchmarks.emotic_mlcil import runner as R
    protocol=R.BenchmarkProtocol.from_dict(spec('b5c3','A')).with_seed(1)
    from .common import CLIP
    torch.set_num_threads(72)
    m=R.MultiLaneBenchmarkMethod(protocol,clip_model_path=CLIP,device='cpu')
    torch.set_num_threads(2)
    m.begin_task(R.BenchmarkRunner(protocol,None,m,None).task_context(0))
    params=[v for v in m.model.parameters() if v.requires_grad]
    h=hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in params)).hexdigest()
    assert h==read(OLD/'formal/branches/multilane/initial.json')['sha256']
    old=read(OLD/'formal/branches/multilane/config.json')
    cfg=recipe('multi_lane')
    assert old['lr']==m.options.learning_rate and old['epochs']==cfg['options']['epochs']
    assert old['batch_size']==cfg['train_batch_size'] and old['seed']==1
    print('MULTI-LANE matched initialization',h)
    write(ROOT/'reuse_audit.json',dict(multilane_init_sha256=h,correction_max_abs=delta))


if __name__=='__main__':
    check()
