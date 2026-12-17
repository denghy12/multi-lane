"""One-way cross-fitting: record all shared selector iterates, without any Full feedback."""
import copy
import sys
import time
from pathlib import Path

import torch
from scripts.emotic import pcps_oof_joint as j, pcps_oof_shared as cf
from scripts.emotic.pcps_oof_joint import gd,gf,ROOT,setup

OLD = Path('../multi-lane-main-pcps-oof/output/pcps_oof/seed1')
OUT = Path('output/pcps_h/seed1')
LOCK = OUT/'validation_seal.json'
PATH_CFG = dict(seed=1,steps=100,teacher='K7',strict_original=True,
                shared=cf.CONFIG,schedule='use step 1 through 100, no reverse feedback')


def path(t):
    return OUT/f'path/task{t}.pt'


def old(t):
    return OLD/f'crossfit/task{t}.pt'


def digest(t):
    seal = gd.read(OLD/'validation_seal.json')
    record = gd.checked(old(t))
    assert record['sha256']==seal['files'][str(cf.fitted(t))]
    assert record['config']==cf.CONFIG and record['task']==t
    return record


def compare(actual,expected):
    assert set(actual)==set(expected)
    err = 0.
    for k,v in actual.items():
        torch.testing.assert_close(v.cpu(),expected[k],rtol=0.,atol=1e-7)
        err = max(err,(v.cpu()-expected[k]).abs().max().item())
    return err


def train(t,smoke=False):
    setup()
    assert not LOCK.exists()
    start = time.monotonic()
    target = path(t)
    hist = digest(t)
    if not smoke and target.with_suffix('.json').exists():
        rec = gd.checked(target)
        assert rec['config']==PATH_CFG and rec['prior']==hist['sha256']
        return
    x = cf.load_oof(t,gd.Source('train'))
    assert x.counts==hist['coverage'] and x.inputs==hist['records']
    pc = cf.Shared(t).cuda()
    gates = [copy.deepcopy(x.template).cuda() for _ in cf.JOINT]
    trace = []
    def collect(step):
        assert step==len(trace)+1
        trace.append({k:v.detach().cpu().clone() for k,v in pc.state_dict().items()})
    history = cf.fit_joint(x,pc,gates,smoke,observe=collect)
    assert len(trace)==(3 if smoke else 100)
    assert not any(p.requires_grad or p.grad is not None for p in x.net.parameters())
    for i in [0,1]:
        name = f'paths.{i}.up.weight'
        assert (trace[0][name]-trace[-1][name]).abs().max()>0
    if smoke:
        print('PASS OOF trace smoke',t,flush=True)
        return
    ref = torch.load(old(t),map_location='cpu',weights_only=True)
    err = [compare(trace[-1],ref['GG'])]
    for g,network in zip(gates,ref['networks']):
        err.append(compare(g.network.state_dict(),network))
    for k,v in [('mu',gates[0].pca_center),('basis',gates[0].pca_basis)]:
        torch.testing.assert_close(v.cpu(),ref[k],rtol=0.,atol=1e-10)
    gd.train.save_atomic(target,dict(trace=trace,networks=[g.network.state_dict() for g in gates],
                                   mu=gates[0].pca_center,basis=gates[0].pca_basis))
    gd.write_json(target.with_suffix('.json'),dict(config=PATH_CFG,task=t,prior=hist['sha256'],
                  sha256=gd.sha256_file(target),err=err,history=history,coverage=x.counts,
                  records=x.inputs,elapsed=time.monotonic()-start))
    print('PASS trace and fold-only gates',t,err,flush=True)


if __name__=='__main__':
    train(int(sys.argv[2]),sys.argv[1]=='smoke')
