"""Paired frozen vs updated Full with the exact same OOF selector and gate."""
import sys
import numpy as np
import torch
from scripts.emotic import pcps_oof_eval as old_eval, pcps_oof_analysis as paired
from scripts.emotic.pcps_h_path import cf,gd,gf,j,OLD,OUT,LOCK,setup,path,ROOT
from scripts.emotic.pcps_h_train import traced,dest,ARMS,CFG

PRIOR = ('A','B','C','D','G','G10','G0','TextOnly','Mix_D','Mix_G','Mix_G10')
MATCH = ('PairedG','PairedG10','PairedG0')
DIRECT = ARMS+MATCH
MIX = ('H','H10','PairedG','PairedG10')
NAMES = PRIOR+DIRECT+tuple('Mix_'+k for k in MIX)+tuple('raw_'+k for k in DIRECT)
CONFIG = dict(seed=1,arms=list(NAMES),cap=.1,teacher=.1,increment=.5,correction=.003,
              mix='original A + agreed same-Full on-minus-off delta, then 10% teacher',
              primary='H and H10 compared with paired G and G10 and H0',
              choose='max mean of final and stage-average validation mAP')
CONTRAST = [('H','PairedG'),('H10','PairedG10'),('H0','PairedG0'),
            ('H','H0'),('H10','H0'),('H10','H'),('H','A'),('H10','A'),
            ('H','B'),('H10','C'),('H','D'),('H10','D'),
            ('Mix_H','Mix_D'),('Mix_H10','Mix_D'),('Mix_H','TextOnly'),
            ('Mix_H10','TextOnly'),('Mix_H','Mix_PairedG'),('Mix_H10','Mix_PairedG10')]


def output(split,t):
    return OUT/split/f'task{t}.npz'


def files(t):
    return [path(t),*(dest(t,k) for k in ARMS),output('val',t),ROOT/'folds.json']


def verify(t):
    lock = gd.read(LOCK)
    assert lock['config']==CONFIG
    gd.require_digest(OUT/'val/prefix8.json',lock['val'])
    for p in files(t):
        gd.require_digest(p,lock['files'][str(p)])


def read_pair(net,t,bank,cache,owner,cond,anchor):
    pieces = []
    for sl in torch.arange(len(owner),device='cuda').split(128):
        z,r,_ = cf.readout(net,bank,t,cache,owner[sl],cond[sl],anchor[sl])
        assert z.isfinite().all() and r[1].max()<=.10001
        pieces.append(z.cpu())
    return torch.cat(pieces,1)


@torch.no_grad()
def predict(split,t):
    setup()
    if split=='test':
        verify(t)
    else:
        assert split=='val' and not LOCK.exists()
    p = output(split,t)
    if p.with_suffix('.json').exists():
        assert gd.checked(p)['config']==CONFIG
        return
    payload,rec = traced(t)
    d = j.read_data(split,t,archive_only=True)
    s = d.stage
    ref = OLD/split/f'task{t}.npz'
    prior = gd.checked(ref)
    assert prior['crossfit']==rec['prior']
    with np.load(ref) as a:
        out = {k:a[k] for k in PRIOR+('ids','images','targets','face')}
    np.testing.assert_array_equal(s.sample_ids,out['ids'])
    np.testing.assert_array_equal(s.image_ids[s.inverse.numpy()],out['images'])
    np.testing.assert_array_equal(s.targets.numpy(),out['targets'])
    np.testing.assert_array_equal(s.reliable.numpy(),out['face'])
    src = gd.Source(split)
    net,cache,cond,anchor,owner,original,drift = cf.pack(None,src,t,-1,s)
    bank = cf.Shared(t).cuda().eval()
    bank.load_state_dict(payload['trace'][-1])
    teacher = torch.logit(torch.as_tensor(d.q).double(),eps=1e-6)[s.score_rows].numpy()
    base = out['A']
    np.testing.assert_allclose(.9*base+.1*teacher,out['TextOnly'],atol=1e-9,rtol=0.)
    differences = {}
    def scores(key,index,z,off,heads,repeat=False):
        w,b = heads
        gate = gf.gates.build(torch.from_numpy(w),torch.from_numpy(b),1.)
        gate.pca_center.copy_(payload['mu'])
        gate.pca_basis.copy_(payload['basis'])
        gate.network.load_state_dict(payload['networks'][index])
        gate.eval()
        stage = old_eval.replace_scene(s,z)
        ready = gf.prepare(stage,heads,gate,d.q,'all')
        pred = gate.forward_prepared(ready)[0].numpy()
        raw = torch.nn.functional.linear(z[s.score_rows].double(),gate.head_weights[0],
                                         gate.head_biases[0]).numpy()
        if index!=2:
            delta = ((z.double()-off.double())[s.score_rows] @ gate.head_weights[0].T).numpy()
            update = .5*delta*((teacher-base)*delta>0)
            mixed = .9*(base+update)+.1*teacher
        if repeat:
            np.testing.assert_allclose(pred,out[key],atol=1e-9,rtol=0.)
            if index!=2:
                np.testing.assert_allclose(mixed,out['Mix_'+key],atol=1e-9,rtol=0.)
            return
        out[key],out['raw_'+key] = pred,raw
        if index!=2:
            out['Mix_'+key] = mixed
    # Confirm the previous archived score convention, then recompute all
    # matched branches from canonical pixels under the same FP16 prefix.
    for old in (True,False):
        a = anchor if old else cache['native'][owner]
        z = read_pair(net,t,bank,cache,owner,cond,a)
        for i,k in enumerate(cf.JOINT if old else MATCH):
            scores(k,i,z[i] if i<2 else a.cpu(),a.cpu(),(d.w,d.b),old)
            if not old:
                differences[k] = float(np.abs(out[k]-out[cf.JOINT[i]]).mean())
    print('matched frozen',split,t,drift,differences,flush=True)
    del cache,anchor
    trained = {}
    cols = list(j.task_indices(t))
    for i,k in enumerate(ARMS):
        model = dest(t,k)
        m = gd.checked(model)
        assert m['initial']==original and m['config']==CFG and m['task']==t and m['arm']==k
        assert m['trace']==rec['sha256'] and m['seen_steps']==100
        trained[k] = m['sha256']
        state = torch.load(model,map_location='cpu',weights_only=True)
        bad = net.load_state_dict(state,strict=False)
        assert not bad.unexpected_keys and all(x.startswith('visual_encoder.') for x in bad.missing_keys)
        net.restore_task(t)
        net.eval().requires_grad_(False)
        w,b = d.w.copy(),d.b.copy()
        w[0] = net.head.weight[cols].cpu().numpy()
        b[0] = net.head.bias[cols].cpu().numpy()
        cache = cf.cache_images(net,src,s.image_ids,t)
        a = cache['native'][owner]
        scene = read_pair(net,t,bank,cache,owner,cond,a)[i] if i<2 else a.cpu()
        scores(k,i,scene,a.cpu(),(w,b))
        del cache
        print('scored',split,t,k,flush=True)
    assert set(out)==set(NAMES)|{'ids','images','face','targets'}
    assert all(np.isfinite(out[k]).all() for k in NAMES)
    gd.store(p,dict(config=CONFIG,arm_sha=trained,prior=prior['sha256'],sources=d.src,
                     trace=rec['sha256'],drift=drift,differences=differences),**out)


def report(split):
    return old_eval.report(split,base=OUT,names=NAMES,config=CONFIG,locate=output)


def seal():
    assert not LOCK.exists()
    stats = report('val')
    sources,counts = {},[]
    for t in range(8):
        a = gd.checked(output('val',t))
        trace = gd.checked(path(t))
        assert a['trace']==trace['sha256'] and len(trace['history'])==100
        assert max(trace['err'])<=1e-7
        steps = []
        for k in ARMS:
            r = gd.checked(dest(t,k))
            assert a['arm_sha'][k]==r['sha256'] and r['trace']==a['trace']
            assert len(r['history'])==CFG['epochs'] and r['seen_steps']==100
            assert r['history'][-1]['steps']==CFG['epochs']*((r['people']+63)//64)
            steps.append(r['history'][-1]['steps'])
        assert len(set(steps))==1
        counts.append(steps[0])
        sources.update({str(p):gd.sha256_file(p) for p in files(t)})
    def choose(keys):
        return max(keys,key=lambda k:sum(stats[k].values()))
    new = choose(('H','H10'))
    direct = choose(('A','D','PairedG','PairedG10','H0','H','H10'))
    mixed = choose(('TextOnly','Mix_D','Mix_H','Mix_H10'))
    gd.write_json(LOCK,dict(config=CONFIG,files=sources,steps=counts,new=new,direct=direct,
                mixed=mixed,val=gd.sha256_file(OUT/'val/prefix8.json')))
    print('sealed',new,direct,mixed,sum(counts),flush=True)


if __name__=='__main__':
    action = sys.argv[1]
    if action=='seal':
        seal()
    elif action=='report':
        for task in range(8):
            verify(task)
        report('test')
    elif action=='intervals':
        methods = tuple(dict.fromkeys(k for pair in CONTRAST for k in pair))
        paired.main(base=OUT,lock_path=LOCK,out=OUT/'analysis',check=verify,locate=output,
                    arms=methods,compare=CONTRAST)
    else:
        predict(action,int(sys.argv[2]))
