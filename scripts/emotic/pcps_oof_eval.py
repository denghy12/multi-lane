"""Fit deployment gates, seal validation, then score all predeclared arms on Test."""
import sys
from dataclasses import asdict,replace
from itertools import combinations
from pathlib import Path
import numpy as np
import torch

from multi_lane.track_a.runner import compute_metrics
from scripts.emotic import pcps_oof_joint as j, pcps_oof_shared as cf
from scripts.emotic.pcps_oof_joint import gd,gf,BASE,ROOT,SEAL,TASK_SIZES,read_data,setup
from scripts.emotic.pcps_eval import rank,groups,comparison

PAF = Path('../multi-lane-main-pcps-paf/output/pcps_paf/seed1')
NEW = ('B','C','E','F','G','G10')
PRIMARY = ('A','B','C','D','E','F','G','G10','G0','Frozen_A','D_A')
MIX = ('D','E','F','G','G10')
NAMES = PRIMARY + ('TextOnly',) + tuple('Mix_'+k for k in MIX) + tuple('raw_'+k for k in PRIMARY[:8])
CONFIG = dict(arms=list(NAMES),teacher=.1,delta=.5,step=.003,seed=1,gate_steps=100,
              criterion='mean of final and average validation mAP',caps=[None,.1])


def path(t):
    return BASE/f'gates/task{t}.pt'


def output(split,t):
    return BASE/split/f'task{t}.npz'


def replace_scene(s,z):
    x = s.cls.clone()
    x[:,0] = z
    return replace(s,cls=x)


def scenes(d,split,t,f=-1):
    p = j.scenes(split,t,f)
    info = gd.checked(p)
    assert info['weights']==gd.checked(j.joint(t,f))['sha256']
    d.src.append(info['sha256'])
    with np.load(p) as a:
        np.testing.assert_array_equal(a['ids'],d.stage.roster_ids)
        x,wt,bias = a['scene'],a['w'],a['b']
    for idx,k in enumerate(j.ARMS):
        w,b = d.w.copy(),d.b.copy()
        w[0],b[0] = wt[idx],bias[idx]
        yield k,replace_scene(d.stage,torch.from_numpy(x[idx])),(w,b)


def fit(t):
    assert not SEAL.exists()
    dest = path(t)
    if dest.with_suffix('.json').exists():
        assert gd.checked(dest)['config']==CONFIG
        return
    d = read_data('train',t,archive_only=True)
    src = [d.src]
    models,ready = {},{}
    for k,s,(w,b) in scenes(d,'train',t):
        g = gf.gates.build(torch.from_numpy(w),torch.from_numpy(b),1.)
        ref = g.prepare(s)
        mu,basis,_ = gf.shared_pca(ref)
        g.pca_center.copy_(mu)
        g.pca_basis.copy_(basis[:,:g.pca_basis.shape[1]])
        models[k],ready[k] = g,gf.blank_capture(ref)
    seen = np.zeros(len(d.stage.image_ids),int)
    for f in range(7):
        u = read_data('train',t,f,archive_only=True)
        src.append(u.src)
        images = np.flatnonzero(np.isin(d.stage.image_ids,u.stage.image_ids))
        own,people,rows = gf.capture_rows(d.stage,u.stage,images)
        seen[images]+=1
        for k,s,heads in scenes(u,'train',t,f):
            prep = gf.prepare(s,heads,models[k],u.q,'all')
            ready[k].aligned[people] = prep.aligned[rows]
            ready[k].reference[people] = prep.reference[rows]
            ready[k].image_means[images] = prep.image_means[own]
    assert (seen==1).all()
    hist = {k:gf.train_gate(g,ready[k],d.stage.targets) for k,g in models.items()}
    gd.train.save_atomic(dest,{k:g.state_dict() for k,g in models.items()})
    gd.write_json(dest.with_suffix('.json'),dict(task=t,sha256=gd.sha256_file(dest),
                  config=CONFIG,sources=src,history=hist,images=len(seen)))
    print('gate fit',t,'images',len(seen),{k:v[-1] for k,v in hist.items()},flush=True)


def load(p):
    gd.checked(p)
    return torch.load(p,map_location='cpu',weights_only=True)


def deploy(t,d,source,params):
    net,cache,c,base,owner,_,drift = cf.pack(None,source,t,-1,d.stage)
    print('reloaded original CLS drift',t,drift,flush=True)
    views = {}
    for key,names in [('EF',('E','F')),('GG',('G','G10'))]:
        mod = cf.Shared(t).cuda().eval()
        mod.load_state_dict(params[key])
        parts = []
        for sl in torch.arange(len(owner),device='cuda').split(128):
            z,rel,_ = cf.readout(net,mod,t,cache,owner[sl],c[sl],base[sl])
            assert torch.isfinite(z).all() and rel[1].max()<=.10001
            parts.append(z.cpu())
        for name,z in zip(names,torch.cat(parts,1)):
            views[name] = replace_scene(d.stage,z)
    views['G0'] = d.stage
    return views


def verify(t):
    lock = gd.read(SEAL)
    assert lock['config']==CONFIG
    gd.require_digest(BASE/'val/prefix8.json',lock['val'])
    for p in (j.joint(t,-1),cf.fitted(t),path(t),ROOT/f'fit/task{t}.pt',ROOT/'folds.json'):
        gd.require_digest(p,lock['files'][str(p)])


@torch.no_grad()
def evaluate(split,t):
    if split=='test':
        verify(t)
    else:
        assert split=='val' and not SEAL.exists()
    dest = output(split,t)
    if dest.with_suffix('.json').exists():
        assert gd.checked(dest)['config']==CONFIG
        return
    bc = load(path(t))
    params = load(cf.fitted(t))
    src = gd.Source(split)
    p = j.scenes(split,t)
    if not p.with_suffix('.json').exists():
        nets = j.init_models()
        j.restore(nets,t,-1)
        r = src.roster(t)
        j.capture(nets,t,-1,src,r,np.ones(len(r['ids']),bool),p)
        del nets,r
        torch.cuda.empty_cache()
    d = gf.load(split,t)
    s = d.stage
    ref = ROOT/f'predictions/{split}/task{t}.npz'
    gd.checked(ref)
    with np.load(ref) as z:
        out = {k:z[k] for k in ('ids','images','face','targets')}
        expect = {k:z[k] for k in ('E','Q10','original_gate_Q10','original_gate_Frozen','raw_E','raw_Q10')}
    for k,a in dict(ids=s.sample_ids,targets=s.targets.numpy(),face=s.reliable.numpy(),
                    images=s.image_ids[s.inverse.numpy()]).items():
        np.testing.assert_array_equal(out[k],a)
    old = load(ROOT/f'fit/task{t}.pt')
    ga = gf.model_for(old['E'])
    heads = d.w,d.b
    def add(k,view,g,wb=heads):
        pr = gf.prepare(view,wb,g,d.q,'all')
        out[k] = g.forward_prepared(pr)[0].numpy()
        if 'raw_'+k in NAMES:
            out['raw_'+k] = torch.nn.functional.linear(view.cls[view.score_rows,0].double(),
                                                        g.head_weights[0],g.head_biases[0]).numpy()
    add('A',s,ga)
    previous = gf.view(d,'Q10')
    add('D',previous,gf.model_for(old['Q10']))
    add('D_A',previous,ga)
    add('Frozen_A',gf.view(d,'Frozen'),ga)
    for k,refname in dict(A='E',D='Q10',D_A='original_gate_Q10',Frozen_A='original_gate_Frozen',
                          raw_A='raw_E',raw_D='raw_Q10').items():
        np.testing.assert_allclose(out[k],expect[refname],rtol=0,atol=1e-9)
    for k,view,wb in scenes(d,split,t):
        add(k,view,gf.model_for(bc[k]),wb)
    views = deploy(t,d,src,params)
    for k in ('E','F'):
        add(k,views[k],ga)
    for k,state in zip(cf.JOINT,params['networks']):
        g = gf.gates.build(torch.from_numpy(d.w),torch.from_numpy(d.b),1.)
        g.pca_center.copy_(params['mu'])
        g.pca_basis.copy_(params['basis'])
        g.network.load_state_dict(state)
        add(k,views[k],g.eval())
    e = out['A']
    teacher = torch.logit(torch.as_tensor(d.q).double(),eps=1e-6)[s.score_rows].numpy()
    out['TextOnly'] = .9*e+.1*teacher
    for k in MIX:
        delta = out['raw_'+k]-out['raw_A']
        update = .5*delta*((teacher-e)*delta>0)
        out['Mix_'+k] = .9*(e+update)+.1*teacher
    past = PAF/split/f'task{t}.npz'
    gd.checked(past)
    with np.load(past) as prev:
        np.testing.assert_array_equal(out['ids'],prev['ids'])
        for k,name in [('Mix_D','mix_teacher_agree'),('TextOnly','text_0.1')]:
            np.testing.assert_allclose(out[k],prev[name],rtol=0,atol=1e-9)
    assert set(out)==set(NAMES)|{'ids','images','face','targets'}
    assert all(np.isfinite(out[k]).all() for k in NAMES)
    gd.store(dest,dict(config=CONFIG,task=t,sources=d.src,gate=gd.sha256_file(path(t)),
             crossfit=gd.sha256_file(cf.fitted(t))),**out)
    print('validated historical predictions and new arms',split,t,flush=True)

def report(split,*,base=BASE,names=NAMES,config=CONFIG,locate=output):
    parts = {k:[] for k in names}
    hist = []
    for t in range(8):
        p = locate(split,t)
        assert gd.checked(p)['config']==config
        with np.load(p) as a:
            if t==0:
                common = {k:a[k] for k in ('ids','targets','images','face')}
            for k,v in common.items():
                np.testing.assert_array_equal(v,a[k])
            for k in parts:
                parts[k].append(a[k])
        n = sum(TASK_SIZES[:t+1])
        keep = common['targets'][:,:n].any(1)
        y = common['targets'][keep,:n]
        images = common['images'][keep]
        g = groups(images)
        pairs = np.asarray([p for v in g.values() for p in combinations(v,2)],int)
        scores = {k:np.concatenate(v,axis=1)[keep] for k,v in parts.items()}
        metrics = {k:asdict(compute_metrics(t,torch.from_numpy(a).float().sigmoid(),
                   torch.from_numpy(y),.5)) for k,a in scores.items()}
        ranking = {k:rank(z,y,images,pairs) for k,z in scores.items()}
        conflict = np.zeros(len(y),bool)
        conflict[pairs[(y[pairs[:,0]]!=y[pairs[:,1]]).any(1)].flatten()] = True
        face = common['face'][keep].astype(bool)
        count = np.array([len(g[v]) for v in images])
        slices = {k:comparison(scores,y,v) for k,v in dict(single=count==1,multi=count>1,
                         conflict=conflict,reliable=face,missing=~face).items()}
        hist.append(dict(task=t,metrics=metrics,rank=ranking,slices=slices))
    summary = {k:dict(final_mAP=hist[-1]['metrics'][k]['mAP'],
               average_mAP=float(np.mean([h['metrics'][k]['mAP'] for h in hist]))) for k in names}
    past = gd.read(ROOT/f'predictions/{split}/prefix8.json')['methods']
    for k,ref in [('A','E'),('D','Q10')]:
        for m,v in summary[k].items():
            assert abs(v-past[ref][m])<1e-6
    text = ['# B5-C3 seed 1 / '+split,'','|Arm|Last mAP|Avg mAP|cF1|oF1|Same-image rank|',
            '|---|---:|---:|---:|---:|---:|']
    for k,m in summary.items():
        a = hist[-1]['metrics'][k]
        r = hist[-1]['rank'][k]['accuracy']
        text.append(f"|{k}|{m['final_mAP']:.4f}|{m['average_mAP']:.4f}|{a['cF1']:.3f}|{a['oF1']:.3f}|{r:.3f}|")
    (base/split/'summary.md').write_text('\n'.join(text)+'\n')
    print('\n'.join(text),flush=True)
    gd.write_json(base/split/'prefix8.json',dict(methods=summary,stages=hist,config=config))
    return summary


def seal():
    assert not SEAL.exists()
    stats = report('val')
    files = [ROOT/'folds.json']
    updates = np.zeros(8,int)
    for t in range(8):
        a = gd.checked(cf.fitted(t))
        b = gd.checked(path(t))
        pred = gd.checked(output('val',t))
        assert pred['gate']==b['sha256'] and pred['crossfit']==a['sha256']
        assert a['config']==cf.CONFIG and b['config']==CONFIG
        assert len(a['ef'])==30 and len(a['g'])==100 and all(len(v)==101 for v in b['history'].values())
        files.extend([cf.fitted(t),path(t),output('val',t),ROOT/f'fit/task{t}.pt'])
        for f in range(-1,7):
            x = gd.checked(j.joint(t,f))
            assert x['config']==j.CONFIG and len(x['history'])==30
            assert x['folds']==gd.sha256_file(ROOT/'folds.json')
            count = sum(r['updates'] for r in x['history'])
            assert count==sum(row['steps'] for row in a['ef'])
            updates[f+1]+=count
            feat = gd.checked(j.scenes('train',t,f))
            assert feat['weights']==x['sha256'] and feat['sha256']==b['sources'][f+1][-1]
            files.append(j.joint(t,f))
    assert (updates==updates[0]).all()
    def choose(names):
        return max(names,key=lambda k:sum(stats[k].values()))
    gd.write_json(SEAL,dict(config=CONFIG,files={str(p):gd.sha256_file(p) for p in files},
        updates=updates.tolist(),new=choose(NEW),direct=choose(PRIMARY),
        mixed=choose(['TextOnly']+['Mix_'+k for k in MIX]),val=gd.sha256_file(BASE/'val/prefix8.json')))
    print('locked',gd.read(SEAL)['new'],updates,flush=True)


if __name__=='__main__':
    setup()
    action = sys.argv[1]
    if action=='seal':
        seal()
    elif action=='report':
        for t in range(8):
            verify(t)
        report('test')
    elif action=='fit':
        fit(int(sys.argv[2]))
    else:
        evaluate(action,int(sys.argv[2]))
