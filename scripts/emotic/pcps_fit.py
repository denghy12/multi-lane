"""Cross archived and new visual components, then refit one independent gate per arm."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_oof_shrink_model as gates
from scripts.emotic.d9_cls_anchored_gate_eval import Stage
from scripts.emotic.d9_full_train_oof_fit import blank_capture, capture_rows, prepare_for_model
from scripts.emotic.d9_k7_consistent_fit import prepare_pair
from scripts.emotic.d9_pca_width_fit import shared_pca
from scripts.emotic.pcps_capture import (ROOT, K7, ARCHIVE, NAMES, checked, original_path, path_for,
                                        read, require_digest, scope, sha256_file, train, write_json)

# Scene, receive CVC on local branches, semantic correction.
ARMS = dict(E=('old',True,'all'), F=('full',True,'all'), B=('old',True,'none'),
            D=('full',True,'none'), G=('full',True,'local'), A=('old',False,'none'),
            C=('full',False,'none'), Constant=('constant',True,'all'),
            BodyOnly=('body_only',True,'all'), Late=('late',True,'all'))


def original_gate(t):
    p=K7/f'fit/task{t}.pt'
    require_digest(p,read(p.with_suffix('.json'))['weights_sha256'])
    return torch.load(p,map_location='cpu',weights_only=True)['models']['B']


def read_data(split,t,f=-1,archive_only=False):
    path=original_path(split,t,f)
    meta=checked(path)
    ids,people=scope(split,t,f)
    cols=list(task_indices(t))
    with np.load(path,allow_pickle=False) as a:
        mask=np.isin(a['image_ids'],ids) if ids is not None else np.ones(len(a['image_ids']),bool)
        roster=np.repeat(mask,a['counts'])
        ix=np.isin(a['sample_ids'],people) if people is not None else np.ones(len(a['sample_ids']),bool)
        names=a['image_ids'][mask]
        counts=a['counts'][mask]
        persons=a['sample_ids'][ix]
        all_ids=a['roster_ids'][roster]
        face=torch.from_numpy(a['roster_reliable'][roster])
        labels=torch.from_numpy(a['targets'][ix])
        features=a['cls'][roster] if split=='train' else a['cls'][roster,t]
        if f<0:
            old=original_gate(t)
            w,b=old['head_weights'].numpy(),old['head_biases'].numpy()
        else:
            w,b=a['head_weight'],a['head_bias']
        if people is not None:
            assert sorted(names)==sorted(ids) and sorted(persons)==sorted(people)
        native=a['branch_logits'][ix]
        if split!='train':
            native=native[:,cols]
    lookup={p:i for i,p in enumerate(all_ids)}
    rows=torch.tensor([lookup[p] for p in persons])
    owners=torch.from_numpy(np.repeat(np.arange(len(names)),counts))
    assert len(lookup)==len(all_ids) and len(set(persons))==len(persons)
    np.testing.assert_array_equal([p.split('#person=')[0] for p in all_ids],names[owners.numpy()])
    orig_logits=np.einsum('nvd,vcd->ncv',features[rows.numpy()].astype(float),w)+b.T
    # The full-TRAIN archive includes the original mixed-precision logits from
    # another batch layout. Validate its checkpoint exactly, then use the
    # historical per-view mean drift test and replay the final gate separately.
    if f<0:
        from scripts.emotic.d9_cls_gate_eight_eval import checkpoint_state, head_rows, MAX_BRANCH_MEAN_ABS
        kernels,biases=head_rows(checkpoint_state(meta['identity']),t)
        np.testing.assert_array_equal(kernels.numpy(),w)
        np.testing.assert_array_equal(biases.numpy(),b)
        for j in range(3):
            take=face[rows].numpy() if j==2 else slice(None)
            assert np.abs(orig_logits[take,:,j]-native[take,:,j]).mean()<MAX_BRANCH_MEAN_ABS
    else:
        orig_logits[~face[rows].numpy(),:,2]=0.0
        np.testing.assert_allclose(orig_logits,native,atol=5e-5,rtol=2e-5)
    stage=Stage(torch.from_numpy(features),face,owners,rows,labels,face[rows],owners[rows],
                torch.from_numpy(native),names,persons,all_ids,counts,meta)
    if split=='train':
        prompt=ARCHIVE/f'G/teacher/task{t}.npz'
        checked(prompt)
        with np.load(prompt) as teacher:
            loc={p:i for i,p in enumerate(teacher['ids'])}
            r=[loc[p] for p in all_ids]
            np.testing.assert_array_equal(teacher['face'][r],face.numpy())
            if f>=0:
                assert (teacher['slot'][r]==f).all()
            q=teacher['q'][r]
    else:
        prompt=ARCHIVE/f'formal/{split}_predictions.npz'
        require_digest(prompt,read(ARCHIVE/f'formal/{split}_summary.json')['prediction_sha256'])
        with np.load(prompt) as teacher:
            loc={p:i for i,p in enumerate(teacher['roster_ids'])}
            r=[loc[p] for p in all_ids]
            q=teacher['q_fixed_G'][r][:,cols]
            np.testing.assert_array_equal(teacher['targets26'][np.array(r)[rows.numpy()]],labels.numpy())
    assert np.isfinite(q).all()
    data=SimpleNamespace(stage=stage,w=w,b=b,q=q,src=[meta['sha256'],sha256_file(prompt)])
    if not archive_only:
        fresh=path_for(split,t,f)
        m=checked(fresh)
        assert m['archived_sha']==meta['sha256'] and m['names']==list(NAMES)
        with np.load(fresh) as a:
            np.testing.assert_array_equal(a['ids'],all_ids)
            np.testing.assert_array_equal(a['face_mask'],face.numpy())
            data.z=dict(a)
        data.src.append(m['sha256'])
    return data


def compose(data, arm, zero=False):
    scene,cvc,mode=ARMS[arm]
    x=data.stage.cls.clone()
    w,b=data.w.copy(),data.b.copy()
    if scene!='old':
        idx=NAMES.index(scene)
        x[:,0]=torch.from_numpy(data.z['zero' if zero else scene])
        w[0],b[0]=data.z['weights'][idx],data.z['biases'][idx]
    if not cvc:
        for col,key in ((1,'person'),(2,'face')):
            idx=NAMES.index(key)
            x[:,col]=torch.from_numpy(data.z[key])
            w[col],b[col]=data.z['weights'][idx],data.z['biases'][idx]
    heads=(w,b)
    return replace(data.stage,cls=x),heads


def prepare(stage,heads,gate,q,mode):
    if mode=='none':
        return prepare_for_model(stage,gate,heads)
    roster=replace(stage,score_rows=torch.arange(len(stage.cls)),inverse=stage.roster_inverse)
    _,corrected=prepare_pair(roster,gate,heads,q,'direct_soft',.003,local_only=mode=='local')
    r=stage.score_rows
    return replace(corrected,aligned=corrected.aligned[r],score_reliable=stage.reliable,
                   score_inverse=stage.inverse,reference=corrected.reference[r])


def fit(t, audit=False):
    arms=('B','E') if audit else tuple(ARMS)
    full=read_data('train',t,archive_only=audit)
    dest=ROOT/('audit' if audit else 'fit')/f'task{t}.pt'
    if dest.with_suffix('.json').exists():
        checked(dest)
        return
    dest.parent.mkdir(parents=True,exist_ok=True)
    sources=[full.src]
    models,ready,history={},{},{}
    for name in arms:
        stage,heads=compose(full,name)
        g=gates.build(*(torch.from_numpy(a) for a in heads),1.)
        ref=g.prepare(stage)
        if name in ('E','B'):
            original=original_gate(t)
            g.pca_center.copy_(original['pca_center'])
            g.pca_basis.copy_(original['pca_basis'])
        else:
            center,basis,_=shared_pca(ref)
            g.pca_center.copy_(center)
            g.pca_basis.copy_(basis[:,:g.pca_basis.shape[1]])
        models[name]=g
        ready[name]=blank_capture(ref)
    seen=np.zeros(len(stage.image_ids),int)
    for f in range(7):
        fold=read_data('train',t,f,archive_only=audit)
        sources.append(fold.src)
        images=np.flatnonzero(np.isin(full.stage.image_ids,fold.stage.image_ids))
        own,people,rows=capture_rows(full.stage,fold.stage,images)
        seen[images]+=1
        for name in arms:
            data,heads=compose(fold,name)
            result=prepare(data,heads,models[name],fold.q,ARMS[name][2])
            ready[name].aligned[people]=result.aligned[rows]
            ready[name].reference[people]=result.reference[rows]
            ready[name].image_means[images]=result.image_means[own]
    assert (seen==1).all()
    # Each fit updates a separate deterministic CPU network. Keep the GPU
    # workers free to train the next visual task and cap host memory use.
    from concurrent.futures import ThreadPoolExecutor
    def train_one(name):
        h=gates.train_prepared(ready[name],models[name],full.stage.targets,100)
        print(t,name,h['final_bce'],flush=True)
        return h
    with ThreadPoolExecutor(max_workers=5) as pool:
        history=dict(zip(arms,pool.map(train_one,arms)))
    state={name:m.state_dict() for name,m in models.items()}
    error=max(float((state['B'][k]-v).abs().max()) for k,v in original_gate(t).items())
    assert error < 1e-7, ('gate B mismatch',error)
    train.save_atomic(dest,state)
    write_json(dest.with_suffix('.json'),dict(sha256=sha256_file(dest),sources=sources,
               task=t,reference_error=error,history=history,people=len(full.stage.targets),images=len(seen)))


def model_for(state):
    model=gates.build(state['head_weights'],state['head_biases'],1.)
    model.load_state_dict(state,strict=True)
    return model.eval()


@torch.no_grad()
def audit_val(t):
    data=read_data('val',t,archive_only=True)
    states=torch.load(ROOT/f'audit/task{t}.pt',map_location='cpu',weights_only=True)
    stage,heads=compose(data,'E')
    model=model_for(states['E'])
    pred=model.forward_prepared(prepare(stage,heads,model,data.q,'all'))[0].numpy()
    with np.load(ARCHIVE/'formal/val_predictions.npz') as a:
        lookup={p:i for i,p in enumerate(a['roster_ids'])}
        r=[lookup[p] for p in stage.sample_ids]
        reference=a['G'][r][:,list(task_indices(t))]
        np.testing.assert_allclose(pred,reference,rtol=0,atol=2e-6)
    print('Task',t,'E validation logit replay max error',np.abs(pred-reference).max(),flush=True)


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    task=int(sys.argv[2])
    audit=sys.argv[1]=='audit'
    fit(task,audit)
    if audit:
        audit_val(task)
