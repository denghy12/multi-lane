"""Validation-locked, label-free selection of per-person, per-emotion guidance."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_accept_policy as policy
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic.d9_a_eight_eval import read, require_digest
# Only the verified loader for the original frozen visual and teacher outputs.
# No hindsight masks, search predictions or hindsight files are loaded.
from scripts.emotic.d9_accept_oracle import load
from scripts.emotic.d9_cocoer_full_gate import verify_seal
from scripts.emotic.d9_learn_accept_fit import directory, base_config
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_vi_repair import checked_gate
from scripts.emotic.d9_vi_strict import OLD, digest
from scripts.emotic.evaluate_d9_relation import write_json

CANDIDATES = ('baseline',)+policy.POLICIES
METHODS = CANDIDATES+tuple(n+s for n in policy.POLICIES for s in ('_swap','_mean'))
FIELDS = ('roster_ids','image_ids','row_ids','targets26')


def exchange(counts, face):
    """One seeded cyclic permutation among images of equal size and face count."""
    rng = np.random.default_rng(policy.SEED)
    groups = {}
    for group in np.split(np.arange(len(face)),np.cumsum(counts)[:-1]):
        groups.setdefault((len(group),int(face[group].sum())),[]).append(group)
    other = np.arange(len(face))
    for group in groups.values():
        if len(group)<2:
            continue
        order = rng.permutation(len(group))
        for i,j in zip(order,np.roll(order,1)):
            src,dst = group[i],group[j]
            other[src[np.argsort(face[src],kind='stable')]] = dst[np.argsort(face[dst],kind='stable')]
    np.testing.assert_array_equal(np.sort(other),np.arange(len(face)))
    np.testing.assert_array_equal(face,face[other])
    return other


def configuration(smoke):
    fits = []
    for task in range(8):
        path = directory(False)/f'fit/task{task}.json'
        meta = read(path)
        if meta['config']!=dict(base_config(),task=task,smoke=False):
            raise ValueError('Unexpected training configuration')
        require_digest(path.with_suffix('.pt'),meta['sha256'])
        fits.append(digest(path))
    return dict(base_config(), smoke=smoke, fits=fits, eval_code=digest(Path(__file__)),
                threshold=.5, swap_seed=policy.SEED, candidates=list(CANDIDATES),
                controls='TRAIN per-class mean strength and matched other image',
                selection='highest final Validation mAP, baseline eligible, ties prefer first')


@torch.no_grad()
def score(job):
    split,smoke,task = job
    ref,common,features,state,record,signed = load(split,smoke)
    cols = list(task_indices(task))
    native = visual.legacy.head_rows(state,task)
    gate,_,sha = checked_gate(OLD,task,native,signed)
    path = directory(False)/f'fit/task{task}.pt'
    if (sha != read(path.with_suffix('.json'))['gate'] or
            sha!=record['sources']['baseline']['per_head'][task]['gate_sha256']):
        raise ValueError('Gate changed')
    result = torch.load(path,map_location='cpu',weights_only=True)
    data = policy.Batch.make(gate,features[:,task],common['roster_reliable'],
                             common['counts'],ref['q_fixed_baseline'][:,cols],native)
    other = exchange(common['counts'],data.face.numpy())
    on,without = data.endpoints(gate)
    pred = dict(baseline=on.numpy())
    residual = float(np.max(np.abs(pred['baseline']-ref['baseline'][:,cols])))
    if residual>1e-9:
        raise ValueError(f'Full-strength replay mismatch {residual}')
    for name,alpha in policy.infer(data,result).items():
        pred['alpha_'+name] = alpha.numpy()
        for suffix,a in [('',alpha),('_swap',alpha[other]),
                         ('_mean',result['means'][name].expand_as(alpha))]:
            pred[name+suffix] = data.predict(gate,a).numpy()
    # No targets or scored-person filter used for any predictions or swaps.
    pred['gain'] = policy.gains(on,without,torch.as_tensor(
        ref['targets26'][:,cols],dtype=torch.double)).numpy()
    if not all(np.isfinite(v).all() for v in pred.values()):
        raise ValueError('Invalid predictions')
    print(split,task,'max replay error',residual,flush=True)
    return dict(pred,**{k:ref[k] for k in FIELDS}),residual


def diagnostics(gain,alpha):
    """AUC for predicting a useful individual term, within each emotion."""
    by_class = []
    for label,delta,a in zip(metrics.CLASS_ORDER,gain.T,alpha.T):
        use = np.abs(delta)>1e-10
        good = delta[use]>0
        n,m = int(good.sum()),int((~good).sum())
        auc = float((rankdata(a[use])[good].sum()-n*(n+1)/2)/(n*m)) if n*m else None
        by_class.append(dict(emotion=label,helps=n,hurts=m,auc=auc,mean=float(a.mean())))
    aucs = [r['auc'] for r in by_class if r['auc'] is not None]
    return dict(macro_auc=float(np.mean(aucs)) if aucs else None,classes=by_class,
                mean_strength=float(alpha.mean()),over_half=float((alpha>=.5).mean()),
                std_within_class=float(alpha.std(0).mean()),
                approx_bce_saved_vs_on=float(((alpha-1)*gain).mean()))


def contrasts():
    pairs = [(n,b) for n in policy.POLICIES for b in ('baseline',n+'_swap',n+'_mean')]
    pairs += [('cls_'+x,'scores_'+x) for x in policy.ACTIONS]
    pairs += [(x+'_'+a,x+'_'+b) for x in policy.INPUTS for a,b in
              [('soft','hard'),('direct','hard'),('direct','soft')]]
    return {n+'_vs_'+b:{n:1.,b:-1.} for n,b in pairs}


def evaluate(split,smoke):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if smoke and split!='val':
        raise ValueError('Validation smoke only')
    root = directory(smoke)
    config = configuration(smoke)
    seal = root/'validation_seal.json'
    locked = verify_seal(root,config) if split=='test' or seal.exists() else None
    if split=='val' and locked:
        return
    ref,common,_,_,record,_ = load(split,smoke)
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('fork')) as pool:
        heads,errors = zip(*pool.map(score,[(split,smoke,t) for t in range(8)]))
    values = metrics.summarize(heads,draws=2 if smoke else 400,methods=METHODS,
                               with_teacher=False,contrasts=contrasts())
    if not smoke:
        for i,st in enumerate(values['stages']):
            expected = record['stages'][i]['metrics']['baseline']
            for key in ('mAP','image_bce'):
                np.testing.assert_allclose(expected[key],st['metrics']['baseline'][key],rtol=0,atol=1e-9)
    selected = (max(CANDIDATES,key=lambda n:values['aggregate'][n]['final_mAP'])
                if split=='val' else read(seal)['selected'])
    arrays = {k:ref[k] for k in FIELDS}
    for field in (*METHODS,'gain',*('alpha_'+n for n in policy.POLICIES)):
        arrays[field] = np.concatenate([h[field] for h in heads],axis=1)
    use = ref['row_ids']>=0
    arrays['other'] = exchange(common['counts'],np.asarray(common['roster_reliable']))
    diag = {n:diagnostics(arrays['gain'][use],arrays['alpha_'+n][use]) for n in policy.POLICIES}
    path = root/f'{split}_predictions.npz'
    save_npz(path,**arrays)
    summary = root/f'{split}_summary.json'
    write_json(summary,dict(values,config=config,diagnostics=diag,selected=selected,
                             max_error=max(errors),swap_people=int(((arrays['other']!=np.arange(len(use)))&use).sum()),
                             source=record['prediction_sha256'],validation_seal_sha256=locked,
                             prediction_sha256=digest(path)))
    if split=='val':
        write_json(seal,dict(config=config,selected=selected,files={p.name:digest(p) for p in [path,summary]}))
    print(split,'Validation choice',selected,values['aggregate'][selected],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=('val','test'))
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    evaluate(args.split,args.smoke)
