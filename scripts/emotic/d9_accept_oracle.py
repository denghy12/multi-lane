"""Label-aware feature diagnostics. Never use these masks at inference or for training."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_accept_search as oracle
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_full_gate import verify_seal
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_vi_repair import checked_gate
from scripts.emotic.d9_vi_strict import OLD, STEP, digest, gates
from scripts.emotic.evaluate_d9_relation import write_json

SOURCE = Path('../multi-lane-main-d9-vi-strict/output/d9_vi_strict/seed1/formal')
ROOT = Path('output/d9_accept_oracle/seed1')
METHODS = ('off','on','local','search','endpoint')
FIELDS = ('roster_ids','image_ids','row_ids','targets26','q_fixed_baseline','baseline')


def settings(smoke):
    return dict(purpose='hindsight only, never deploy', seed=1, step=STEP, protocol='B5-C3',
                search='per head on final roster; prefixes retrospective only',
                max_bits=oracle.MAX_BITS, sweeps=oracle.SWEEPS, smoke=smoke,
                unscored='keep on for selective methods, no label available',
                code=[digest(Path(p)) for p in (__file__, oracle.__file__)],
                baseline_seal=digest(SOURCE/'validation_seal.json'),
                fits=[digest(OLD/f'formal/fit/task{i}.json') for i in range(8)])


@lru_cache(None)
def load(split,smoke):
    seal = SOURCE/'validation_seal.json'
    info = read(seal)
    if info['selected']!='baseline' or info['config']['step']!=STEP:
        raise ValueError('Unexpected source experiment')
    meta = SOURCE/f'{split}_summary.json'
    if split=='val':
        require_digest(meta,info['files'][meta.name])
    record = read(meta)
    if split=='test':
        require_digest(seal,record['validation_seal_sha256'])
    if info['config'] != record['config']:
        raise ValueError('Protocol changed')
    archive = SOURCE/f'{split}_predictions.npz'
    require_digest(archive,record['prediction_sha256'])
    with np.load(archive) as a:
        ref = {k:a[k] for k in FIELDS}
    base = record['sources']['baseline']
    legacy = visual.legacy
    sig = read(gates.K7/'eight/validation_seal.json')
    require_digest(visual.LEGACY/'validation_seal.json',sig['source_sha256'])
    block,scored = legacy.read_capture(visual.LEGACY, split, 7, False,
                                       sig['source_sha256'] if split=='test' else None)
    require_digest(visual.LEGACY/f'{split}.npz',base['cls_sha256'])
    state = legacy.checkpoint_state(block.identity)
    np.testing.assert_array_equal(ref['roster_ids'],block.roster_ids)
    np.testing.assert_array_equal(ref['image_ids'],np.repeat(block.image_ids,block.counts))
    valid = ref['row_ids']>=0
    np.testing.assert_array_equal(scored.sample_ids[ref['row_ids'][valid]],block.roster_ids[valid])
    np.testing.assert_array_equal(scored.targets.numpy()[ref['row_ids'][valid]],ref['targets26'][valid])
    if not np.isfinite(ref['q_fixed_baseline']).all() or not np.isin(ref['targets26'],[0,1]).all():
        raise ValueError('Invalid reference')
    chosen = np.arange(len(block.counts))
    if smoke:
        chosen = np.unique(np.r_[np.linspace(0,len(chosen)-1,64,dtype=int),block.counts.argmax()])
    keep = np.repeat(np.isin(np.arange(len(block.counts)),chosen),block.counts)
    sizes = block.counts[chosen]
    ref = {k:a[keep] for k,a in ref.items()}
    owners = torch.arange(len(sizes)).repeat_interleave(torch.from_numpy(sizes))
    stage = dict(image_ids=block.image_ids[chosen],counts=sizes,roster_inverse=owners,
                 inverse=owners,roster_reliable=block.roster_reliable[keep],
                 score_rows=torch.arange(len(owners)))
    return ref,stage,block.cls[keep],state,record,sig['inputs']


@torch.inference_mode()
def solve(job):
    split,smoke,task = job
    ref,common,features,state,record,signed = load(split,smoke)
    cols = list(task_indices(task))
    # The original evaluator stored four gates per task, baseline first.
    fits = record['config']['fits']
    if len(fits) != 32:
        raise ValueError('Unexpected source fit order')
    require_digest(OLD/f'formal/fit/task{task}.json',fits[4*task])
    gate,_,sha = checked_gate(OLD,task,visual.legacy.head_rows(state,task),signed)
    if sha != record['sources']['baseline']['per_head'][task]['gate_sha256']:
        raise ValueError('Changed gate weights')
    stage = SimpleNamespace(cls=features[:,task],**common)
    head = oracle.FrozenHead(stage,gate,ref['q_fixed_baseline'][:,cols])
    target = ref['targets26'][:,cols].astype(float)
    np.testing.assert_allclose(head.replay(np.ones_like(target)),ref['baseline'][:,cols],
                               rtol=0.,atol=1e-9)
    methods,audit = oracle.search(head,target,ref['row_ids'],sweeps=1 if smoke else oracle.SWEEPS)
    audit['gate'] = sha
    audit['task'] = task
    audit['replay'] = float(np.abs(methods['on']-ref['baseline'][:,cols]).max())
    print(split,task,'joint images',audit['joint_images'],'large images',audit['large_images'],
          'AP passes',audit['trace'],'bound',np.mean(audit['upper_class_ap']),flush=True)
    return dict(methods,**{k:ref[k] for k in FIELDS[:4]}), audit


def evaluate(split,smoke):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if smoke and split!='val':
        raise ValueError('Only smoke on Validation')
    root = ROOT/('smoke' if smoke else 'formal')
    root.mkdir(parents=True,exist_ok=True)
    config = settings(smoke)
    seal = root/'validation_seal.json'
    locked = verify_seal(root,config) if split=='test' or seal.exists() else None
    if split=='val' and locked:
        return
    ref,_,_,_,record,_ = load(split,smoke)
    # Preload checked archives once and share pages read-only between CPU workers.
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('fork')) as pool:
        heads,audits = zip(*pool.map(solve,[(split,smoke,t) for t in range(8)]))
    values = metrics.summarize(heads,draws=2 if smoke else 400,methods=METHODS,with_teacher=False,
                                contrasts={'on_minus_off':{'on':1.,'off':-1.}})
    if not smoke:
        for i,st in enumerate(values['stages']):
            expected = record['stages'][i]['metrics']['baseline']
            for key in ('mAP','image_bce'):
                np.testing.assert_allclose(expected[key],st['metrics']['on'][key],rtol=0,atol=1e-9)
    arrays = {k:ref[k] for k in FIELDS[:4]}
    for field in (*METHODS,'local_mask','search_mask','lower_logits','upper_logits'):
        arrays[field] = np.concatenate([h[field] for h in heads],axis=1)
    use = ref['row_ids']>=0
    for st in values['stages']:
        width = st['width']
        eligible = use & ref['targets26'][:,:width].any(1)
        upper = oracle.optimistic_ap(arrays['lower_logits'][eligible,:width],
                                     arrays['upper_logits'][eligible,:width],
                                     ref['targets26'][eligible,:width].astype(float))
        st['optimistic_ap'] = upper.tolist()
        st['optimistic_map'] = float(upper.mean())
        if st['metrics']['search']['mAP']>upper.mean()+1e-7:
            raise ValueError('Invalid AP bound')
    y = ref['targets26'][use]
    change = (arrays['on'][use]-arrays['off'][use])*(2*y-1)
    diag = dict(helpful=int((change>1e-10).sum()),harmful=int((change < -1e-10).sum()),
                same=int((np.abs(change)<=1e-10).sum()),people=int(use.sum()),
                local_accept=float(arrays['local_mask'][use].mean()),
                search_accept=float(arrays['search_mask'][use].mean()),
                avg_abs_logit_change=float(np.abs(change).mean()))
    path = root/f'{split}_hindsight.npz'
    save_npz(path,**arrays)
    meta = root/f'{split}_summary.json'
    write_json(meta,dict(values,config=config,audit=audits,diagnostics=diag,source=record['prediction_sha256'],
                         validation_seal_sha256=locked,prediction_sha256=digest(path)))
    if split=='val':
        write_json(seal,dict(config=config,files={p.name:digest(p) for p in [path,meta]}))
    print('HINDSIGHT ONLY',split,values['aggregate'],'upper',values['stages'][-1]['optimistic_map'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=('val','test'))
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    evaluate(args.split,args.smoke)
