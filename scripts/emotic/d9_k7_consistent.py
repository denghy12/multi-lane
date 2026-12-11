"""Compare gates trained on corrected vs uncorrected OOF CLS under identical inference."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_k7_consistent_fit as fitting
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_full_gate import archive_predictions,verify_seal
from scripts.emotic.d9_k7_consistent_fit import PRIOR,K7,DIRECT_SOFT,DIRECT_SOFT_STEP
from scripts.emotic.d9_k7_text import seven_gate
from scripts.emotic.evaluate_d9_relation import write_json


DIRECT_REFERENCE = Path('../multi-lane-main-d9-direct-step/output/d9_direct_step/seed1/formal')


def new_gate(task,heads,signed,*,family='hard_equal',step=.001,root=None):
    gate,_,old_sha=seven_gate(task,heads,signed)
    if root is None:
        root = fitting.output_root(family)
    path=root/'formal/fit'/f'task{task}.pt'
    record=read(path.with_suffix('.json'))
    if (record.get('family','hard_equal') != family or record.get('step', .001) != step
            or record['task'] != task or record['smoke'] or record['source_gate_sha'] != old_sha):
        raise ValueError('Gate fit identity differs from deployment')
    require_digest(path,record['sha256'])
    fit=torch.load(path,map_location='cpu',weights_only=True)
    for k,v in gate.state_dict().items():
        if not k.startswith('network.'):
            torch.testing.assert_close(v,fit['state'][k],rtol=0,atol=0)
    gate.load_state_dict(fit['state'])
    return gate.eval(),fit['means'],record['sha256']


def evaluate(split,smoke,family='hard_equal'):
    base=fitting.output_root(family)
    step = DIRECT_SOFT_STEP if family == DIRECT_SOFT else .001
    prior = DIRECT_REFERENCE if family == DIRECT_SOFT else PRIOR
    prior_field = {'soft':'A', 'hard':'discrete', 'hard_equal':'hard_equal', DIRECT_SOFT:'step30'}[family]
    root=base/('smoke' if smoke else 'formal')
    root.mkdir(parents=True,exist_ok=True)
    config=dict(seed=1,folds=7,step=step,threshold=None if family in ('soft',DIRECT_SOFT) else .30,family=family,smoke=smoke,
                train='correct OOF CLS then fit',steps=100,eval='correct then route',
                baseline_seal=sha256_file(prior/'validation_seal.json'),
                fits=[sha256_file(base/'formal/fit'/f'task{i}.json') for i in range(8)],
                code=[sha256_file(Path(f)) for f in (__file__,fitting.__file__,visual.__file__)])
    seal=root/'validation_seal.json'
    prior_seal=None
    if split=='test' or seal.exists():
        prior_seal=verify_seal(root,config)
        if split=='val':
            return
    path=root/f'{split}_predictions.npz'
    summary=path.with_name(f'{split}_summary.json')
    if summary.exists() and split=='test':
        ref=read(summary)
        require_digest(path,ref['prediction_sha256'])
        require_digest(seal,ref['validation_seal_sha256'])
        return
    results={}
    provenance={}
    for name,loader in [('old',seven_gate),('new',partial(new_gate,family=family,step=step))]:
        heads,source=visual.predict_split(split,{name:(family,step)},100 if smoke else None,
                                          gate_source=K7,gate_reader=loader)
        results[name]=heads
        provenance[name]=source
    prev=prior/f'{split}_summary.json'
    if split=='val':
        require_digest(prev,read(prior/'validation_seal.json')['files'][prev.name])
    reference = read(prev)
    if split == 'test':
        require_digest(prior/'validation_seal.json',reference['validation_seal_sha256'])
    if family == DIRECT_SOFT and (reference['selected'], reference['step']) != (prior_field, step):
        raise ValueError('Expected the locked direct soft-BCE baseline step')
    baseline=prior/f'{split}_predictions.npz'
    require_digest(baseline,reference['prediction_sha256'])
    heads=results['new']
    with np.load(baseline) as saved:
        ids=heads[0]['roster_ids']
        index={p:i for i,p in enumerate(saved['roster_ids'])}
        rows=[index[p] for p in ids]
        for k in ('image_ids','targets26','row_ids'):
            np.testing.assert_array_equal(heads[0][k],saved[k][rows])
        if not smoke and len(rows)!=len(index):
            raise ValueError('Incomplete roster')
        for h,old in zip(heads,results['old']):
            for k in ('roster_ids','image_ids','targets26','row_ids','teacher_prob'):
                np.testing.assert_array_equal(h[k],old[k])
            h['old']=old['old']
        before=np.concatenate([h['old'] for h in heads],axis=1)
        np.testing.assert_allclose(before,saved[prior_field][rows],rtol=0,atol=1e-9)
        replay=float(np.max(np.abs(before-saved[prior_field][rows])))
        np.testing.assert_array_equal(np.concatenate([h['teacher_prob'] for h in heads],axis=1),saved['teacher_prob'][rows])
    methods=('old','new')
    report=metrics.summarize(heads,draws=10 if smoke else 400,methods=methods,
                             contrasts=dict(training={'new':1.,'old':-1.}),with_teacher=False)
    archive_predictions(path,heads,methods)
    report.update(config=config,inputs=provenance,replay=replay,prediction_sha256=sha256_file(path),
                  validation_seal_sha256=prior_seal)
    write_json(summary,report)
    if split=='val':
        write_json(seal,dict(config=config,files={p.name:sha256_file(p) for p in (path,summary)}))
    print(split,report['aggregate'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('fit','val','test'))
    parser.add_argument('--task',type=int,choices=range(8))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--family',choices=(*fitting.FAMILIES,DIRECT_SOFT),default='hard_equal')
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.phase=='fit':
        if args.task is None:
            parser.error('Fit requires a task')
        step = DIRECT_SOFT_STEP if args.family == DIRECT_SOFT else .001
        fitting.train(args.task,args.smoke,args.family,step=step)
    elif args.smoke and args.phase=='test':
        parser.error('Use Validation for smoke')
    else:
        evaluate(args.phase,args.smoke,args.family)
