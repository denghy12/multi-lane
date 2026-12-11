"""Evaluate the same two seven-fold routers on newly trained full-TRAIN branches."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import set_seed, task_indices
from scripts.emotic import d9_cls_gate_eight_capture as capture
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_b_refine_predict import predict_task
from scripts.emotic.d9_cls_gate_eight_eval import head_rows
from scripts.emotic.d9_cocoer_eight_metrics import summarize
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_image_gate_extract import OriginalImages
from scripts.emotic.d9_k7_consistent import new_gate
from scripts.emotic.d9_k7_text import K7, seven_gate
from scripts.emotic.d9_oof_shrink_model import build
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_d9_relation_training import load_evaluation_model, read_state
from scripts.emotic.run_r1_frozen_cross_view import input_paths

ROOT = Path('output/d9_stage1_text/seed1')
PRIOR = Path('../multi-lane-main-d9-k7-consistent/output/d9_k7_consistent/seed1')
ARMS = ('raw_gate', 'corrected_gate')


def transferred_gate(task, heads, arm):
    path = K7/f'fit/task{task}.pt'
    signed = read(K7/'eight/validation_seal.json')['inputs']
    require_digest(path, signed[f'fit/task{task}.pt'])
    state = torch.load(path, weights_only=True, map_location='cpu')['models']['B']
    source_heads = state['head_weights'], state['head_biases']
    if arm == 'raw_gate':
        old, means, digest = seven_gate(task, source_heads, signed)
    else:
        old, means, digest = new_gate(task, source_heads, signed, family='hard_equal', root=PRIOR)
    gate = build(*heads, 1.)
    gate.network.load_state_dict(old.network.state_dict())
    gate.pca_center.copy_(old.pca_center)
    gate.pca_basis.copy_(old.pca_basis)
    # Verify that transferring to the *original* branch heads is an exact replay.
    expected = {'head_weights','head_biases','full_pseudoinverse'}
    for k,v in gate.state_dict().items():
        if k not in expected:
            torch.testing.assert_close(v,old.state_dict()[k],rtol=0,atol=0)
    return gate.eval(), means, digest


@torch.inference_mode()
def evaluate(split, smoke):
    phase = 'smoke' if smoke else 'formal'
    last = 1 if smoke else 7
    root = ROOT/phase
    branches = root/'branches'
    cfg = read(branches/'config.json')
    checkpoint = branches/f'compact_checkpoints/task{last}.pth'
    config = dict(seed=1, training=cfg, checkpoint=sha256_file(checkpoint),
                  reference=sha256_file(PRIOR/'formal/validation_seal.json'),
                  corrected_fit=[sha256_file(PRIOR/f'formal/fit/task{t}.pt') for t in range(last+1)],
                  raw_gate_seal=sha256_file(K7/'eight/validation_seal.json'), code=sha256_file(Path(__file__)))
    seal = verify_seal(root,config) if split == 'test' else None
    summary = PRIOR/f'formal/{split}_summary.json'
    if split == 'val':
        require_digest(summary, read(PRIOR/'formal/validation_seal.json')['files'][summary.name])
    else:
        require_digest(PRIOR/'formal/validation_seal.json', read(summary)['validation_seal_sha256'])
    prior_pred = summary.with_name(f'{split}_predictions.npz')
    require_digest(prior_pred, read(summary)['prediction_sha256'])
    with np.load(prior_pred) as data:
        prior = {k:data[k] for k in data.files}
    native,_ = capture.read_native(split,7)
    ids, reliable = native['sample_ids'],native['reliable']
    if smoke:
        ids,reliable=ids[:64],reliable[:64]
    data=OriginalImages(input_paths(),split,ids,reliable,False)
    by_id={p:i for i,p in enumerate(prior['roster_ids'])}
    rows=np.array([by_id[p] for p in data.sample_ids])
    counts=np.array([len(x) for x in data.rows])
    owners=torch.from_numpy(np.repeat(np.arange(len(counts)),counts))
    image_ids=np.array(data.names)
    np.testing.assert_array_equal(prior['image_ids'][rows],image_ids[owners.numpy()])
    if not smoke and sorted(rows.tolist()) != list(range(len(by_id))):
        raise ValueError('Changed evaluation roster')
    model=load_evaluation_model(branches,last).eval().requires_grad_(False)
    cls,_=capture.capture_features(model,data,split,last,branches_only=True)
    state=read_state(checkpoint,cfg,last)
    detail={}
    heads=[]
    stage=SimpleNamespace(counts=counts,image_ids=image_ids,roster_reliable=torch.tensor(data.face_reliable),
                          roster_inverse=owners,inverse=owners,score_rows=torch.arange(len(rows)))
    for t in range(last+1):
        cols=list(task_indices(t))
        stage.cls=torch.from_numpy(cls[:,t])
        q=prior['teacher_prob'][rows][:,cols]
        entry={k:prior[k][rows] for k in ('roster_ids','image_ids','row_ids','targets26')}
        entry['teacher_prob']=q
        detail[t]={}
        for arm,baseline in zip(ARMS,('old','new')):
            gate,means,digest=transferred_gate(t,head_rows(state,t),arm)
            output,checks=predict_task(stage,gate,means,q,{('hard_equal',.001,None):[arm]})
            entry.update(output)
            entry['prior_'+arm]=prior[baseline][rows][:,cols]
            detail[t][arm]=dict(gate=digest, checks=checks)
        heads.append(entry)
    methods=[name for arm in ARMS for name in ('prior_'+arm,arm)]
    contrasts={arm:{arm:1.,'prior_'+arm:-1.} for arm in ARMS}
    result=summarize(heads, draws=10 if smoke else 400,methods=methods,contrasts=contrasts,with_teacher=False)
    if not smoke:
        original=read(summary)['aggregate']
        for arm,key in zip(ARMS,('old','new')):
            for metric,value in original[key].items():
                np.testing.assert_allclose(result['aggregate']['prior_'+arm][metric], value,rtol=0,atol=1e-8)
    path=root/f'{split}_predictions.npz'
    archive_predictions(path,heads,methods)
    out=root/f'{split}_summary.json'
    write_json(out,dict(result, config=config, per_task=detail, prediction_sha256=sha256_file(path),
                        validation_seal_sha256=seal))
    if split=='val':
        write_json(root/'validation_seal.json',dict(config=config,files={p.name:sha256_file(p) for p in (path,out)}))
    print(split,result['aggregate'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=['val','test'])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.smoke and args.split!='val':
        parser.error('Smoke uses Validation')
    torch.set_num_threads(2)
    set_seed(1,True)
    evaluate(args.split,args.smoke)
