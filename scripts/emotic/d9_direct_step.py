"""Compare a global direct feature step with the seven-fold affine soft-BCE update."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight_metrics import summarize
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_k7_text import K7, seven_gate
from scripts.emotic.evaluate_d9_relation import write_json

ROOT = Path('output/d9_direct_step/seed1')
BASE = Path('../multi-lane-main-d9-k7-text/output/d9_k7_text/seed1/formal')
GRID = {f'step{i}': i/10000 for i in (5, 10, 15, 20, 25, 30, 40)}


def check_controls(split, heads, smoke):
    meta = BASE/f'{split}_summary.json'
    seal = BASE/'validation_seal.json'
    if split == 'val':
        require_digest(meta, read(seal)['files'][meta.name])
    else:
        require_digest(seal, read(meta)['validation_seal_sha256'])
    path = BASE/f'{split}_predictions.npz'
    require_digest(path, read(meta)['prediction_sha256'])
    with np.load(path) as ref:
        ix = {p:i for i,p in enumerate(ref['roster_ids'])}
        rows = [ix[p] for p in heads[0]['roster_ids']]
        if not smoke and len(rows) != len(ix):
            raise ValueError('Changed evaluation roster')
        for key in ('image_ids','row_ids','targets26'):
            np.testing.assert_array_equal(heads[0][key], ref[key][rows])
        for task, head in enumerate(heads):
            cols = list(task_indices(task))
            for arm, old in [('off','k7_off'),('affine','k7_on'),('teacher_prob','teacher_prob')]:
                np.testing.assert_allclose(head[arm], ref[old][rows][:,cols], rtol=0, atol=1e-10)


def run(split, smoke):
    root = ROOT/('smoke' if smoke else 'formal')
    root.mkdir(parents=True,exist_ok=True)
    config = dict(protocol='B5-C3',seed=1,folds=7,grid=GRID,teacher='positive CLIP / continuous q',
                  loss='equal BCE, sum over task classes', selection='max final validation mAP, tie smaller step',
                  affine_step=.001,smoke=smoke,base=sha256_file(BASE/'validation_seal.json'),
                  gates=sha256_file(K7/'eight/validation_seal.json'),
                  code=[sha256_file(Path(f)) for f in (__file__,visual.__file__)])
    seal = root/'validation_seal.json'
    seal_sha = None
    if split == 'test' or seal.exists():
        seal_sha = verify_seal(root,config)
        if split == 'val':
            return
    keys = list(GRID) if split == 'val' else [read(root/'val_summary.json')['selected']]
    candidates = dict(off=('soft',0.),affine=('soft',.001))
    candidates.update({k:('direct_soft', GRID[k]) for k in keys})
    heads, source = visual.predict_split(split,candidates,100 if smoke else None,gate_source=K7,gate_reader=seven_gate)
    check_controls(split,heads,smoke)
    contrasts = {} if split=='val' else {b:{keys[0]:1., b:-1.} for b in ('affine','off')}
    report = summarize(heads,draws=1 if split=='val' else 400, methods=tuple(candidates),
                       contrasts=contrasts,with_teacher=False)
    selected = min(keys,key=lambda k:(-report['aggregate'][k]['final_mAP'],GRID[k]))
    path = root/f'{split}_predictions.npz'
    archive_predictions(path,heads,tuple(candidates))
    out = root/f'{split}_summary.json'
    write_json(out,dict(report, selected=selected,step=GRID[selected],split=split,config=config,
                        sources=source,prediction_sha256=sha256_file(path),validation_seal_sha256=seal_sha))
    if split=='val':
        write_json(seal,dict(config=config,files={p.name:sha256_file(p) for p in (out,path)}))
    print(split,selected,report['aggregate'][selected],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=('val','test'))
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.smoke and args.split!='val':
        parser.error('Smoke uses Validation')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split,args.smoke)
