"""Choose the global equal-weight hard BCE threshold on Validation; test the locked winner."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_k7_text import K7, seven_gate
from scripts.emotic.evaluate_d9_relation import write_json

ROOT = Path('output/d9_k7_threshold/seed1')
BASE = Path('../multi-lane-main-d9-k7-hard-loss/output/d9_k7_hard_loss/seed1/formal')
GRID = {f'tau{i:02d}':i for i in range(5,100,5)}
CONTRASTS = dict(winner_minus_030={'winner':1.,'prior030':-1.},
                 winner_minus_soft={'winner':1.,'soft':-1.})


def select(results):
    return min(GRID, key=lambda k:(-results[k]['final_mAP'], abs(GRID[k]-30), GRID[k]))


def baseline(split):
    summary = BASE/f'{split}_summary.json'
    lock = BASE/'validation_seal.json'
    if split == 'val':
        require_digest(summary,read(lock)['files'][summary.name])
    record = read(summary)
    if split == 'test':
        require_digest(lock, record['validation_seal_sha256'])
    path = BASE/f'{split}_predictions.npz'
    require_digest(path,record['prediction_sha256'])
    with np.load(path,allow_pickle=False) as old:
        return {k:old[k] for k in ('roster_ids','image_ids','teacher_prob','A','hard_equal','targets26','row_ids')}


def evaluate(split, keys, smoke):
    ref = baseline(split)
    ids = ref['roster_ids']
    offsets = {p:i for i,p in enumerate(ids)}
    if len(offsets) != len(ids):
        raise ValueError('Duplicate archived person IDs')
    def provide(key,task,people,face):
        rows = [offsets[p] for p in people]
        q = ref['teacher_prob'][rows][:,list(task_indices(task))]
        # Passing 0/1 to the existing hard_equal path preserves the mask exactly.
        return (q.astype(np.float32) > np.float32(GRID[key]/100)).astype(np.float64)
    heads, provenance = visual.predict_split(split, {k:('hard_equal',.001) for k in keys},
                                             100 if smoke else None, gate_source=K7,
                                             gate_reader=seven_gate, teacher_provider=provide)
    for task,h in enumerate(heads):
        rows = [offsets[p] for p in h['roster_ids']]
        if not smoke and len(rows) != len(ids):
            raise ValueError('Incomplete evaluation roster')
        for field in ('image_ids','row_ids','targets26'):
            np.testing.assert_array_equal(h[field],ref[field][rows])
        cols = list(task_indices(task))
        np.testing.assert_array_equal(h['teacher_prob'],ref['teacher_prob'][rows][:,cols])
        h['soft'] = ref['A'][rows][:,cols]
        h['prior030'] = ref['hard_equal'][rows][:,cols]
        if 'tau30' in keys:
            # A smoke subset has different matrix batch sizes from the full archive.
            np.testing.assert_allclose(h['tau30'],h['prior030'],rtol=0,atol=1e-10)
            np.testing.assert_array_equal(h['tau30'].astype(np.float32),h['prior030'].astype(np.float32))
        if split == 'test':
            h['winner'] = h[keys[0]]
    return heads,provenance


def run(split, smoke):
    if smoke and split != 'val':
        raise ValueError('Smoke uses Validation only')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out = ROOT/('smoke' if smoke else 'formal')
    out.mkdir(parents=True,exist_ok=True)
    config = dict(seed=1,protocol='B5-C3',folds=7,family='hard_equal',step=.001,threshold_percent=GRID,
                  rule='maximum final Validation mAP, then nearest to 30, then lower threshold',
                  baseline_seal=sha256_file(BASE/'validation_seal.json'),gate_seal=sha256_file(K7/'eight/validation_seal.json'),
                  code=sha256_file(Path(__file__)),predict_code=sha256_file(Path(visual.__file__)),smoke=smoke)
    seal_sha = None
    seal = out/'validation_seal.json'
    if split == 'test' or seal.exists():
        seal_sha = verify_seal(out,config)
        if split == 'val':
            return
    summary = out/f'{split}_summary.json'
    path = out/f'{split}_predictions.npz'
    if split == 'test' and summary.exists():
        old = read(summary)
        require_digest(path,old['prediction_sha256'])
        require_digest(seal,old['validation_seal_sha256'])
        return
    keys = list(GRID) if split == 'val' else [read(out/'val_summary.json')['selected']]
    heads, source = evaluate(split,keys,smoke)
    if split == 'val':
        methods = (*keys,'soft')
        report = metrics.summarize(heads,draws=1,methods=methods,contrasts={},with_teacher=False)
        winner = select(report['aggregate'])
    else:
        methods = ('winner','prior030','soft')
        report = metrics.summarize(heads,draws=400,methods=methods,contrasts=CONTRASTS,with_teacher=False)
        winner = keys[0]
    archive_predictions(path,heads,methods)
    report.update(split=split,selected=winner,threshold=GRID[winner]/100,config=config,inputs=source,
                  prediction_sha256=sha256_file(path),validation_seal_sha256=seal_sha)
    write_json(summary,report)
    if split == 'val':
        write_json(seal,dict(config=config,files={p.name:sha256_file(p) for p in (path,summary)}))
    print(split,'selected',winner, report['aggregate'][winner if split=='val' else 'winner'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=('val','test'))
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.split,args.smoke)
