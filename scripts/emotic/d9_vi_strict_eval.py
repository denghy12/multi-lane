"""Lock validation selection before running the same four B5-C3 policies on Test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from multi_lane.track_a.runner import task_indices
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_full_gate import verify_seal, archive_predictions
from scripts.emotic.d9_vi_repair import checked_gate, stats
from scripts.emotic.d9_vi_strict import (
    ARMS, OLD, ROOT, SOURCE, STEP, digest, gates, inputs, params, teacher,
)
from scripts.emotic.evaluate_d9_relation import write_json

METHODS = ('baseline', *ARMS)


def predict(job):
    name, split, smoke = job
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    base = OLD if name == 'baseline' else ROOT/name
    data, x = inputs(split)
    positions = {p:i for i,p in enumerate(data['ids'])}
    original = [read(OLD/f'teacher/task{t}.json') for t in range(8)]
    records = [read(base/f'teacher/task{t}.json') for t in range(8)]
    gains = {'trust':[r['deployment']['trust'] for r in records]} if name == 'trust' else {}

    def provide(method, task, people, face):
        ix = [positions[p] for p in people]
        np.testing.assert_array_equal(data['face'][ix],face)
        info = records[task]
        if name != 'baseline':
            require_digest(OLD/f'teacher/task{task}.json', info['source'])
        if name == 'negative':
            path = ROOT/f'parts/task{task}/fold-1.pt'
            seal = info['folds']['-1']
        else:
            path = SOURCE/f'teachers/align/task{task}/fold-1.pt'
            seal = original[task]['folds']['-1']
        require_digest(path.with_suffix('.json'), seal)
        require_digest(path, read(path.with_suffix('.json'))['sha256'])
        model = teacher.PersonTeacher(len(task_indices(task)))
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['state'])
        # Reproduce the archived full-batch float32 GEMM even for the
        # 100-image smoke subset. Select rows after the teacher forward.
        if smoke:
            logits = model.eval()(x).detach().numpy()[ix].astype(float)
        else:
            logits = model.eval()(x[ix]).detach().numpy().astype(float)
        if name == 'negative':
            return expit(logits/info['deployment']['negative_temp'])
        if name == 'calibration':
            return expit(logits*info['deployment']['slope']+info['deployment']['bias'])
        return expit(logits/original[task]['temperature'])

    return visual.predict_split(split, {name:('direct_soft',STEP)}, 100 if smoke else None,
                                task_gains=gains, gate_source=gates.K7,
                                gate_reader=partial(checked_gate,base), teacher_provider=provide)


def roster_counts(images):
    # stats() selects and orders scored rows itself, using full-roster indices.
    _, inv, counts = np.unique(images, return_inverse=True, return_counts=True)
    return counts[inv]


def evaluate(split, smoke):
    if smoke and split != 'val':
        raise ValueError('No Test smoke')
    root = ROOT/('smoke' if smoke else 'formal')
    root.mkdir(exist_ok=True, parents=True)
    config = params()
    config['eval'] = digest(Path(__file__))
    config['fits'] = [digest(path/f'formal/fit/task{t}.json') for t in range(8)
                      for path in (OLD, *(ROOT/n for n in ARMS))]
    config['smoke'] = smoke
    seal = root/'validation_seal.json'
    locked = verify_seal(root,config) if seal.exists() or split=='test' else None
    if locked and split=='val':
        print('Validation already locked')
        return
    if split == 'test' and (root/'test_summary.json').exists():
        final = read(root/'test_summary.json')
        require_digest(seal,final['validation_seal_sha256'])
        require_digest(root/'test_predictions.npz',final['prediction_sha256'])
        print(final['aggregate'])
        return
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = dict(zip(METHODS, pool.map(predict,[(n,split,smoke) for n in METHODS])))
    heads = result['baseline'][0]
    original = SOURCE/'formal'
    summary = read(original/f'{split}_summary.json')
    if split == 'val':
        require_digest(original/'val_summary.json',read(original/'validation_seal.json')['files']['val_summary.json'])
    else:
        require_digest(original/'validation_seal.json', summary['validation_seal_sha256'])
    prev = original/f'{split}_predictions.npz'
    require_digest(prev, summary['prediction_sha256'])
    with np.load(prev) as saved:
        lookup = {p:i for i,p in enumerate(saved['roster_ids'])}
        indices = [lookup[p] for p in heads[0]['roster_ids']]
        if not smoke and len(indices) != len(lookup):
            raise ValueError('Incomplete roster')
        reference, q = saved['G'][indices], saved['q_fixed_G'][indices]
        for key in ('roster_ids','image_ids','row_ids','targets26'):
            np.testing.assert_array_equal(saved[key][indices],heads[0][key])
    for t,h in enumerate(heads):
        for name in METHODS:
            g = result[name][0][t]
            for key in ('roster_ids','image_ids','row_ids','targets26'):
                np.testing.assert_array_equal(h[key],g[key])
            h[name] = g[name]
            h['q_fixed_'+name] = g['q_'+name]
        h['teacher_prob'] = h['q_baseline']
        cols = list(task_indices(t))
        np.testing.assert_allclose(h['baseline'], reference[:,cols], atol=1e-8,rtol=0.)
        np.testing.assert_allclose(h['q_baseline'], q[:,cols], atol=1e-8,rtol=0.)
        np.testing.assert_array_equal(h['q_baseline'],h['q_fixed_trust'])
    comparisons = {n+'_vs_baseline':{n:1.,'baseline':-1.} for n in ARMS}
    values = metrics.summarize(heads, methods=METHODS, contrasts=comparisons,
                               with_teacher=False, draws=5 if smoke else 400)
    if not smoke:
        for key,val in summary['aggregate']['G'].items():
            np.testing.assert_allclose(values['aggregate']['baseline'][key],val,atol=1e-9,rtol=0.)
    counts = roster_counts(heads[0]['image_ids'])
    values['teacher_quality'] = {n:stats(heads,n,counts) for n in METHODS}
    archive = root/f'{split}_predictions.npz'
    report = root/f'{split}_summary.json'
    archive_predictions(archive, heads, (*METHODS,*['q_fixed_'+n for n in METHODS]))
    write_json(report, dict(values, config=config, prediction_sha256=digest(archive),
                            sources={n:result[n][1] for n in METHODS}, validation_seal_sha256=locked))
    if split == 'val':
        selected = max(METHODS,key=lambda n:values['aggregate'][n]['final_mAP'])
        write_json(seal,dict(config=config,selected=selected,
                             files={p.name:digest(p) for p in [report,archive]}))
    print(split, 'selected by Validation',read(seal)['selected'],values['aggregate'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=['val','test'])
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    evaluate(args.split,args.smoke)
