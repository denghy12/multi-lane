"""Compare four fixed loss rules on the frozen seven-fold EMOTIC gate."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, task_indices
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_cocoer_eight_update as correction
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_k7_dual_prompt import PREVIOUS, check_replay, rank_changes
from scripts.emotic.d9_k7_text import K7, seven_gate
from scripts.emotic.evaluate_d9_relation import write_json

ROOT = Path('output/d9_k7_hard_loss/seed1')
ARMS = dict(off=('soft',0.), A=('soft',.001), hard_equal=('hard_equal',.001), discrete=('hard',.001))
CONTRASTS = dict(discrete_minus_soft={'discrete':1.,'A':-1.},
                 hard_equal_minus_soft={'hard_equal':1.,'A':-1.},
                 discrete_minus_hard_equal={'discrete':1.,'hard_equal':-1.},
                 discrete_minus_off={'discrete':1.,'off':-1.})


def diagnostics(heads):
    report = {}
    for t, h in enumerate(heads):
        use = h['row_ids'] >= 0
        images = h['image_ids'][use]
        views = h['view_prob'][use]
        available = np.ones(views.shape[:2], dtype=bool)
        available[:,2] = h['face_ok'][use]
        for j, c in enumerate(task_indices(t)):
            y = h['targets26'][use,c]
            q = h['teacher_prob'][use,j,None]
            hard = correction.hard_prompt(q)
            p = views[:,:,j]
            groups = dict(positive_but_view_higher=hard & (p > q),
                          negative_but_view_high=(~hard) & (p >= .5))
            item = {}
            for name, mask in groups.items():
                valid = mask & available
                people = valid.any(axis=1)
                moves = {}
                if people.any():
                    for arm in ('hard_equal','discrete'):
                        delta = expit(h[arm][use,j][people]) - expit(h['A'][use,j][people])
                        moves[arm] = float(delta.mean())
                item[name] = dict(views=valid.sum(axis=0).tolist(), people=int(people.sum()),
                                  actual_positives=int(y[people].sum()), mean_fused_p_change_vs_soft=moves)
            base = torch.from_numpy(h['off'][use,j]).float().sigmoid().numpy()
            item['rank_changes_vs_off'] = {
                a:rank_changes(base,torch.from_numpy(h[a][use,j]).float().sigmoid().numpy(),y,images)
                for a in ('A','hard_equal','discrete')}
            report[CLASS_ORDER[c]] = item
    return report


def run(split, smoke):
    if smoke and split != 'val':
        raise ValueError('Smoke uses Validation originals')
    root = ROOT/('smoke' if smoke else 'formal')
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    config = dict(seed=1, protocol='B5-C3', folds=7, threshold='float32 > 0.30', smoke=smoke,
                  correction='one affine step before routing', methods={k:list(v) for k,v in ARMS.items()},
                  comparisons=CONTRASTS, gate_seal=sha256_file(K7/'eight/validation_seal.json'),
                  teacher_and_baseline_seal=sha256_file(PREVIOUS/'validation_seal.json'),
                  code={p.name:sha256_file(p) for p in map(Path, (__file__, visual.__file__, correction.__file__, metrics.__file__))})
    seal_sha = None
    if split == 'test' or (root/'validation_seal.json').exists():
        seal_sha = verify_seal(root,config)
        if split == 'val':
            return
    summary = root/f'{split}_summary.json'
    path = root/f'{split}_predictions.npz'
    if split == 'test' and summary.exists():
        old = read(summary)
        require_digest(root/'validation_seal.json',old['validation_seal_sha256'])
        require_digest(path,old['prediction_sha256'])
        return
    heads, source = visual.predict_split(split, ARMS, 100 if smoke else None, gate_source=K7,
                                         gate_reader=seven_gate, with_view_prob=split == 'val')
    for h in heads:
        h['q_A'] = h['teacher_prob']
    replay = check_replay(split,heads)
    result = metrics.summarize(heads, draws=10 if smoke else 400, methods=tuple(ARMS), contrasts=CONTRASTS)
    if split == 'val':
        result['diagnostics'] = diagnostics(heads)
    archive_predictions(path,heads,tuple(ARMS))
    result.update(split=split,config=config,replay=replay,inputs=source,prediction_sha256=sha256_file(path),
                  validation_seal_sha256=seal_sha)
    write_json(summary,result)
    if split == 'val':
        write_json(root/'validation_seal.json', dict(config=config,files={p.name:sha256_file(p) for p in (path,summary)}))
    print(split,result['aggregate'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=('val','test'))
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.split,args.smoke)
