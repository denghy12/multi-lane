"""Run the seven-fold paired positive/negative prompt experiment in locked stages."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, task_indices
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_dual_prompt_scores as scores
from scripts.emotic import d9_dual_prompt_teacher as teacher
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_k7_text import K7, seven_gate
from scripts.emotic.evaluate_d9_relation import write_json


ROOT = scores.ROOT
PREVIOUS = Path('../multi-lane-main-d9-k7-text/output/d9_k7_text/seed1/formal')


def config():
    return dict(seed=1, protocol='b5c3', folds=7, calibration_folds=3, step=.001, bootstrap_draws=400,
                validation_arms=['off', *teacher.ARMS], test_arms=['off','A','B'], main_comparison='B_minus_A',
                code={p.name:sha256_file(p) for p in map(Path, (__file__, scores.__file__, teacher.__file__,
                                                                  visual.__file__, metrics.__file__))},
                gate_seal=sha256_file(K7/'eight/validation_seal.json'),
                baseline_seal=sha256_file(PREVIOUS/'validation_seal.json'))


def check_replay(split, heads):
    path = PREVIOUS/f'{split}_predictions.npz'
    summary = read(PREVIOUS/f'{split}_summary.json')
    seal = PREVIOUS/'validation_seal.json'
    if split == 'val':
        require_digest(PREVIOUS/'val_summary.json', read(seal)['files']['val_summary.json'])
    else:
        require_digest(seal, summary['validation_seal_sha256'])
    require_digest(path, summary['prediction_sha256'])
    ref = heads[0]
    errors = {}
    with np.load(path, allow_pickle=False) as saved:
        offset = {p:i for i,p in enumerate(saved['roster_ids'])}
        rows = [offset[p] for p in ref['roster_ids']]
        for key in ('image_ids','row_ids','targets26'):
            np.testing.assert_array_equal(ref[key], saved[key][rows])
        for key, name in [('off','k7_off'), ('A','k7_on'), ('q_A','teacher_prob')]:
            if key not in ref:
                continue
            current = np.concatenate([h[key] for h in heads], axis=1)
            old = saved[name][rows]
            errors[key] = float(np.max(np.abs(current-old)))
            np.testing.assert_allclose(current, old, atol=1e-8, rtol=0)
    return errors


def rank_changes(baseline, new, labels, images):
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    counts = dict(corrected=0, worsened=0, before_tied=0, after_tied=0, pairs=0)
    for start in range(0, len(positive), 64):
        rows = positive[start:start+64]
        eligible = images[rows,None] != images[None,negative]
        old = np.sign(baseline[rows,None] - baseline[None,negative])
        now = np.sign(new[rows,None] - new[None,negative])
        for k, mask in [('corrected',(old < 0) & (now > 0)), ('worsened',(old > 0) & (now < 0)),
                        ('before_tied',old == 0), ('after_tied',now == 0)]:
            counts[k] += int(np.count_nonzero(eligible & mask))
        counts['pairs'] += int(eligible.sum())
    return counts


def validation_details(heads, arms):
    images, targets, vals = metrics._align(heads, ['off', *arms, *['q_'+a for a in arms]])
    details = {}
    for task, head in enumerate(heads):
        cols = list(task_indices(task))
        absent = ~targets[:, cols].any(axis=1)
        for c in cols:
            truth = targets[:, c]
            by_arm = {}
            base = expit(vals['off'][:,c].astype(np.float32))
            for arm in arms:
                new = expit(vals[arm][:,c].astype(np.float32))
                q = vals['q_'+arm][:,c]
                by_arm[arm] = dict(teacher=teacher.quality(q,truth), corrected=teacher.quality(new,truth),
                                   rank_changes=rank_changes(base,new,truth,images),
                                   all_zero_head_people=int(absent.sum()),
                                   all_zero_head_mean_q=float(q[absent].mean()) if absent.any() else None)
            details[CLASS_ORDER[c]] = by_arm
    return details


def evaluate(split, smoke=False):
    methods = ('off', *teacher.ARMS) if split == 'val' else ('off','A','B')
    seal = verify_seal(ROOT, config()) if split == 'test' else None
    table = teacher.read_scores(split)
    offset = {p:i for i,p in enumerate(table['roster_ids'])}
    fits = [read(ROOT/'fit'/f'task{t}.json')['arms'] for t in range(len(TASK_SIZES))]

    def provide(arm, task, ids, face):
        rows = np.array([offset[p] for p in ids])
        np.testing.assert_array_equal(table['roster_reliable'][rows], face)
        arm = 'A' if arm == 'off' else arm
        values = teacher.bank(table, rows, list(task_indices(task)), arm)
        return teacher.predict(fits[task][arm]['model'], values, np.asarray(face))

    candidates = {a:('soft', 0. if a == 'off' else .001) for a in methods}
    heads, evidence = visual.predict_split(split, candidates, 100 if smoke else None, gate_source=K7,
                                           gate_reader=seven_gate, teacher_provider=provide)
    errors = check_replay(split, heads)
    contrasts = dict(B_minus_A={'A':-1.,'B':1.})
    if 'D' in methods:
        contrasts.update(C_minus_D={'C':1., 'D':-1.})
    result = metrics.summarize(heads, draws=10 if smoke else 400, methods=methods, contrasts=contrasts,
                               with_teacher=False)
    if split == 'val':
        result['diagnostics'] = validation_details(heads, methods[1:])
    folder = ROOT/'smoke' if smoke else ROOT
    folder.mkdir(parents=True, exist_ok=True)
    out = folder/f'{split}_predictions.npz'
    archive_predictions(out, heads, (*methods, *['q_'+a for a in methods if a != 'off']))
    result.update(replay=errors, split=split, smoke=smoke, inputs=evidence,
                  predictions_sha256=sha256_file(out), validation_seal_sha256=seal, config=config())
    write_json(folder/f'{split}_summary.json', result)
    if split == 'val' and not smoke:
        files = [f'{s}_scores.{ext}' for s in ('train','val') for ext in ('json','npz')]
        files += [f'fit/task{t}.{ext}' for t in range(len(TASK_SIZES)) for ext in ('json','npz')]
        files += ['val_summary.json','val_predictions.npz','fit_replay.json','smoke/val_summary.json']
        write_json(ROOT/'validation_seal.json', dict(config=config(), files={f:sha256_file(ROOT/f) for f in files}))
    print(split, 'replay', errors, 'metrics', result['aggregate'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('preflight','prepare','smoke','val','test'))
    phase = parser.parse_args().phase
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if phase == 'preflight':
        teacher.fit(replay_only=True)
        return
    locked = (ROOT/'validation_seal.json').is_file()
    if locked:
        verify_seal(ROOT, config())
    if phase == 'test':
        if not locked:
            raise ValueError('Full validation seal required before Test capture')
        previous = ROOT/'test_summary.json'
        if previous.exists():
            result = read(previous)
            require_digest(ROOT/'validation_seal.json', result['validation_seal_sha256'])
            require_digest(ROOT/'test_predictions.npz', result['predictions_sha256'])
            return
        scores.capture('test')
        evaluate('test')
    elif not locked:
        if phase == 'prepare':
            scores.capture('train')
            teacher.fit()
            scores.capture('val')
        else:
            evaluate('val', smoke=phase == 'smoke')


if __name__ == '__main__':
    main()
