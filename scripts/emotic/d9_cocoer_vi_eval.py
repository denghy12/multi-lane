"""Replace the soft probability source and evaluate the same seven-fold CLS fusion."""

import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import set_seed, task_indices
from scripts.emotic import d9_b_refine_predict as visual
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_cocoer_vi_teacher as teacher
from scripts.emotic import d9_k7_consistent_fit as fitting
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_dual_prompt_teacher import quality
from scripts.emotic.d9_k7_consistent import new_gate
from scripts.emotic.evaluate_d9_relation import write_json


ROOT = teacher.ROOT
BASE = Path('../multi-lane-main-d9-soft-direct-consistent/output/d9_soft_direct_consistent/seed1/formal')
METHODS = ('logistic', 'vi')


def baseline(split):
    summary = BASE/f'{split}_summary.json'
    seal = BASE/'validation_seal.json'
    if split == 'val':
        require_digest(summary, read(seal)['files'][summary.name])
    record = read(summary)
    if split == 'test':
        require_digest(seal, record['validation_seal_sha256'])
    if record['config']['step'] != .003 or record['config']['family'] != 'direct_soft':
        raise ValueError('CocoER teacher needs the matching direct soft baseline')
    path = BASE/f'{split}_predictions.npz'
    require_digest(path, record['prediction_sha256'])
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}, record


def teacher_stats(heads, visible_counts):
    ids = heads[0]['row_ids']
    known = np.flatnonzero(ids >= 0)
    known = known[np.argsort(ids[known])]
    labels = heads[0]['targets26'][known]
    values = {arm: np.concatenate([h[f'q_{arm}'] for h in heads], axis=1)[known] for arm in METHODS}
    groups = {
        'all': np.ones(len(known), dtype=bool),
        'one_person': visible_counts[known] == 1,
        'multiple_people': visible_counts[known] > 1,
    }
    result = {}
    for part, mask in groups.items():
        if not mask.any():
            continue
        result[part] = {}
        for arm, scores in values.items():
            records = [quality(q, y) for q, y in zip(scores[mask].T, labels[mask].T)]
            result[part][arm] = dict(people=int(mask.sum()), mean_ap=float(np.mean([v['ap'] for v in records])),
                                     mean_bce=float(np.mean([v['bce'] for v in records])))
    return result


def evaluate(split, smoke):
    root = ROOT/('smoke' if smoke else 'formal')
    config = dict(seed=1, protocol='B5-C3', folds=7, teacher_folds=3, family='direct_soft', step=.003,
                  training=teacher.TRAINING, smoke=smoke, baseline=sha256_file(BASE/'validation_seal.json'),
                  validation_features=sha256_file(teacher.capture_path('val').with_suffix('.json')),
                  fitted=[sha256_file(ROOT/'formal/fit'/f'task{t}.json') for t in range(8)],
                  teachers=[sha256_file(teacher.fit_path(t)) for t in range(8)],
                  code=[sha256_file(Path(p)) for p in (__file__, teacher.__file__, fitting.__file__, visual.__file__)])
    seal = root/'validation_seal.json'
    seal_digest = verify_seal(root, config) if seal.is_file() or split == 'test' else None
    if split == 'val' and seal_digest is not None:
        return
    data = teacher.read_capture(split)
    if split == 'test':
        require_digest(seal, read(teacher.capture_path('test').with_suffix('.json'))['identity']['validation'])
    lookup = {p: i for i, p in enumerate(data['ids'])}
    owners = np.repeat(np.arange(len(data['counts'])), data['counts'])

    def provide(arm, task, ids, face):
        rows = [lookup[p] for p in ids]
        np.testing.assert_array_equal(data['face'][rows], face)
        return teacher.deployment_q(task, data['vectors'])[owners[rows]]

    def load(task, heads, signed):
        teacher_digest = sha256_file(teacher.fit_path(task))
        record = read(ROOT/'formal/fit'/f'task{task}.json')
        if teacher_digest != record['teacher_seal']:
            raise ValueError('Gate was trained with a different teacher')
        return new_gate(task, heads, signed, family='direct_soft', step=.003, root=ROOT)

    heads, source = visual.predict_split(split, {'vi': ('direct_soft', .003)}, 100 if smoke else None,
                                         gate_source=fitting.K7, gate_reader=load, teacher_provider=provide)
    first = heads[0]
    ref, ref_record = baseline(split)
    offset = {p: i for i, p in enumerate(ref['roster_ids'])}
    ref_rows = [offset[p] for p in first['roster_ids']]
    rows = [lookup[p] for p in first['roster_ids']]
    if not smoke and (len(ref_rows) != len(offset) or len(rows) != len(lookup)):
        raise ValueError('Incomplete evaluation original/person roster')
    for key in ('image_ids', 'roster_ids', 'row_ids', 'targets26'):
        np.testing.assert_array_equal(first[key], ref[key][ref_rows])
    np.testing.assert_array_equal(first['image_ids'], data['image_ids'][owners[rows]])
    for task, head in enumerate(heads):
        cols = list(task_indices(task))
        q = ref['teacher_prob'][ref_rows][:, cols]
        np.testing.assert_array_equal(head['teacher_prob'], q)
        head.update(logistic=ref['new'][ref_rows][:, cols], q_logistic=q, teacher_prob=head['q_vi'])
    result = metrics.summarize(heads, draws=10 if smoke else 400, methods=METHODS,
                               contrasts={'teacher': {'vi': 1., 'logistic': -1.}}, with_teacher=False)
    if not smoke:
        for measure, value in ref_record['aggregate']['new'].items():
            np.testing.assert_allclose(result['aggregate']['logistic'][measure], value, rtol=0, atol=1e-9)
    result['teacher_quality'] = teacher_stats(heads, data['counts'][owners[rows]])
    path = root/f'{split}_predictions.npz'
    archive_predictions(path, heads, METHODS)
    summary = root/f'{split}_summary.json'
    write_json(summary, dict(result, config=config, inputs=source, prediction_sha256=sha256_file(path),
                             validation_seal_sha256=seal_digest))
    if split == 'val':
        write_json(seal, dict(config=config, files={p.name: sha256_file(p) for p in (path, summary)}))
    print(split, result['aggregate'], result['final_comparisons'], result['teacher_quality'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('capture', 'fit', 'eval'))
    parser.add_argument('--split', choices=('train', 'val', 'test'))
    parser.add_argument('--task', type=int, choices=range(8))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    set_seed(1, tf32=False)
    torch.use_deterministic_algorithms(True)
    if args.phase == 'capture':
        if args.split is None:
            parser.error('Capture needs a split')
        teacher.capture(args.split)
    elif args.phase == 'fit':
        if args.task is None:
            parser.error('Fit needs a task')
        task = args.task
        record = teacher.fit_path(task)
        if not record.is_file():
            teacher.fit_teacher(task)
        fitting.train(task, args.smoke, 'direct_soft', step=.003, root=ROOT,
                      teacher_loader=teacher.training_q, teacher_record=record)
    else:
        if args.split not in ('val', 'test') or (args.split == 'test' and args.smoke):
            parser.error('Evaluate uses Validation or sealed Test')
        evaluate(args.split, args.smoke)
