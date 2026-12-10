"""Transfer the locked soft text feature step to the seven-fold EMOTIC B gate."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES, task_indices
from scripts.emotic import d9_b_refine_predict as predictor
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_cocoer_full_gate as archive
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_oof_shrink_model import build
from scripts.emotic.evaluate_d9_relation import write_json


K7 = Path('../multi-lane-main-d9-fold-count/output/d9_fold_count_eight/seed1/k7/formal')
FIVE = Path('../multi-lane-main-d9-b-text-refine/output/d9_b_text_refine/seed1/formal')
OUT = Path('output/d9_k7_text/seed1')
OFF, SOFT = ('soft', 0.), ('soft', .001)
ARMS = dict(k7_off=OFF, k7_on=SOFT, off_mean=OFF, on_mean=SOFT)
METHODS = (*ARMS, 'k5_off', 'k5_on')
CONTRASTS = dict(correction={'k7_on': 1., 'k7_off': -1.},
                 corrected_folds={'k7_on': 1., 'k5_on': -1.},
                 routing={'k7_on': 1., 'on_mean': -1.},
                 mean_correction={'on_mean': 1., 'off_mean': -1.},
                 interaction={'k7_on': 1., 'k7_off': -1., 'k5_on': -1., 'k5_off': 1.})


def seven_gate(task, heads, signed):
    path = K7/'fit'/f'task{task}.pt'
    meta = path.with_suffix('.json')
    for p in (meta, path):
        require_digest(p, signed[str(p.relative_to(K7))])
    record = read(meta)
    if (record['identity']['k'], record['task'], record['phase']) != (7, task, 'formal'):
        raise ValueError('Unexpected seven-fold B checkpoint')
    require_digest(path, record['weights_sha256'])
    state = torch.load(path, map_location='cpu', weights_only=True)
    gate = build(*heads, 1.).eval()
    gate.load_state_dict(state['models']['B'])
    for original, stored in zip(heads, (gate.head_weights, gate.head_biases)):
        torch.testing.assert_close(original.double(), stored, rtol=0, atol=0)
    return gate, state['means']['B'], record['weights_sha256']


def references(split, heads, smoke, cls_sha):
    # Reproduce the signed K7 uncorrected individual and conditional-mean predictions.
    root = K7/'eight'
    seal = root/'validation_seal.json'
    summary = root/f'{split}_metrics.json'
    if split == 'val':
        require_digest(summary, read(seal)['inputs']['eight/val_metrics.json'])
    old = read(summary)
    if split == 'test':
        require_digest(seal, old['validation_seal_sha256'])
    if old['split'] != split or old['input_sha256'] != cls_sha:
        raise ValueError('K7 deployment archive mismatch')
    path = root/f'{split}_predictions/task7.npz'
    require_digest(path, old['stages'][-1]['prediction_sha256'])
    first = heads[0]
    use = first['row_ids'] >= 0
    with np.load(path, allow_pickle=False) as ref:
        offset = {p: j for j, p in enumerate(ref['sample_ids'])}
        rows = np.asarray([offset[p] for p in first['roster_ids'][use]])
        if not smoke and len(rows) != len(offset):
            raise ValueError('Incomplete K7 replay')
        np.testing.assert_array_equal(first['targets26'][use], ref['labels'][rows])
        np.testing.assert_array_equal(first['image_ids'][use], ref['image_ids'][ref['inverse'][rows]])
        for arm, key in [('k7_off','B'), ('off_mean','B_train_mean')]:
            logits = np.concatenate([h[arm][use] for h in heads], axis=1)
            np.testing.assert_allclose(logits, ref[key][rows], rtol=0, atol=1e-9)
    # Join the locked five-fold results by visible person, including non-scoring people.
    path = FIVE/f'{split}_predictions.npz'
    summary = FIVE/f'{split}_summary.json'
    lock = FIVE/'validation_seal.json'
    if split == 'val':
        require_digest(summary, read(lock)['files'][summary.name])
    five = read(summary)
    if split == 'test':
        require_digest(lock, five['validation_seal_sha256'])
    if five['selected'] != 'soft_001' or five['input_provenance']['cls_sha256'] != cls_sha:
        raise ValueError('Five-fold reference did not use the locked soft update')
    require_digest(path, five['prediction_sha256'])
    with np.load(path, allow_pickle=False) as ref:
        offset = {p: j for j, p in enumerate(ref['roster_ids'])}
        rows = np.asarray([offset[p] for p in first['roster_ids']])
        for k in ('image_ids','row_ids','targets26'):
            np.testing.assert_array_equal(first[k], ref[k][rows])
        np.testing.assert_array_equal(np.concatenate([h['teacher_prob'] for h in heads], axis=1),
                                      ref['teacher_prob'][rows])
        for i,h in enumerate(heads):
            for arm,key in [('k5_off','b_off'),('k5_on','winner')]:
                h[arm] = ref[key][rows][:,list(task_indices(i))]
    return old


def run(split, smoke):
    if smoke and split != 'val':
        raise ValueError('Validation-only preflight')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = OUT/('smoke' if smoke else 'formal')
    root.mkdir(parents=True, exist_ok=True)
    config = dict(seed=1, protocol='b5c3', folds=7, correction='soft', step=.001, order='correct_then_route',
                  methods=list(METHODS), contrasts=CONTRASTS, task_sizes=list(TASK_SIZES), smoke=smoke,
                  k7_seal=sha256_file(K7/'eight/validation_seal.json'),
                  five_seal=sha256_file(FIVE/'validation_seal.json'),
                  code_sha256={p.name:sha256_file(p) for p in [Path(__file__), Path(predictor.__file__)]})
    sealsha = None
    if split == 'test' or (root/'validation_seal.json').exists():
        sealsha = archive.verify_seal(root, config)
        if split == 'val':
            return
    heads, provenance = predictor.predict_split(split, ARMS, 100 if smoke else None, gate_source=K7,
                                               gate_reader=seven_gate)
    original = references(split, heads, smoke, provenance['cls_sha256'])
    result = metrics.summarize(heads, draws=10 if smoke else 400, methods=METHODS, contrasts=CONTRASTS,
                               with_teacher=False)
    if not smoke:
        for new, old in zip(result['stages'], original['stages']):
            for arm, key in [('k7_off','B'), ('off_mean','B_train_mean')]:
                for m in ('mAP','image_bce'):
                    np.testing.assert_allclose(new['metrics'][arm][m], old['metrics'][key][m], rtol=0, atol=1e-8)
    path = root/f'{split}_predictions.npz'
    archive.archive_predictions(path, heads, METHODS)
    result.update(config=config, split=split, smoke=smoke, validation_seal_sha256=sealsha,
                  prediction_sha256=sha256_file(path), input_provenance=provenance)
    out = root/f'{split}_summary.json'
    write_json(out, result)
    if split == 'val':
        write_json(root/'validation_seal.json', dict(config=config, files={p.name:sha256_file(p) for p in (path,out)}))
    print(split, result['aggregate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val','test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.split, args.smoke)
