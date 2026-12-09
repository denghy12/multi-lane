"""Compare a frozen B gate routed before and after the same per-person text correction."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES
from scripts.emotic import d9_b_order_predict as predictor
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_cocoer_eight_update as correction
from scripts.emotic import d9_cocoer_full_gate as archive
from scripts.emotic import d9_oof_shrink_model as gates
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_oof_cocoer_predict import FULL_GATE, LEGACY, TEACHER
from scripts.emotic.evaluate_d9_relation import write_json


OUT = Path('output/d9_b_text_order/seed1')
MENTOR = Path('../multi-lane-main-d9-oof-shrink-gate/output/d9_oof_shrink/seed1/formal/eight')
METHODS = ('b_off', 'mean_off', 'mean_on', 'raw_then_correct', 'correct_then_route')
PAIRS = (('correct_then_route', 'raw_then_correct'),
         ('raw_then_correct', 'b_off'), ('correct_then_route', 'b_off'),
         ('raw_then_correct', 'mean_on'), ('correct_then_route', 'mean_on'),
         ('mean_on', 'mean_off'), ('b_off', 'mean_off'))
CONTRASTS = {f'{a}_minus_{b}': {a: 1., b: -1.} for a, b in PAIRS}


def configuration():
    roots = {'b_gate': MENTOR, 'cls': LEGACY, 'teacher': TEACHER, 'teacher_predictions': FULL_GATE}
    modules = (predictor, archive, metrics, gates, correction)
    sources = [Path(m.__file__) for m in modules] + [Path(__file__)]
    return dict(seed=1, protocol='b5c3', task_sizes=list(TASK_SIZES), arm='B', threshold=.3,
                inside_lr=.001, bootstrap_draws=400, methods=list(METHODS), contrasts=CONTRASTS,
                source_seals={k: sha256_file(v/'validation_seal.json') for k, v in roots.items()},
                code_sha256={p.name: sha256_file(p) for p in sources})


def replay(split, path, result):
    seal = MENTOR/'validation_seal.json'
    manifest = read(seal)
    path_metrics = MENTOR/f'{split}_metrics.json'
    if split == 'val':
        require_digest(path_metrics, manifest['inputs']['eight/val_metrics.json'])
    history = read(path_metrics)
    if split == 'test':
        require_digest(seal, history['validation_seal_sha256'])
    if (history['scope'] != 'eight' or history['phase'] != 'formal' or history['split'] != split
            or len(history['stages']) != len(TASK_SIZES) or len(result['stages']) != len(TASK_SIZES)):
        raise ValueError('Expected the formal B cumulative-stage archive')
    errors = dict(logits=0., mAP=0., image_bce=0., class_AP=0.)
    mapping = {'b_off': 'B', 'mean_off': 'B_train_mean'}
    with np.load(path, allow_pickle=False) as saved:
        scores = {k: saved[k] for k in mapping}
        ids, images, row_ids, y = (saved[k] for k in ('roster_ids', 'image_ids', 'row_ids', 'targets26'))
        for task, (new, old) in enumerate(zip(result['stages'], history['stages'])):
            width = sum(TASK_SIZES[:task + 1])
            if (new['width'] != width or new['task'] != task or old['classes'] != list(CLASS_ORDER[:width])
                    or any(new[k] != old[k] for k in ('task', 'people', 'images'))):
                raise ValueError(f'Different Task {task} cohort or class order')
            rows = np.flatnonzero((row_ids >= 0) & y[:, :width].any(axis=1))
            rows = rows[np.argsort(row_ids[rows], kind='stable')]
            prior = MENTOR / f'{split}_predictions/task{task}.npz'
            require_digest(prior, old['prediction_sha256'])
            with np.load(prior, allow_pickle=False) as previous:
                np.testing.assert_array_equal(ids[rows], previous['sample_ids'])
                np.testing.assert_array_equal(images[rows], previous['image_ids'][previous['inverse']])
                np.testing.assert_array_equal(y[rows, :width], previous['labels'])
                for key, original in mapping.items():
                    now, before = scores[key][rows, :width], previous[original]
                    np.testing.assert_allclose(now, before, rtol=0, atol=1e-9)
                    errors['logits'] = max(errors['logits'], float(np.abs(now-before).max()))
                    current_metrics, old_metrics = new['metrics'][key], old['metrics'][original]
                    for metric in ('mAP', 'image_bce', 'class_AP'):
                        a, b = current_metrics[metric], old_metrics[metric]
                        if metric == 'class_AP':
                            a, b = ([v[c] for c in old['classes']] for v in (a, b))
                        np.testing.assert_allclose(a, b, rtol=0, atol=1e-7 if metric == 'image_bce' else 1e-8)
                        errors[metric] = max(errors[metric], float(np.max(np.abs(np.asarray(a)-b))))
    return errors


def run(split, smoke):
    if smoke and split != 'val':
        raise ValueError('Smoke is restricted to Validation')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = OUT / ('smoke' if smoke else 'formal')
    root.mkdir(parents=True, exist_ok=True)
    config = configuration()
    seal = None
    if split == 'test':
        seal = archive.verify_seal(root, config)
    elif (root/'validation_seal.json').exists():
        archive.verify_seal(root, config)
        return
    heads, provenance = predictor.predict_split(split, max_images=100 if smoke else None)
    result = metrics.summarize(heads, draws=10 if smoke else 400, methods=METHODS,
                               contrasts=CONTRASTS, with_teacher=False)
    predictions = root/f'{split}_predictions.npz'
    archive.archive_predictions(predictions, heads, methods=METHODS)
    historical = {} if smoke else replay(split, predictions, result)
    summary = root/f'{split}_summary.json'
    result.update(config=config, split=split, smoke=smoke, input_provenance=provenance,
                  validation_seal_sha256=seal, prediction_sha256=sha256_file(predictions),
                  historical_replay_max_abs=historical)
    write_json(summary, result)
    if split == 'val':
        write_json(root/'validation_seal.json', dict(config=config,
                   files={p.name: sha256_file(p) for p in (predictions, summary)}))
    print(split, result['aggregate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.split, args.smoke)
