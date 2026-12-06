"""Replay the locked full-TRAIN fixed and learned gates with one common feature correction."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cocoer_full_gate_metrics as metrics
from scripts.emotic import d9_cocoer_full_gate_predict as predictor
from scripts.emotic import d9_cocoer_eight_metrics as shared_metrics
from scripts.emotic import d9_cocoer_eight_update as correction
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


OUT = Path('output/d9_cocoer_full_gate/seed1')
ARCHIVE = Path('../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/formal')
TEACHER = Path('../multi-lane-main-d9-cocoer-eight/output/d9_cocoer_eight/seed1/formal')
METHODS = ('fixed_off', 'gate_off', 'fixed_on', 'gate_on')


def configuration():
    sources = [Path(__file__), Path(predictor.__file__), Path(metrics.__file__),
               Path(shared_metrics.__file__), Path(correction.__file__)]
    return dict(seed=1, threshold=.3, inside_lr=.001, bootstrap_draws=400, gate_pca_width=32,
                methods=list(METHODS), code_sha256={f.name: sha256_file(f) for f in sources},
                gate_archive_sha256=sha256_file(ARCHIVE/'validation_seal.json'),
                teacher_archive_sha256=sha256_file(TEACHER/'validation_seal.json'))


def verify_seal(root, config):
    path = root/'validation_seal.json'
    seal = read(path)
    if seal['config'] != config:
        raise ValueError('Run inputs or configuration changed after Validation')
    for name, digest in seal['files'].items():
        require_digest(root/name, digest)
    return sha256_file(path)


def archive_predictions(path, heads, methods=METHODS):
    ref = heads[0]
    metadata = ('roster_ids', 'image_ids', 'row_ids', 'targets26')
    output = {name: np.asarray(ref[name]) for name in metadata}
    ids = output['roster_ids']
    scores = {name: [] for name in (*methods, 'teacher_prob')}
    for head in heads:
        lookup = {person: r for r, person in enumerate(head['roster_ids'])}
        indices = np.array([lookup[person] for person in ids])
        if len(lookup) != len(ids) or len(head['roster_ids']) != len(ids):
            raise ValueError('Incomplete or duplicate visible roster')
        for name in metadata:
            np.testing.assert_array_equal(np.asarray(head[name])[indices], output[name])
        for name in scores:
            scores[name].append(np.asarray(head[name])[indices])
    output.update({name: np.concatenate(v, axis=1) for name, v in scores.items()})
    save_npz(path, **output)


def old_scores_check(split, result):
    old = read(ARCHIVE/f'{split}_metrics.json')['stages']
    error = {'mAP': 0., 'class_AP': 0., 'image_bce': 0.}
    if len(old) != 8 or len(result['stages']) != 8:
        raise ValueError('Incomplete eight-prefix comparison')
    for a, b in zip(result['stages'], old):
        if any(a[k] != b[k] for k in ('task', 'people', 'images')):
            raise ValueError('Cumulative evaluation population differs from original')
        for name, previous in [('fixed_off','fixed_anchor'), ('gate_off','image_channel')]:
            now, before = a['metrics'][name], b['metrics'][previous]
            for metric in ('mAP', 'image_bce'):
                error[metric] = max(error[metric], abs(now[metric]-before[metric]))
            if set(now['class_AP']) != set(before['class_AP']):
                raise ValueError('Inconsistent class ordering or missing AP')
            error['class_AP'] = max(error['class_AP'],
                                    max(abs(ap-before['class_AP'][c]) for c, ap in now['class_AP'].items()))
    if error['mAP'] > 1e-8 or error['class_AP'] > 1e-8 or error['image_bce'] > 1e-7:
        raise ValueError(f'Closed feature update failed historic replay: {error}')
    return error


def run(split, smoke=False):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = OUT / ('smoke' if smoke else 'formal')
    root.mkdir(parents=True, exist_ok=True)
    config = configuration()
    if smoke and split != 'val':
        raise ValueError('Preflight uses Validation only')
    seal = None
    if split == 'test':
        seal = verify_seal(root, config)
    if split == 'val' and (root/'validation_seal.json').exists():
        verify_seal(root, config)
        return
    heads, provenance = predictor.predict_split(split, max_images=100 if smoke else None)
    result = metrics.summarize(heads, draws=10 if smoke else 400)
    replay = {} if smoke else old_scores_check(split, result)
    npz = root/f'{split}_predictions.npz'
    archive_predictions(npz, heads)
    summary = root/f'{split}_summary.json'
    result.update(config=config, split=split, smoke=smoke, prediction_sha256=sha256_file(npz),
                  val_seal_sha256=seal, input_provenance=provenance, baseline_metric_replay_max_abs=replay)
    write_json(summary, result)
    if split == 'val':
        write_json(root/'validation_seal.json', dict(config=config,
                   files={f.name: sha256_file(f) for f in (summary, npz)}))
    print(split, result['aggregate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.split, args.smoke)
