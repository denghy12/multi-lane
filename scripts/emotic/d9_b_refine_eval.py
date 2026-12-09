"""Select a frozen-B feature update on Validation, then evaluate the sealed choice on Test."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import TASK_SIZES
from scripts.emotic import d9_b_order_eval as previous
from scripts.emotic import d9_b_order_predict
from scripts.emotic import d9_b_refine_predict as predictor
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_cocoer_eight_update as correction
from scripts.emotic import d9_cocoer_full_gate as archive
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json


OUT = Path('output/d9_b_text_refine/seed1')
ORDER = Path('../multi-lane-main-d9-b-text-order/output/d9_b_text_order/seed1/formal')
GRID = {'original': ('hard', .001), 'hard_003': ('hard', .003), 'hard_010': ('hard', .01),
        'conf_001': ('positive_conf', .001), 'conf_003': ('positive_conf', .003),
        'conf_010': ('positive_conf', .01), 'soft_001': ('soft', .001),
        'soft_003': ('soft', .003), 'soft_010': ('soft', .01)}
OFF = ('hard', 0.)
METHODS = ('b_off', 'original', 'winner', 'winner_mean')
CONTRASTS = {'winner_minus_original': {'winner': 1., 'original': -1.},
             'winner_minus_b_off': {'winner': 1., 'b_off': -1.},
             'winner_minus_winner_mean': {'winner': 1., 'winner_mean': -1.},
             'original_minus_b_off': {'original': 1., 'b_off': -1.}}


def configuration():
    baseline = previous.configuration()
    paths = [Path(__file__), Path(predictor.__file__), Path(d9_b_order_predict.__file__),
             Path(metrics.__file__), Path(correction.__file__), Path(archive.__file__)]
    return dict(protocol='b5c3', seed=1, arm='B', order='correct_then_route', threshold=.3,
                task_sizes=list(TASK_SIZES), ordered_candidates=[[k, *v] for k, v in GRID.items()],
                selection='largest Validation final 26-class mAP, first-listed for exact ties',
                bootstrap_draws=400, contrasts=CONTRASTS, original_sources=baseline['source_seals'],
                order_archive_seal=sha256_file(ORDER/'validation_seal.json'),
                code_sha256={p.name: sha256_file(p) for p in paths})


def replay(split, predictions):
    """Verify old per-person logits, teacher and rows (also on the whole-image smoke subset)."""
    source = ORDER/f'{split}_predictions.npz'
    summary = read(ORDER/f'{split}_summary.json')
    require_digest(source, summary['prediction_sha256'])
    if split == 'val':
        signed = read(ORDER/'validation_seal.json')['files']
        require_digest(source, signed[source.name])
    else:
        require_digest(ORDER/'validation_seal.json', summary['validation_seal_sha256'])
    errors = {}
    with np.load(predictions, allow_pickle=False) as new, np.load(source, allow_pickle=False) as old:
        positions = {p: i for i, p in enumerate(old['roster_ids'])}
        rows = np.array([positions[p] for p in new['roster_ids']])
        for key in ('roster_ids', 'image_ids', 'row_ids', 'targets26'):
            np.testing.assert_array_equal(new[key], old[key][rows])
        for a, b in [('b_off', 'b_off'), ('original', 'correct_then_route'), ('teacher_prob', 'teacher_prob')]:
            z, ref = new[a], old[b][rows]
            np.testing.assert_allclose(z, ref, rtol=0, atol=1e-9)
            errors[a] = float(np.max(np.abs(z-ref)))
    return errors


def run(split, smoke):
    if smoke and split != 'val':
        raise ValueError('Validation only for preflight')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = OUT / ('smoke' if smoke else 'formal')
    root.mkdir(parents=True, exist_ok=True)
    config = configuration()
    seal = None
    if split == 'test' or (root/'validation_seal.json').is_file():
        seal = archive.verify_seal(root, config)
        if split == 'val':
            return
    if split == 'val':
        # Means do not participate in model selection. Computing them now shares the CLS/teacher pass.
        request = dict(GRID, b_off=OFF)
        request.update({k + '_mean': v for k, v in GRID.items()})
    else:
        lock = read(root/'selection.json')
        selected = lock['selected']
        if selected not in GRID or lock['rule'] != list(GRID[selected]):
            raise ValueError('Invalid sealed candidate')
        request = dict(original=GRID['original'], b_off=OFF, winner_mean=GRID[selected])
        if selected != 'original':
            request['winner'] = GRID[selected]
    heads, provenance = predictor.predict_split(split, request, max_images=100 if smoke else None)
    if len(heads) != len(TASK_SIZES):
        raise ValueError('Missing one or more incremental tasks')
    if split == 'val':
        # Only point estimates determine selection. Paired intervals are computed below for locked arms.
        grid_result = metrics.summarize(heads, draws=1, methods=tuple(GRID), contrasts={}, with_teacher=False)
        scores = {k: v['final_mAP'] for k, v in grid_result['aggregate'].items()}
        selected = max(GRID, key=scores.__getitem__)
        lock = dict(selected=selected, rule=list(GRID[selected]), final_val_mAP=scores,
                    selection=config['selection'])
        write_json(root/'selection.json', lock)
        for head in heads:
            head['winner'] = head[selected]
            head['winner_mean'] = head[selected + '_mean']
    elif selected == 'original':
        for head in heads:
            head['winner'] = head['original']
    result = metrics.summarize(heads, draws=10 if smoke else 400, methods=METHODS,
                               contrasts=CONTRASTS, with_teacher=False)
    if split == 'val':
        result['candidate_aggregate'] = grid_result['aggregate']
        result['candidate_stages'] = grid_result['stages']
    path = root/f'{split}_predictions.npz'
    recorded = tuple(dict.fromkeys((*METHODS, *GRID))) if split == 'val' else METHODS
    archive.archive_predictions(path, heads, methods=recorded)
    errors = replay(split, path)
    result.update(split=split, smoke=smoke, config=config, selected=selected,
                  validation_seal_sha256=seal, prediction_sha256=sha256_file(path),
                  input_provenance=provenance, replay_max_abs=errors)
    summary = root/f'{split}_summary.json'
    write_json(summary, result)
    if split == 'val':
        write_json(root/'validation_seal.json', dict(config=config, files={
            p.name: sha256_file(p) for p in (summary, root/'selection.json', path)}))
    print(split, selected, result['aggregate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.split, args.smoke)
