"""Measure the frozen OOF gate crossed with the locked per-person text correction."""
import argparse
from pathlib import Path

import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cocoer_eight_metrics as metrics
from scripts.emotic import d9_cocoer_eight_update as correction
from scripts.emotic import d9_cocoer_full_gate as archive
from scripts.emotic import d9_cocoer_full_gate_predict as teacher
from scripts.emotic import d9_full_train_oof_eight_fit as fit
from scripts.emotic import d9_oof_cocoer_predict as predictor
from scripts.emotic import d9_oof_cocoer_verify as replay
from scripts.emotic.d9_cocoer_full_gate_metrics import CONTRASTS
from scripts.emotic.evaluate_d9_relation import write_json

OUT = Path('output/d9_oof_cocoer_eight/seed1')
OOF = Path('../multi-lane-main-d9-full-train-oof-eight/output/d9_full_train_oof_eight/seed1/formal')
PRIOR = Path('../multi-lane-main-d9-cocoer-full-gate/output/d9_cocoer_full_gate/seed1/formal')
METHODS = ('fixed_off', 'fixed_on', 'gate_off', 'gate_on', 'mean_off', 'mean_on')
COMPARISONS = dict(CONTRASTS, mean_on_minus_mean_off={'mean_on': 1., 'mean_off': -1.},
                   gate_on_minus_mean_on={'gate_on': 1., 'mean_on': -1.},
                   gate_off_minus_mean_off={'gate_off': 1., 'mean_off': -1.})


def configuration():
    modules = (predictor, replay, fit, correction, metrics, archive, teacher)
    sources = [Path(m.__file__) for m in modules] + [Path(__file__)]
    roots = {'oof': OOF, 'prev_correction': PRIOR, 'cls': teacher.LEGACY, 'teacher': teacher.TEACHER}
    return dict(seed=1, threshold=.3, inside_lr=.001, bootstrap_draws=400,
                gate_pca_per_view=32, fusion_width=512, methods=list(METHODS),
                source_seals={k: sha256_file(v/'validation_seal.json') for k, v in roots.items()},
                code_sha256={p.name: sha256_file(p) for p in sources})


def run(split, smoke):
    if smoke and split != 'val':
        raise ValueError('Preflight is restricted to Validation')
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
                               contrasts=COMPARISONS, with_teacher=False)
    path = root/f'{split}_predictions.npz'
    archive.archive_predictions(path, heads, methods=METHODS)
    checks = {} if smoke else replay.verify(split, path, result, OOF, PRIOR)
    summary = root/f'{split}_summary.json'
    result.update(config=config, split=split, smoke=smoke, input_provenance=provenance,
                  val_seal_sha256=seal, prediction_sha256=sha256_file(path), historical_replay=checks)
    write_json(summary, result)
    if split == 'val':
        write_json(root/'validation_seal.json', dict(config=config,
                   files={p.name: sha256_file(p) for p in (path, summary)}))
    print(split, result['aggregate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.split, args.smoke)
