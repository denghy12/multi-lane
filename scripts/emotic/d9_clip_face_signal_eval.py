"""Validate a frozen whole-image text reference as a cue for raising Face weight."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_clip_face_actions as actions
from scripts.emotic import d9_clip_face_signal_stats as stats
from scripts.emotic import d9_clip_face_teacher as teacher
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


OUT = Path('output/d9_clip_face_signal/seed1')
PRIOR = Path('../multi-lane-main-d9-cls-exposure/output/d9_cls_exposure/seed1')
LABELS = ('Affection', 'Anger', 'Annoyance', 'Anticipation', 'Aversion')
FOLDS = 5
SEALED = ('fit.npz', 'fit.json', *(f'{split}_{suffix}' for split in ('train', 'val')
          for suffix in ('teacher.json', 'teacher.npz', 'metrics.json', 'predictions.npz')))


def code_digests():
    return {name: sha256_file(Path(path)) for name, path in dict(
        evaluator=__file__, teacher=teacher.__file__, actions=actions.__file__, statistics=stats.__file__).items()}


def fold_ids(ids):
    if len(set(ids)) != len(ids) or len(ids) < FOLDS:
        raise ValueError('At least five distinct TRAIN originals are required')
    order = sorted(range(len(ids)), key=lambda k: hashlib.sha256(('1/'+str(ids[k])).encode()).digest())
    folds = np.empty(len(ids), dtype=np.int64)
    folds[order] = np.arange(len(ids)) % FOLDS
    return folds


def fit_calibration(x, y):
    """Fit five monotone sigmoid curves; each original has equal weight."""
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1.e-8)
    standardized = (x - center) / scale
    params = []
    for col in range(len(LABELS)):
        s, t = standardized[:, col], y[:, col]

        def objective(w):
            slope, bias = w
            z = slope*s + bias
            # Slope L2 = 1. One positive and one negative intercept-only
            # observation keep the intercept finite even with a missing class.
            loss = (np.logaddexp(0, z)-t*z).sum() + slope*slope/2 + 2*np.logaddexp(0, bias)-bias
            error = expit(z)-t
            grad = [s @ error + slope, error.sum() + 2*expit(bias)-1]
            return loss, np.asarray(grad)
        fit = minimize(objective, [0., np.log((t.sum()+1)/(len(t)-t.sum()+1))], jac=True,
                       method='L-BFGS-B', bounds=((0,None),(None,None)), options={'maxiter':200,'ftol':1e-12})
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError(f'Calibration failed for {LABELS[col]}: {fit.message}')
        params.append(fit.x)
    return np.vstack((center, scale, np.asarray(params).T))


def apply_calibration(params, x):
    center, scale, slope, bias = params
    return expit((x-center)/scale*slope + bias)


def load_inputs(directory, split, smoke):
    rows = actions.read_action_rows(split, smoke)
    path = directory / f'{split}_teacher.npz'
    require_digest(path, read(path.with_suffix('.json'))['sha256'])
    with np.load(path, allow_pickle=False) as block:
        np.testing.assert_array_equal(block['image_ids'], rows['image_ids'])
        x = block['scores'].astype(np.float64)
    if x.shape != (len(rows['image_ids']), len(LABELS)) or not np.isfinite(x).all() or np.abs(x).max()>1.00001:
        raise ValueError('Invalid cosine scores')
    return rows, x


def evaluate(directory, split, rows, x, probabilities, smoke):
    report, arrays = stats.analyze(rows, probabilities, seed=1, smoke=smoke)
    inv, labels = rows['inverse'], rows['targets']
    # A whole-image score is shared by scored people of that original.
    solo_auc = {}
    for i, name in enumerate(LABELS):
        positive = labels[:, i].astype(bool)
        positives = int(positive.sum())
        negatives = len(positive) - positives
        solo_auc[name] = None
        if positives and negatives:
            ranks = rankdata(x[inv, i], method='average')
            wins = ranks[positive].sum() - positives * (positives + 1) / 2
            solo_auc[name] = float(wins / (positives * negatives))
    report['whole_image_cosine_auc_scored_people'] = solo_auc
    arrays.update(image_ids=rows['image_ids'], sample_ids=rows['sample_ids'], inverse=inv, targets=labels,
                  text_cosine=x, calibrated_teacher=probabilities)
    if 'fold_ids' in rows:
        arrays['fold_ids'] = rows['fold_ids']
    save_npz(directory/f'{split}_predictions.npz', **arrays)
    write_json(directory/f'{split}_metrics.json', report)
    print(f'{split}: evaluated {len(x)} originals', flush=True)


def lock_info(prior):
    return dict(prior_validation_sha256=sha256_file(prior/'validation_seal.json'), code=code_digests())


def verify(directory, prior):
    lock = read(directory/'validation_seal.json')
    if any(lock[k]!=v for k,v in lock_info(prior).items()) or set(lock['files'])!=set(SEALED):
        raise ValueError('Unexpected source, analysis code or sealed files')
    for name, val in lock['files'].items():
        require_digest(directory/name, val)


def run(split, smoke=False):
    phase = 'smoke' if smoke else 'formal'
    directory, prior = OUT/phase, PRIOR/phase
    if split == 'val':
        if (directory/'validation_seal.json').exists():
            verify(directory, prior)
            return
        rows, x = load_inputs(directory, 'train', smoke)
        folds = fold_ids(rows['image_ids'])
        inverse = rows['inverse']
        y = np.zeros_like(x)
        np.add.at(y, inverse, rows['targets'])
        y /= np.bincount(inverse)[:,None]
        predicted = np.zeros_like(x)
        fold_params = []
        for k in range(FOLDS):
            hold = folds==k
            params = fit_calibration(x[~hold], y[~hold])
            predicted[hold] = apply_calibration(params, x[hold])
            fold_params.append(params)
        params = fit_calibration(x, y)
        save_npz(directory/'fit.npz', params=params, fold_params=np.stack(fold_params), folds=folds,
                 train_ids=rows['image_ids'])
        write_json(directory/'fit.json', dict(seed=1, folds=FOLDS, labels=list(LABELS),
                   train_images=len(x), scored_people=len(inverse), slope_l2=1, slopes=params[2].tolist(),
                   prior_match=sha256_file(prior/'match.npz'), monotone=True))
        rows['fold_ids'] = folds
        evaluate(directory, 'train', rows, x, predicted, smoke)
        rows, x = load_inputs(directory, 'val', smoke)
        evaluate(directory, 'val', rows, x, apply_calibration(params, x), smoke)
        write_json(directory/'validation_seal.json', dict(**lock_info(prior),
                   files={name:sha256_file(directory/name) for name in SEALED}))
    else:
        verify(directory, prior)
        rows, x = load_inputs(directory, 'test', smoke)
        with np.load(directory/'fit.npz',allow_pickle=False) as fit:
            probs = apply_calibration(fit['params'], x)
        evaluate(directory, 'test', rows, x, probs, smoke)
        write_json(directory/'test_manifest.json',dict(validation_seal_sha256=sha256_file(directory/'validation_seal.json'),
                   files={f'test_{name}':sha256_file(directory/f'test_{name}') for name in
                          ('metrics.json','predictions.npz','teacher.json','teacher.npz')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split',choices=('val','test'))
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.split, args.smoke)
