"""Use disagreements on held-out TRAIN originals to weight each class's soft update."""
import argparse
from pathlib import Path

import numpy as np

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, task_indices
from scripts.emotic.d9_a_eight_eval import read
from scripts.emotic.evaluate_d9_relation import write_json


def counts_for_fold(scores, teacher, labels, image_ids):
    """Count strict opposite rankings of cross-image, positive-negative person pairs."""
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    neg_z, neg_q, neg_images = scores[negatives], teacher[negatives], image_ids[negatives]
    corrected = harmed = eligible = tied = 0
    for start in range(0, len(positives), 96):
        rows = positives[start:start + 96]
        other = image_ids[rows, None] != neg_images
        z = scores[rows, None] - neg_z
        q = teacher[rows, None] - neg_q
        eligible += int(np.count_nonzero(other))
        tied += int(np.count_nonzero(other & ((z == 0.) | (q == 0.))))
        corrected += int(np.count_nonzero(other & (z < 0.) & (q > 0.)))
        harmed += int(np.count_nonzero(other & (z > 0.) & (q < 0.)))
    return dict(positive_people=len(positives), negative_people=len(negatives), eligible_pairs=eligible,
                tie_pairs=tied, corrected=corrected, harmed=harmed)


def task_evidence(data, class_names):
    z, q, y, images, folds = (np.asarray(data[k]) for k in ('logits', 'teacher', 'targets', 'images', 'folds'))
    if (z.ndim != 2 or not len(z) or z.shape != q.shape or z.shape != y.shape or
            z.shape[1] != len(class_names) or folds.shape != images.shape or folds.shape != (len(z),) or
            not np.isfinite(z).all() or not np.isfinite(q).all() or not np.isin(y, [0, 1]).all() or
            (q < 0).any() or (q > 1).any() or folds.dtype.kind not in 'iu'):
        raise ValueError('Invalid TRAIN predictions or folds')
    _, owners = np.unique(images, return_inverse=True)
    if len(np.unique(np.column_stack((owners, folds)), axis=0)) != 1 + owners.max():
        raise ValueError('People from one original occur in different folds')
    fold_ids = np.unique(folds)
    if len(fold_ids) < 2:
        raise ValueError('Expected multiple TRAIN holdouts')
    report = []
    for col, name in enumerate(class_names):
        rows = []
        for f in fold_ids:
            ix = folds == f
            rows.append(dict(fold=int(f), **counts_for_fold(z[ix, col], q[ix, col], y[ix, col], owners[ix])))
        wins = sum(row['corrected'] for row in rows)
        losses = sum(row['harmed'] for row in rows)
        report.append(dict(emotion=name, corrected=wins, harmed=losses, disagreement_pairs=wins + losses,
                           gain=wins / (wins + losses) if wins + losses else 0., folds=rows))
    return report


def lock_rule(directory, seed):
    gains, records, sources = [], [], {}
    for task in range(len(TASK_SIZES)):
        path = directory / f'task{task}.npz'
        with np.load(path, allow_pickle=False) as data:
            evidence = task_evidence(data, [CLASS_ORDER[c] for c in task_indices(task)])
        records.append(evidence)
        gains.append([entry['gain'] for entry in evidence])
        sources[path.name] = sha256_file(path)
    metadata = directory / 'provenance.json'
    sources[metadata.name] = sha256_file(metadata)
    payload = dict(seed=seed, protocol='b5c3', gains=gains, classes=records,
                   formula='corrected / (corrected + harmed); strict cross-image pairs within each fold; empty = 0',
                   provenance=dict(files=sources, source=read(metadata), code_sha256=sha256_file(Path(__file__))))
    dest = directory / 'rule.json'
    if dest.exists() and read(dest) != payload:
        raise ValueError('Refusing to replace a prior rule with different TRAIN inputs')
    write_json(dest, payload)
    print('Locked TRAIN rule', seed, [(r['emotion'], round(r['gain'], 3)) for t in records for r in t], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    lock_rule(args.train, args.seed)
