"""Describe how often text-preferred rankings actually change after one feature step."""
import argparse
from pathlib import Path

import numpy as np

from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json


def count_changes(base, teacher, uniform, weighted, target, owners):
    positives = np.flatnonzero(target == 1)
    neg = np.flatnonzero(target == 0)
    counts = {'correctable': 0, 'harmable': 0, 'uniform_corrected': 0, 'uniform_harmed': 0,
              'rank_corrected': 0, 'rank_harmed': 0}
    for lo in range(0, len(positives), 96):
        pos = positives[lo:lo + 96, None]
        other = owners[pos] != owners[neg]
        correctable = other & (base[pos] < base[neg]) & (teacher[pos] > teacher[neg])
        harmable = other & (base[pos] > base[neg]) & (teacher[pos] < teacher[neg])
        counts['correctable'] += int(correctable.sum())
        counts['harmable'] += int(harmable.sum())
        for name, z in [('uniform', uniform), ('rank', weighted)]:
            counts[name + '_corrected'] += int(np.count_nonzero(correctable & (z[pos] > z[neg])))
            counts[name + '_harmed'] += int(np.count_nonzero(harmable & (z[pos] < z[neg])))
    return counts


def run(root):
    signed = read(root/'validation_seal.json')['files']
    for name in ('val_summary.json', 'val_predictions.npz'):
        require_digest(root/name, signed[name])
    records = []
    with np.load(root/'val_predictions.npz', allow_pickle=False) as saved:
        scored = saved['row_ids'] >= 0
        y = saved['targets26'][scored]
        _, owners = np.unique(saved['image_ids'][scored], return_inverse=True)
        fields = [saved[key][scored] for key in ('b_off', 'teacher_prob', 'uniform', 'rank')]
        for task in range(len(TASK_SIZES)):
            cols = list(task_indices(task))
            for col in cols:
                row = dict(emotion=CLASS_ORDER[col], task=task)
                for setting, ix in [('current_head_positive', y[:, cols].any(axis=1)), ('final_scored', y.any(axis=1))]:
                    row[setting] = count_changes(*[f[ix, col] for f in fields], y[ix, col], owners[ix])
                records.append(row)
    write_json(root/'val_pair_diagnostic.json', dict(split='val', fit=False, input_sha256=signed['val_predictions.npz'], classes=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('output/d9_b_rank_trust/seed1/eight'))
    run(parser.parse_args().root)
