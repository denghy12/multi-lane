"""Explain the locked update on Validation people with and without any label of the current head."""
from pathlib import Path

import numpy as np

from multi_lane.track_a.runner import TASK_SIZES, task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight_metrics import summarize
from scripts.emotic.d9_cocoer_eight_update import hard_prompt
from scripts.emotic.evaluate_d9_relation import write_json


def diagnose(root):
    sealed = read(root/'validation_seal.json')
    heads, groups = [], []
    for t in range(len(TASK_SIZES)):
        fit, predictions = f'fit/task{t}.json', f'val/task{t}.npz'
        for name in (fit, predictions):
            require_digest(root/name, sealed[name])
        with np.load(root/predictions, allow_pickle=False) as data:
            head = {key: data[key] for key in data.files}
        labels = head['targets26'][:, list(task_indices(t))]
        valid = head['row_ids'] >= 0
        positive = labels.any(axis=1)
        teacher = hard_prompt(head['teacher_prob']).any(axis=1)
        result = {}
        for name, mask in [('has_label', valid & positive), ('none_marked', valid & ~positive)]:
            y = labels[mask]
            result[name] = dict(people=int(mask.sum()), prompted=int(teacher[mask].sum()))
            for method in ('own','shuffled','off'):
                z = head[method][mask]
                result[name][method+'_bce'] = float(np.logaddexp(0., np.where(y > 0, -z, z)).mean())
        mean_gain = float(np.mean(read(root/fit)['teacher']['class_gain']))
        groups.append(dict(task=t, mean_gain=mean_gain, **result))
        # The anchored affine readout is linear in the step for a fixed person and prompt.
        # Use the own slot of the established summarizer for this extra control only.
        head['own'] = head['off'] + mean_gain * (head['own'] - head['off'])
        heads.append(head)
    summary = summarize(heads)
    return dict(head_groups=groups, uniform_gain_validation=summary['aggregate']['own'],
                weighted_gain_validation=summary['aggregate']['weighted'],
                weighted_minus_uniform=summary['final_comparisons']['weighted_minus_own'])


if __name__ == '__main__':
    output = Path('output/d9_cocoer_eight/seed1/formal')
    write_json(output/'val_update_analysis.json', diagnose(output))
