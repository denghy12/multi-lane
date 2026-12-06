"""Replay the historical OOF and text-correction controls on the official prefix cohorts."""
from pathlib import Path

import numpy as np

from scripts.emotic.d9_a_eight_eval import read, require_digest


def verify(split, path, result, oof_root, prior_root):
    """Check the sealed historical predictions and per-prefix metrics before publishing."""
    oof_root, prior_root = Path(oof_root), Path(prior_root)
    oof_metrics = read(oof_root / f'{split}_metrics.json')
    prior_metrics = read(prior_root / f'{split}_summary.json')
    prior_path = prior_root / f'{split}_predictions.npz'
    require_digest(prior_path, prior_metrics['prediction_sha256'])
    if split == 'val':
        for root, summary in ((oof_root, 'val_metrics.json'), (prior_root, 'val_summary.json')):
            signed = read(root / 'validation_seal.json')['files']
            require_digest(root / summary, signed[summary])
    else:
        require_digest(oof_root / 'validation_seal.json', oof_metrics['validation_seal_sha256'])
        require_digest(prior_root / 'validation_seal.json', prior_metrics['val_seal_sha256'])

    maximum = {}

    def check(key, actual, expected, atol):
        actual = np.asarray(actual, dtype=np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f'{split} {key}: invalid shape or non-finite historical replay')
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg=f'{split} {key} replay')
        maximum[key] = max(maximum.get(key, 0.), float(np.max(np.abs(actual - expected))))

    oof_names = {'fixed_off': 'fixed_anchor', 'gate_off': 'oof', 'mean_off': 'oof_train_mean'}
    prior_names = {'fixed_on': 'fixed_on', 'fixed_off': 'fixed_off'}
    with np.load(path, allow_pickle=False) as current, np.load(prior_path, allow_pickle=False) as prior:
        # Both historical runs used the same visible roster on the full-TRAIN branches.
        for key in ('roster_ids', 'image_ids', 'row_ids', 'targets26'):
            np.testing.assert_array_equal(current[key], prior[key])
        for key in ('fixed_off', 'fixed_on', 'teacher_prob'):
            check('prior_' + key, current[key], prior[key], 1e-9 if key != 'teacher_prob' else 1e-12)
        ids, images, targets, row_ids = (current[k] for k in ('roster_ids', 'image_ids', 'targets26', 'row_ids'))
        data = {name: current[name] for name in oof_names}
        if any(len(v['stages']) != 8 for v in (result, oof_metrics, prior_metrics)):
            raise ValueError('Expected all eight incremental stages')
        for task, stage in enumerate(result['stages']):
            width = (5 + 3 * task)
            rows = np.flatnonzero((row_ids >= 0) & targets[:, :width].any(axis=1))
            rows = rows[np.argsort(row_ids[rows], kind='stable')]
            hist = oof_metrics['stages'][task]
            oof_path = oof_root / f'{split}_predictions' / f'task{task}.npz'
            require_digest(oof_path, hist['prediction_sha256'])
            with np.load(oof_path, allow_pickle=False) as archived:
                np.testing.assert_array_equal(ids[rows], archived['sample_ids'])
                np.testing.assert_array_equal(images[rows], archived['image_ids'][archived['inverse']])
                np.testing.assert_array_equal(targets[rows, :width], archived['labels'])
                for name, source in oof_names.items():
                    check('oof_' + name, data[name][rows, :width], archived[source], 1e-9)
            for old, mapping in ((hist, oof_names), (prior_metrics['stages'][task], prior_names)):
                if any(stage[key] != old[key] for key in ('task', 'people', 'images')):
                    raise ValueError(f'{split} Task {task} scoring cohort mismatch')
                for name, source in mapping.items():
                    a, b = stage['metrics'][name], old['metrics'][source]
                    check('mAP', a['mAP'], b['mAP'], 1e-8)
                    check('image_bce', a['image_bce'], b['image_bce'], 1e-7)
                    if set(a['class_AP']) != set(b['class_AP']):
                        raise ValueError(f'{split} Task {task} class names differ')
                    for label, ap in a['class_AP'].items():
                        check('class_AP', ap, b['class_AP'][label], 1e-8)
    return maximum
