"""Independently replay the Task 0 oracle comparisons from frozen per-person logits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import average_precision


def audit_split(predictions, history=None, summary_file=None, smoke_subset=False):
    with np.load(predictions, allow_pickle=False) as saved:
        logits = saved['logits'].astype(np.float64)
        targets = saved['labels'].astype(np.float64)
        people = saved['sample_ids']
        owners = saved['person_image_ids']
        reliable = saved['reliable']
        names = saved['action_names']
    n_rows, actions, classes = logits.shape
    if (n_rows == 0 or targets.shape != (n_rows, 5) or classes != 5
            or any(v.shape != (n_rows,) for v in (people, owners, reliable))
            or len(np.unique(people)) != n_rows or names.shape != (actions,)
            or len(np.unique(names)) != actions or not np.isfinite(logits).all()
            or not np.isin(targets, [0, 1]).all() or not np.isin(reliable, [0, 1]).all()):
        raise ValueError('Invalid Task 0 prediction archive or duplicate scored people/actions')
    if history is not None:
        with np.load(history, allow_pickle=False) as old:
            # Smoke keeps every scored person from the selected originals. Formal must cover every row.
            all_owners = old['image_ids'][old['inverse']]
            keep = np.isin(all_owners, owners) if smoke_subset else slice(None)
            for field, values in [('sample_ids', people), ('labels', targets), ('reliable', reliable)]:
                np.testing.assert_array_equal(old[field][keep], values, err_msg=field)
            np.testing.assert_array_equal(all_owners[keep], owners)
            np.testing.assert_allclose(old['fixed_anchor'][keep], logits[:, 0], rtol=0, atol=1e-8)

    # Recompute BCE using PyTorch directly, independently of the numpy metric pipeline.
    scores = torch.from_numpy(logits)
    gold = torch.from_numpy(targets)[:, None, :].expand_as(scores)
    losses = torch.nn.functional.binary_cross_entropy_with_logits(scores, gold, reduction='none').mean(-1).numpy()
    rows = np.arange(n_rows)
    by_original = {}
    for row, owner in enumerate(owners):
        by_original.setdefault(owner, []).append(row)
    per_person = losses.argmin(1)
    shared = np.zeros(n_rows, dtype=np.int64)
    improvements = []
    for members in by_original.values():
        idx = np.asarray(members)
        best = int(losses[idx].mean(0).argmin())
        shared[idx] = best
        fixed_bce = losses[idx, 0].mean()
        whole_bce = losses[idx, best].mean()
        people_bce = losses[idx, per_person[idx]].mean()
        if people_bce > whole_bce + 1e-12 or whole_bce > fixed_bce + 1e-12:
            raise ValueError('Chosen BCE exceeds a feasible alternative')
        if len(idx) == 1 and best != per_person[idx[0]]:
            raise ValueError('Single-scored-person image did not select identical actions')
        improvements.append([len(idx), fixed_bce - whole_bce, fixed_bce - people_bce])
    records = np.asarray(improvements)
    groups = {}
    for key, mask in [('all', records[:, 0] > 0), ('scored_single', records[:, 0] == 1),
                      ('scored_multi', records[:, 0] > 1)]:
        subset = records[mask]
        if len(subset):
            groups[key] = dict(images=len(subset), people=int(subset[:, 0].sum()),
                               shared_gain=float(subset[:, 1].mean()), person_gain=float(subset[:, 2].mean()),
                               sharing_cost=float(np.mean(subset[:, 2] - subset[:, 1])))

    methods = {}
    for key, choices in [('fixed', np.zeros(n_rows, dtype=int)),
                         ('image_oracle', shared), ('person_oracle', per_person)]:
        probs = torch.from_numpy(logits[rows, choices]).float().sigmoid().numpy()
        ap = [100 * average_precision(scores, y) for scores, y in zip(probs.T, targets.T)]
        people_loss = losses[rows, choices]
        img_bce = np.mean([people_loss[members].mean() for members in by_original.values()])
        methods[key] = dict(mAP=float(np.mean(ap)), image_bce=float(img_bce), class_AP=ap)
    if summary_file is not None:
        reported = json.loads(summary_file.read_text())['methods']
        for method, measured in methods.items():
            for metric, tolerance in [('mAP', 1e-7), ('image_bce', 2e-7)]:
                np.testing.assert_allclose(measured[metric], reported[method][metric], rtol=0, atol=tolerance,
                                           err_msg=f'{method} {metric}')
    return dict(source=str(predictions), compared_history=history is not None,
                compared_report=summary_file is not None, actions=names.tolist(), groups=groups, methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--history', type=Path, help='PCA width archive, including val_predictions and test_predictions')
    parser.add_argument('--smoke-subset', action='store_true', help='Match only selected complete originals in history')
    parser.add_argument('--val-summary', type=Path)
    parser.add_argument('--test-summary', type=Path)
    args = parser.parse_args()
    result = {}
    for split in ('val', 'test'):
        history = args.history / f'{split}_predictions/task0.npz' if args.history else None
        result[split] = audit_split(getattr(args, split), history, getattr(args, f'{split}_summary'), args.smoke_subset)
    if result['val']['actions'] != result['test']['actions']:
        raise ValueError('Validation and Test used different candidate names or order')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Independently replayed Task 0 fixed, image and person oracles: {args.out}')


if __name__ == '__main__':
    main()
