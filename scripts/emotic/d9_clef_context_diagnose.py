"""Check whether high Full scores that survive a mask are more often unannotated."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, task_indices
from scripts.emotic import d9_clef_context_capture as capture
from scripts.emotic.evaluate_d9_relation import write_json


CLASS_NAMES = tuple(CLASS_ORDER[index] for index in task_indices(0))
CUTOFF = 0.5
DRAWS = 400
SEED = 1
FULL_DROP = 0.05
SCORE_BOUNDS = (0.50, 0.65, 0.80, 0.90, 1.00)


def full_downweight_gain(branch_logits, reliable, labels):
    """BCE improvement for an illustrative single action moving 5 pp from Full."""
    prior = np.where(reliable[:, None], [0.64, 0.16, 0.20], [0.80, 0.20, 0.0])
    lighter = prior.copy()
    lighter[:, 0] -= FULL_DROP
    lighter[:, 1:] += FULL_DROP * prior[:, 1:] / prior[:, 1:].sum(axis=1, keepdims=True)
    reference = (prior[:, None] * branch_logits).sum(axis=2)
    adjusted = (lighter[:, None] * branch_logits).sum(axis=2)
    signed = 1 - 2 * labels
    return np.logaddexp(0., signed * reference) - np.logaddexp(0., signed * adjusted)


def _group(rows, labels, gain, owners):
    n = int(rows.sum())
    missing = int((rows & (labels == 0)).sum())
    return dict(people=n, originals=len(np.unique(owners[rows])),
                with_annotation=n - missing, without_annotation=missing,
                unannotated_fraction=missing / n if n else None,
                mean_bce_gain_lowering_full=float(gain[rows].mean()) if n else None)


def _bootstrap_rates(rows, labels, owners, multiplicities):
    if not rows.any():
        return np.full(len(multiplicities), np.nan)
    size = multiplicities.shape[1]
    total = multiplicities @ np.bincount(owners[rows], minlength=size)
    missing = multiplicities @ np.bincount(owners[rows & (labels == 0)], minlength=size)
    return np.divide(missing, total, out=np.full(len(total), np.nan), where=total > 0)


def _interval(values):
    finite = values[np.isfinite(values)]
    return dict(draws_with_both_groups=len(finite),
                interval_95=np.quantile(finite, [.025, .975]).tolist() if len(finite) else None)


def _difference(first, second):
    return None if first is None or second is None else first - second


def _compare(high, persisted, labels, gain, owners, draws=None):
    groups = {'retained': high & persisted, 'dropped': high & ~persisted}
    result = {name: _group(rows, labels, gain, owners) for name, rows in groups.items()}
    result['retained_minus_dropped'] = _difference(
        result['retained']['unannotated_fraction'], result['dropped']['unannotated_fraction'])
    if draws is None:
        return result, None
    diff = (_bootstrap_rates(groups['retained'], labels, owners, draws)
            - _bootstrap_rates(groups['dropped'], labels, owners, draws))
    result['retained_minus_dropped_bootstrap'] = _interval(diff)
    return result, diff


def _paired(high, target, background, labels, gain, owners, draws=None):
    target_result, target_diff = _compare(high, target, labels, gain, owners, draws)
    background_result, background_diff = _compare(high, background, labels, gain, owners, draws)
    result = dict(target=target_result, background=background_result,
                  target_minus_background_separation=_difference(
                      target_result['retained_minus_dropped'],
                      background_result['retained_minus_dropped']))
    if draws is not None:
        result['target_minus_background_separation_bootstrap'] = _interval(target_diff - background_diff)
    return result


def _draw_images(images, repeats):
    # The same resampling multiplicities are used for target and control masks.
    rng = np.random.default_rng(SEED)
    return rng.multinomial(images, np.full(images, 1. / images), size=repeats)


def diagnose(stage, data, repeats):
    """Use held-out labels to describe the fixed probe, with no model fitting."""
    scored = stage.score_rows.numpy()
    owners = stage.inverse.numpy()
    labels = stage.targets.numpy()
    reliable = stage.reliable.numpy()
    gain = full_downweight_gain(stage.branch_logits.numpy(), reliable, labels)
    clean = expit(data['clean'][scored].astype(np.float64))
    target = data['target_masked'][scored] >= 0
    background = data['background_masked'][scored] >= 0
    valid_target = data['target_valid'][scored]
    matched = valid_target & data['control_valid'][scored]
    overlaps = data['target_overlaps_other'][scored]
    draws = _draw_images(len(stage.image_ids), repeats)

    analyses = {}
    for c, name in enumerate(CLASS_NAMES):
        high = clean[:, c] >= CUTOFF
        y, delta = labels[:, c], gain[:, c]
        all_targets, _ = _compare(high & valid_target, target[:, c], y, delta, owners, draws)
        paired_high = high & matched
        paired = _paired(paired_high, target[:, c], background[:, c], y, delta, owners, draws)
        no_overlap = _paired(paired_high & ~overlaps, target[:, c], background[:, c],
                             y, delta, owners, draws)
        score_bands = []
        for start, stop in zip(SCORE_BOUNDS, SCORE_BOUNDS[1:]):
            right = clean[:, c] < stop if stop < 1. else clean[:, c] <= stop
            selected = paired_high & (clean[:, c] >= start) & right
            row = _paired(selected, target[:, c], background[:, c], y, delta, owners)
            score_bands.append(dict(clean_probability_interval=[start, stop], people=int(selected.sum()), **row))
        analyses[name] = dict(high_clean_people=int(high.sum()),
                              high_clean_without_annotation=int((high & (y == 0)).sum()),
                              with_valid_target_mask=all_targets, matched_masks=paired,
                              matched_masks_target_without_other_person_overlap=no_overlap,
                              matched_masks_by_clean_probability=score_bands)
    areas = data['mask_area'][scored][valid_target]
    return dict(images=len(stage.image_ids), scored_people=len(labels), complete_roster_people=len(stage.roster_ids),
                valid_target_people=int(valid_target.sum()), valid_both_people=int(matched.sum()),
                valid_target_overlapping_other_people=int((valid_target & overlaps).sum()),
                target_box_area_percentiles=np.quantile(areas, [.25, .5, .75]).tolist() if len(areas) else None,
                clean_and_masked_cutoff=CUTOFF, bootstrap_draws=repeats, bootstrap_seed=SEED,
                lower_full_by=FULL_DROP, classes=analyses)


def run(source, task0_source, out, mode, split):
    smoke = mode == 'smoke'
    stage = capture.load_stage(source, task0_source, split, smoke)
    data = capture.load_capture(out, stage, split, smoke)
    result = diagnose(stage, data, 12 if smoke else DRAWS)
    capture_path = out / 'capture' / f'{split}.npz'
    write_json(out / f'{split}_context_diagnostic.json',
               dict(split=split, mode=mode, capture_sha256=sha256_file(capture_path), **result))
    affection = result['classes']['Affection']['matched_masks']
    for mask in ('target', 'background'):
        comparison = affection[mask]
        counts = [(comparison[k]['without_annotation'], comparison[k]['people'])
                  for k in ('retained', 'dropped')]
        print(f'{split} Affection {mask}: without annotation / high Full, retained vs dropped = {counts}', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--task0-source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    args = parser.parse_args()
    run(args.source, args.task0_source, args.out, args.mode, args.split)
