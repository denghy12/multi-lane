"""Diagnose final-stage view/text pairing by borrowing all CLIP scores from a matched original."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, task_indices
from scripts.emotic import d9_cls_gate_eight_eval as previous
from scripts.emotic import d9_viewclip_eight_run as study
from scripts.emotic import d9_viewclip_model as model
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import face_patterns, gate_groups
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json


REPEATS = 20
SEED = 1


def paired_donors(stage):
    """Row zero is identity; remaining rows are whole-image derangements within complete mask patterns."""
    groups = gate_groups(face_patterns(stage))
    images = len(stage.image_ids)
    index = np.arange(images)
    image_donors = np.tile(index, (REPEATS + 1, 1))
    rng = np.random.default_rng(SEED)
    for assignment in image_donors[1:]:
        for group in groups:
            cycle = rng.permutation(group)
            assignment[cycle] = np.roll(cycle, 1)
        if not np.array_equal(np.sort(assignment), index):
            raise ValueError('Duplicate or missing donor original')
    movable = sum(len(group) for group in groups)
    if not ((image_donors[1:] != index).sum(axis=1) == movable).all():
        raise ValueError('Every non-singleton original must have a different donor')
    counts = stage.counts
    starts = np.r_[0, counts.cumsum()[:-1]]
    owner = np.asarray(stage.roster_inverse)
    within_image = np.arange(len(owner)) - starts[owner]
    person_donors = starts[image_donors[:, owner]] + within_image
    masks = np.asarray(stage.roster_reliable)
    np.testing.assert_array_equal(masks[person_donors], np.broadcast_to(masks, person_donors.shape))
    return image_donors, person_donors, movable


def measure(stage, scores, gains, arrays):
    base = previous.prefix_metrics(stage, torch.from_numpy(scores))
    reliable, owners, y = arrays['reliable'], arrays['inverse'], arrays['labels']
    action_rows = {}
    for c, name in enumerate(CLASS_ORDER):
        valid = np.ones(len(reliable), dtype=bool)
        high = (arrays['branches'][:, c, 2] >= 0) & (arrays['branches'][:, c, :2] < 0).all(1)
        masks = [(v, j, reliable if j == 2 else valid) for j, v in enumerate(VIEWS)]
        masks.append(('face_high_others_low', 2, reliable & high))
        action_rows[name] = {
            key: study.budget_row(gains[:, c, j], arrays['actual_gain'][:, c, j],
                                  y[:, c], owners, mask)
            for key, j, mask in masks}
    macro = {}
    for category, views in (('all_views', VIEWS), ('face_high_others_low', ['face_high_others_low'])):
        rows = [group[key] for group in action_rows.values() for key in views
                if group[key]['selected_people'] > 0]
        macro[category] = (
            float(np.mean([row['image_mean_actual_gain'] for row in rows])) if rows else None)
    summary = dict(mAP=base['mAP'], image_bce=base['image_bce'], **macro)
    return dict(metrics=summary, class_AP=base['class_AP'], actions=action_rows)


@torch.inference_mode()
def run(args):
    pred = args.out / f'{args.split}_predictions' / 'task7.npz'
    primary = read(args.out / f'{args.split}_metrics.json')['stages'][-1]
    require_digest(pred, primary['prediction_sha256'])
    lock = args.out / 'validation_seal.json'
    old_lock = args.source / 'validation_seal.json'
    seal = read(lock)
    if seal['source_seal_sha256'] != sha256_file(old_lock) or seal['code_sha256'] != study.code_signature():
        raise ValueError('Validation source or primary study code changed')
    for task in study.TASKS:
        for name in study.fit_files(task):
            require_digest(args.out / name, seal['files'][name])
    _, stage = previous.read_capture(args.source, args.split, max(study.TASKS), args.mode == 'smoke',
                                     sha256_file(old_lock) if args.split == 'test' else None)
    table = study.clip_table(args, args.split)
    clip_path = args.clip_dir / f'{args.split}_clip.npz'
    clip_sha = sha256_file(clip_path)
    if args.split == 'val':
        require_digest(clip_path, seal['val_clip_sha256'])
    elif read(clip_path.with_suffix('.json'))['identity']['validation_seal_sha256'] != sha256_file(lock):
        raise ValueError('Test CLIP scores belong to a different Validation lock')

    with np.load(pred, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ('labels', 'reliable', 'inverse', 'with_clip', 'with_clip_gain',
                                              'branches', 'actual_gain')}
        np.testing.assert_array_equal(stage.sample_ids, data['sample_ids'])
        np.testing.assert_array_equal(stage.image_ids, data['image_ids'])
        np.testing.assert_array_equal(stage.targets.numpy(), arrays['labels'])
        np.testing.assert_array_equal(stage.inverse.numpy(), arrays['inverse'])
    image_donors, person_donors, movable = paired_donors(stage)
    size = (REPEATS + 1, len(stage.sample_ids), len(CLASS_ORDER))
    scores = np.empty(size, dtype=np.float64)
    gains = np.empty((*size, len(VIEWS)), dtype=np.float64)
    models = study.load_models(args)

    for task in study.TASKS:
        cols = list(task_indices(task))
        columns = slice(cols[0], cols[-1] + 1)
        head_stage = replace(stage, cls=stage.cls[:, task], targets=stage.targets[:, columns],
                             branch_logits=stage.branch_logits[:, columns])
        gate = models[task]['with_clip']
        correct = study.matching_clip(table, stage, task)
        branches, _ = gate.gain_features(head_stage, correct)
        prepared = gate.prepare(head_stage)
        for r, donor in enumerate(person_donors):
            features = model._features(branches, head_stage.roster_reliable, correct[donor], True)
            predicted = gate.predictor(features, head_stage.roster_reliable)
            pooled = model._image_gains(head_stage, predicted)
            weights, _ = gate._gate(gate.gate_input(prepared, pooled), len(stage.image_ids))
            scores[r, :, columns] = gate._readout(prepared, weights).numpy()
            gains[r, :, columns, :] = predicted[head_stage.score_rows].numpy()
        print(f'{args.split} swapped head {task}: {REPEATS} rotations of whole originals', flush=True)
    np.testing.assert_allclose(scores[0], arrays['with_clip'], atol=1e-9, rtol=0)
    np.testing.assert_allclose(gains[0], arrays['with_clip_gain'], atol=1e-9, rtol=0)
    observed = measure(stage, scores[0], gains[0], arrays)
    for k in ('mAP', 'image_bce'):
        np.testing.assert_allclose(observed['metrics'][k], primary['metrics']['with_clip'][k], atol=1e-10)
    rows = [measure(stage, scores[r], gains[r], arrays) for r in range(1, REPEATS + 1)]
    aggregate = {}
    for key, self_score in observed['metrics'].items():
        if self_score is None:
            aggregate[key] = None
            continue
        swaps = np.asarray([row['metrics'][key] for row in rows])
        aggregate[key] = dict(correct=self_score, swapped_mean=float(swaps.mean()),
                              correct_minus_swapped_mean=float(self_score - swaps.mean()),
                              swapped_min=float(swaps.min()), swapped_max=float(swaps.max()))

    assignments = args.out / f'{args.split}_clip_swap_donors.npz'
    save_npz(assignments, image_ids=stage.image_ids, donor_image_index=image_donors)
    report = dict(split=args.split, task=7, mode=args.mode, seed=SEED, repeats=REPEATS,
                  people=len(stage.sample_ids), images=len(stage.image_ids), movable_images=movable,
                  validation_seal_sha256=sha256_file(lock), final_predictions_sha256=sha256_file(pred),
                  clip_sha256=clip_sha, script_sha256=sha256_file(Path(__file__)),
                  donor_sha256=sha256_file(assignments), aggregate=aggregate, correct=observed, swaps=rows)
    write_json(args.out / f'{args.split}_clip_swap.json', report)
    print(args.split, 'self minus swap:', {k: s['correct_minus_swapped_mean']
                                           for k, s in aggregate.items() if s}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--mode', required=True, choices=('smoke', 'formal'))
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--clip-dir', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(parser.parse_args())
