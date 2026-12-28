"""Phase 1: CPU only, no fitting, no model selection. Build and reload the real manifests."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.emotic.d9_class_order import (
    ORDERS, SIZES, SOURCE_SHA, ROOT, digest, locked, reference, relabel, run_dir, spec_for,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_frozen(split):
    # Archived full-image/text and crop embeddings were captured before incremental training.
    common = Path('../multi-lane-main-d9-cocoer-vi/output/d9_cocoer_vi/seed1/features')
    local = Path('../multi-lane-main-d9-vi-repair/output/d9_vi_repair/seed1/features')
    full, crops = [base / (split + '.npz') for base in (common, local)]
    meta, aux = [json.loads(p.with_suffix('.json').read_text()) for p in (full, crops)]
    require(sha(full) == meta['sha256'] == aux['identity']['full'] and sha(crops) == aux['sha256'],
            f'Frozen inputs changed: {split}')
    with np.load(full, allow_pickle=False) as cache, np.load(crops, allow_pickle=False) as views:
        ids, text, face = cache['ids'], cache['text'], cache['face']
        np.testing.assert_array_equal(ids, views['ids'])
        require(len(set(ids)) == len(ids) and text.shape == (26, 512), 'Invalid CLIP roster or vocabulary')
        require(np.isfinite(text).all() and np.isfinite(cache['vectors']).all(), 'Bad CLIP embeddings')
        local_values = views['crops']
        require(np.isfinite(local_values).all() and not local_values[~face, 1].any(), 'Invalid masked face')
        return dict(zip(ids, face)), text


def labels(split):
    from scripts.emotic.d9_stack_protocol_io import label_lookup
    entries = label_lookup(split, tuple(range(26)))
    return list(entries), np.stack([v[1] for v in entries.values()]).astype(bool)


def check_reader(spec, manifest):
    """Fresh process. Exercise the actual capture reader with its installed CLASS_ORDER."""
    from scripts.emotic.d9_stack_protocol_io import checked_manifest, cohort
    from scripts.emotic.d9_class_order import run_dir
    directory = run_dir(spec)
    checked_manifest(directory, spec['protocol'])
    record = json.loads((directory / 'audit.json').read_text())
    for split in ('train', 'val', 'test'):
        ids, targets, _ = cohort(manifest, split, 0, None)
        if split != 'train':
            require(digest(ids.tolist()) == record['rosters'][split], 'Wrong evaluation IDs')
            for task, stage in zip(spec['tasks'], record['stages']):
                y = targets[:, :len(task['seen_ids'])].astype(bool)
                require(hashlib.sha256(y.tobytes()).hexdigest() == stage[split + '_labels_sha256'],
                        'Wrong cumulative label matrix')
        else:
            for t, stage in enumerate(record['stages']):
                if t:
                    ids, targets, _ = cohort(manifest, 'train', t, None)
                require(digest(ids.tolist()) == stage['ids_sha256'] and
                        hashlib.sha256(targets.astype(bool).tobytes()).hexdigest() == stage['labels_sha256'],
                        'Mismatch between actual visual supervision and capture labels')
    print('Capture labels verified', spec['protocol'], spec['order'], flush=True)


def check_pixels(spec, out):
    """Read actual training crops through the native LabelView, without a model."""
    import torch
    from multi_lane.track_a.d9_joint_data import build_joint_source
    from multi_lane.track_a.runner import LabelView, set_seed, task_indices
    from scripts.emotic.d9_full_train_oof_eight_stage1 import load_partition
    from scripts.emotic.run_r1_frozen_cross_view import input_paths
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only loader check')
    set_seed(spec['train_seed'], tf32=True)
    native = build_joint_source(input_paths(), 'train')
    data = relabel(native, spec)
    _, _, cohorts = load_partition(out / 'folds.json', 'formal', data)
    for task, rows in zip(spec['tasks'], cohorts):
        # One real crop and one absent/unreliable face per stage.
        picked = [next(i for i in rows if bool(data.face_reliable[i]) == flag) for flag in (True, False)]
        view = LabelView(data, picked, task_indices(task['task']), include_sample_id=True)
        for j, i in enumerate(picked):
            pixels, y, person = view[j]
            require(person == native.sample_ids[i], 'Changed person ID')
            np.testing.assert_array_equal(y.numpy(), [c in native.targets[i] for c in task['canonical_ids']])
            require(bool(pixels['evidence_face_reliable']) == bool(native.face_reliable[i]) and
                    bool(pixels['face_training_valid']) == bool(native.face_training_valid[i]), 'Wrong face mask')
            for key in ('full', 'person', 'face', 'evidence_full', 'evidence_person', 'evidence_face'):
                require(tuple(pixels[key].shape) == (3, 224, 224) and torch.isfinite(pixels[key]).all(),
                        'Invalid training pixels: ' + key)
    print('Training pixels verified', spec['protocol'], spec['order'], 2 * len(cohorts), flush=True)


def coverage(y):
    require(len(y) > 0, 'Empty split')
    n = y.sum(0).astype(int)
    return dict(people=len(y), positives=n.tolist(), negatives=(len(y) - n).tolist(),
                min_pos=int(n.min()), min_neg=int(len(y) - n.max()))


def audit_task(task, rows, source, y_all, groups, val_test, roster, slots, assignment, manifest):
    from scripts.emotic.d9_full_train_oof_eight_stage1 import task_population
    from scripts.emotic.d9_full_train_oof_stage1 import FULL_BATCH, FULL_EPOCHS
    t = task['task']
    y = y_all[:, task['canonical_ids']]
    np.testing.assert_array_equal(rows, np.flatnonzero(y.any(1)))
    y = y[rows]
    ids = [source.sample_ids[i] for i in rows]
    valid = np.asarray(source.face_training_valid, bool)[rows]
    reliable = np.asarray(source.face_reliable, bool)[rows]
    require(not (reliable & ~valid).any(), 'Reliable face without a valid match')
    task_groups = groups[rows]
    label_positions = np.array([[c in source.targets[i] for c in task['slots']] for i in rows])
    np.testing.assert_array_equal(label_positions, y)
    task_slots = slots[rows]
    updates = (len(rows) + FULL_BATCH - 1) // FULL_BATCH
    stage = dict(task=1+t, classes=task['classes'], images=len(set(task_groups)), train=len(rows),
                 context_only=sum(roster[im] for im in set(task_groups)) - len(rows),
                 valid=int(valid.sum()), reliable=int(reliable.sum()), positives=y.sum(0).tolist(),
                 ids_sha256=digest(ids), labels_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
                 updates_per_epoch=updates, full_updates=updates * FULL_EPOCHS)
    for split, targets in val_test.items():
        seen = targets[:, task['seen_ids']]
        stage[split] = int(seen.any(1).sum())
        stage[split + '_labels_sha256'] = hashlib.sha256(seen.tobytes()).hexdigest()
        stage[split + '_positives'] = seen.sum(0).tolist()
    checks = []
    for f in range(7):
        held = task_slots == f
        inner = (f + 1) % 7
        calibration = task_slots == inner
        train = ~held
        fit = train & ~calibration
        rec = manifest['folds'][f]['task_holdouts'][str(t)]
        roles = {im: 'fusion' if fold == f else 'branch' for im, fold in assignment.items()}
        actual_train, _, _ = task_population(source, rows, roles, rec, t)
        np.testing.assert_array_equal(actual_train, np.asarray(rows)[train])
        np.testing.assert_array_equal(y[held].sum(0), rec['holdout_positives'])
        require(not (set(task_groups[held]) & set(task_groups[train])) and
                not (set(task_groups[fit]) & set(task_groups[calibration])), 'Image leakage')
        require(len(set(task_groups[held])) == len(rec['holdout_images']), 'Broken held roster')
        detail = dict(task=1+t, outer=f, inner=inner, train_images=len(set(task_groups[train])),
                      held_images=len(rec['holdout_images']), reliable=int((reliable & train).sum()),
                      train=coverage(y[train]), face=coverage(y[train & valid]),
                      held=coverage(y[held]), nested_fit=coverage(y[fit]), calibration=coverage(y[calibration]))
        for key in ('train', 'nested_fit', 'face'):
            require(min(detail[key]['min_pos'], detail[key]['min_neg']) > 0, f'{t}/{f} missing {key} class')
        require(detail['reliable'] and y[calibration].any() and not y[calibration].all(),
                'No reliable face or unusable temperature calibration')
        checks.append(detail)
    require(sum(v['held']['people'] for v in checks) == len(rows), 'Incomplete OOF coverage')
    return stage, checks


def audit(protocol):
    from collections import Counter
    from scripts.emotic.d9_order_worker import install
    canonical = install(protocol, 'A')
    from multi_lane.track_a.d9_joint_data import build_joint_source
    from scripts.emotic.d9_full_train_oof_eight_stage1 import load_partition
    from scripts.emotic.d9_full_train_oof_stage1 import write_identity
    from scripts.emotic.d9_image_gate_extract import OriginalImages, group_key
    from scripts.emotic.d9_sample_training import image_key
    from scripts.emotic.d9_stack_protocol_train_partition import make_manifest
    from scripts.emotic.run_r1_frozen_cross_view import input_paths

    archive, assignment = reference(protocol)
    native = build_joint_source(input_paths(), 'train')
    require(list(native.classes) == canonical['names'], 'Unexpected label vocabulary')
    groups = np.array([image_key(p) for p in native.sample_ids])
    slots = np.array([assignment[p] for p in groups])
    val_test, rosters, context_counts = {}, {}, {}
    for split in ('train', 'val', 'test'):
        ids, targets = labels(split)
        faces, text = read_frozen(split)
        # Pool every annotated box in the retained images, but score only labelled people.
        images = sorted({group_key(p, split) for p in ids})
        context = OriginalImages(input_paths(), split, np.array([], dtype=str), np.array([], dtype=bool),
                                 False, original_ids=images)
        require(set(ids) <= set(faces) == set(context.sample_ids), 'Wrong image context or scoring roster')
        np.testing.assert_array_equal([faces[p] for p in context.sample_ids], context.face_reliable)
        context_counts[split] = dict(boxes=len(faces), scored=len(ids), images=len(images))
        rosters[split] = digest(ids)
        if split == 'train':
            train_text, train_y = text, targets
            roster = Counter(image_key(p) for p in context.sample_ids)
            np.testing.assert_array_equal(ids, native.sample_ids)
            np.testing.assert_array_equal([faces[p] for p in ids], native.face_reliable)
        else:
            np.testing.assert_allclose(text, train_text, atol=1e-5, rtol=0)
            val_test[split] = targets
    require(len(val_test['test']) == 5368, 'Unexpected final Test roster')
    for tag in ORDERS:
        spec = spec_for(protocol, tag, canonical['names'])
        source = relabel(native, spec)
        path = run_dir(spec)
        manifest = make_manifest(source, protocol, 'formal', assignment=assignment)
        manifest['class_order'] = spec
        if tag == 'A':
            for key, task in archive['tasks'].items():
                require(sorted(task['all_score_ids']) == sorted(manifest['tasks'][key]['all_score_ids']),
                        'Alphabetic roster differs from historical training')
        write_identity(path / 'folds.json', manifest)
        _, loaded, selected = load_partition(path / 'folds.json', 'formal', source)
        require(loaded == assignment, 'Different fold assignment after native loader')
        stages, folds = [], []
        for task, rows in zip(spec['tasks'], selected):
            stage, checks = audit_task(task, rows, source, train_y, groups, val_test, roster, slots,
                                       assignment, manifest)
            stages.append(stage)
            folds.extend(checks)
        for split in val_test:
            require(stages[-1][split] == len(val_test[split]), 'Final roster changed')
        write_identity(path / 'audit.json', dict(status='PASS', fold_checks=len(folds), folds=folds,
                       spec=spec, stages=stages, rosters=rosters, context=context_counts, train_images=len(assignment),
                       train_people=len(groups), val_people=len(val_test['val']), test_people=len(val_test['test']),
                       folds_sha256=sha(path / 'folds.json'), archive_sha256=SOURCE_SHA[protocol],
                       numpy=np.__version__, text_sha256=hashlib.sha256(train_text.tobytes()).hexdigest()))
        locked(spec)
        print(protocol, tag, [s['train'] for s in stages], 'folds', len(folds), flush=True)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def summarize():
    from multi_lane.track_a.runner import CLASS_ORDER
    from multi_lane.track_a.r1_crossvit_experiment import write
    rows, detail, jobs, orders = [], [], [], {}
    for protocol in SIZES:
        for tag in ORDERS:
            spec = spec_for(protocol, tag, CLASS_ORDER)
            directory, _ = locked(spec)
            record = json.loads((directory / 'audit.json').read_text())
            if not orders:
                rosters = record['rosters']
            require(rosters == record['rosters'], 'Different split roster')
            require(orders.setdefault(tag, spec['names']) == spec['names'], 'Order varies by schedule')
            for stage in record['stages']:
                row = {k: stage[k] for k in ('task', 'train', 'images', 'context_only', 'valid', 'reliable',
                                              'val', 'test', 'updates_per_epoch', 'full_updates')}
                rows.append(dict(protocol=protocol, order=tag, **row, classes=' | '.join(stage['classes']),
                                 positives=' | '.join(map(str, stage['positives']))))
            for fold in record['folds']:
                row = {k: fold[k] for k in ('task', 'outer', 'inner', 'train_images', 'held_images', 'reliable')}
                row['classes'] = ' | '.join(spec['tasks'][fold['task']-1]['classes'])
                for part in ('train', 'face', 'held', 'nested_fit', 'calibration'):
                    row.update({part + '_' + k: v for k, v in fold[part].items()})
                detail.append(dict(protocol=protocol, order=tag, **row))
            if tag != 'A':
                jobs.append(dict(protocol=protocol, order=tag, order_seed=ORDERS[tag], train_seed=1,
                                 folds_sha256=record['folds_sha256'], order_sha256=spec['order_sha256'],
                                 stages=len(record['stages']), visual_runs=8,
                                 visual_updates=sum(s['full_updates'] for s in record['stages']) * 8))
    require(len({tuple(names) for names in orders.values()}) == 3, 'Repeated orders')
    write_csv(ROOT / 'stages.csv', rows)
    write_csv(ROOT / 'folds.csv', detail)
    write(ROOT / 'orders.json', orders)
    write(ROOT / 'pending.json', dict(status='NOT_SUBMITTED', jobs=jobs))
    print('Verified', len(rows), 'stages and', len(detail), 'outer-fold checks. No jobs submitted.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol', choices=SIZES)
    args = ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        ap.error('Set CUDA_VISIBLE_DEVICES="" for the CPU-only audit')
    if args.protocol:
        audit(args.protocol)
    else:
        for protocol in SIZES:
            subprocess.run([sys.executable, '-u', '-m', 'scripts.emotic.d9_order_audit',
                            '--protocol', protocol], check=True)
        summarize()


if __name__ == '__main__':
    main()
