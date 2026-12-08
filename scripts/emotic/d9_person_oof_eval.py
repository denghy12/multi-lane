"""Score per-person and archived B gates on the same cumulative EMOTIC cohorts."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_oof_shrink_eval as old
from scripts.emotic import d9_person_oof_fit as fit
from scripts.emotic import d9_person_oof_model as model_module
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_classwise_gate_audit import replay_metrics
from scripts.emotic.d9_full_train_oof_eval import cohort_metadata
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


OUT = Path('output/d9_person_oof/seed1')
B_ARCHIVE = Path('../multi-lane-main-d9-oof-shrink-gate') / old.ROOT
TASKS = tuple(range(len(TASK_SIZES)))


def same_face_donors(inverse, reliable, sample_ids):
    """A label-free rotation within each original and reliable-face category."""
    groups = defaultdict(list)
    for row, (image, face) in enumerate(zip(inverse, reliable)):
        groups[int(image), bool(face)].append(row)
    donors = np.arange(len(inverse))
    for members in groups.values():
        if len(members) > 1:
            rows = sorted(members, key=lambda row: sample_ids[row])
            donors[rows] = np.roll(rows, -1)
    np.testing.assert_array_equal(np.sort(donors), np.arange(len(inverse)))
    np.testing.assert_array_equal(inverse[donors], inverse)
    np.testing.assert_array_equal(reliable[donors], reliable)
    return donors


def summarize(labels, inverse, scores, mask, classes):
    images, local = np.unique(inverse[mask], return_inverse=True)
    summary = dict(images=len(images), people=int(mask.sum()), metrics={})
    if len(images):
        for name, values in scores.items():
            metric = replay_metrics(values[mask], labels[mask], local)
            metric['class_AP'] = dict(zip(classes, metric['class_AP']))
            summary['metrics'][name] = metric
    return summary


def validation_identity(run, archive, source):
    files = [run / 'val_metrics.json']
    for task in TASKS:
        files.extend(old.fit_paths(run, task))
        files.append(run / 'val_predictions' / f'task{task}.npz')
    modules = [Path(mod.__file__) for mod in (fit, model_module, old, eight)]
    modules.append(Path(__file__))
    return dict(phase=run.name,
                files={str(p.relative_to(run)): sha256_file(p) for p in files},
                code={p.name: sha256_file(p) for p in modules},
                capture_validation_sha256=sha256_file(source / 'validation_seal.json'),
                B_validation_sha256=sha256_file(archive / 'validation_seal.json'))


def b_predictions(archive, record, stage, split, task):
    path = archive / f'{split}_predictions' / f'task{task}.npz'
    require_digest(path, record['prediction_sha256'])
    with np.load(path, allow_pickle=False) as data:
        for name, value in cohort_metadata(stage).items():
            np.testing.assert_array_equal(data[name], value)
        return {key: data[key] for key in ('fixed', 'B')}


@torch.inference_mode()
def evaluate(run, archive, source, split):
    smoke = run.name == 'smoke'
    archived_file = archive / f'{split}_metrics.json'
    b_report = read(archived_file)
    if split == 'val':
        signature = read(archive / 'validation_seal.json')['inputs']['eight/val_metrics.json']
        require_digest(archived_file, signature)
    else:
        require_digest(archive / 'validation_seal.json', b_report['validation_seal_sha256'])
    require_digest(source / f'{split}.npz', b_report['input_sha256'])
    capture_lock = sha256_file(source / 'validation_seal.json')
    block, terminal = eight.read_capture(source, split, TASKS[-1], smoke, capture_lock if split == 'test' else None)
    checkpoint = eight.checkpoint_state(block.identity)
    models = []
    stages = []
    for task in TASKS:
        heads = eight.head_rows(checkpoint, task)
        model = fit.load_model(run.name, task, heads)
        for buf, native in zip((model.head_weights, model.head_biases), heads):
            torch.testing.assert_close(buf, native.double(), rtol=0, atol=0)
        models.append(model.eval())
        native, _ = eight.capture.read_native(split, task)
        _, stage = eight.select_stage(block, native, split, smoke)
        old.matched_rows(terminal, stage)
        record = b_report['stages'][task]
        classes = list(CLASS_ORDER[:int(old.LIMITS[task + 1])])
        if record['task'] != task or classes != record['classes']:
            raise ValueError('Archived class or task order changed')
        scores = b_predictions(archive, record, stage, split, task)
        inverse, reliable = stage.inverse.numpy(), stage.reliable.numpy()
        donors = same_face_donors(inverse, reliable, stage.sample_ids)
        eligible = donors != np.arange(len(donors))
        multi = np.bincount(inverse)[inverse] >= 2
        person, swap, weights = [], [], []
        for head, gate in enumerate(models):
            cur = old.lane(stage, head)
            logits, raw = gate.person_forward(cur)
            old.anchor.checked_gates(raw, len(donors))
            prepared = gate.prepare(cur)
            effective = gate.effective(raw, cur.reliable)
            torch.testing.assert_close(effective.sum(dim=1), torch.ones_like(effective[:, 0]), atol=1e-10, rtol=0)
            if torch.count_nonzero(effective[~cur.reliable, 2]):
                raise ValueError('Unavailable Face has nonzero weight')
            own = gate.person_readout(prepared, raw)
            torch.testing.assert_close(logits, own, rtol=0, atol=1e-9)
            swapped = gate.person_readout(prepared, raw[donors])
            torch.testing.assert_close(swapped[~eligible], logits[~eligible], rtol=0, atol=1e-9)
            person.append(logits.numpy())
            swap.append(swapped.numpy())
            if eligible.any():
                shift = (effective[eligible] - effective[donors[eligible]]).abs().mean((0, 2))
                weights.append(dict(head=head, eligible_paired_weight_abs_difference=shift.tolist()))
        scores.update(person=np.concatenate(person, axis=1), person_swap=np.concatenate(swap, axis=1))
        summary = summarize(stage.targets.numpy(), inverse, scores, np.ones(len(donors), dtype=bool), classes)
        for name in ('B', 'fixed'):
            for key in ('mAP', 'image_bce'):
                np.testing.assert_allclose(summary['metrics'][name][key], record['metrics'][name][key],
                                           rtol=0, atol=1e-9)
        summary.update(task=task, classes=classes,
                       multi_person=summarize(stage.targets.numpy(), inverse, scores, multi, classes),
                       swap_eligible=summarize(stage.targets.numpy(), inverse, scores, eligible, classes),
                       paired_weight_difference_per_head=weights,
                       B_predictions_sha256=record['prediction_sha256'])
        path = run / f'{split}_predictions' / f'task{task}.npz'
        save_npz(path, **cohort_metadata(stage), swap_donor_rows=donors, **scores)
        summary['prediction_sha256'] = sha256_file(path)
        stages.append(summary)
        print(split, task, {k: round(v['mAP'], 4) for k, v in summary['metrics'].items()}, flush=True)
    aggregate = {k: dict(final_mAP=v['mAP'], final_image_bce=v['image_bce'],
                         average_mAP=float(np.mean([stage['metrics'][k]['mAP'] for stage in stages])))
                 for k, v in stages[-1]['metrics'].items()}
    return dict(split=split, phase=run.name, target_scope='cumulative_seen', stages=stages, aggregate=aggregate,
                multi_person_scope='at least two scored targets in this stage and original',
                swap_protocol='Rotate scored targets by stable sample ID inside original and identical face state; '
                              'singleton groups keep own gate. One deterministic matching.',
                capture_sha256=b_report['input_sha256'], source_checkpoint_sha256=block.identity['checkpoint_sha256'],
                B_metrics_sha256=sha256_file(archived_file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'formal'))
    parser.add_argument('split', choices=('val', 'test'))
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    run, source = OUT / args.phase, old.SOURCE / args.phase
    archive = B_ARCHIVE / args.phase / 'eight'
    lock = run / 'validation_seal.json'
    if args.split == 'test' or lock.exists():
        if read(lock) != validation_identity(run, archive, source):
            raise ValueError('Validation seal no longer matches fits, sources or evaluation')
        if args.split == 'val':
            return
    result = evaluate(run, archive, source, args.split)
    if args.split == 'test':
        result['validation_seal_sha256'] = sha256_file(lock)
    write_json(run / f'{args.split}_metrics.json', result)
    if args.split == 'val':
        write_json(lock, validation_identity(run, archive, source))


if __name__ == '__main__':
    main()
