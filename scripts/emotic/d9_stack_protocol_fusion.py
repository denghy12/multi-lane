"""Fit one OOF gate per native head, then compare routing on original and matched TRAIN weights."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, task_indices
from scripts.emotic import d9_cls_anchored_gate_eval as anchor
from scripts.emotic import d9_cls_anchored_gate_model as gate
from scripts.emotic import d9_cocoer_eight_metrics as scoring
from scripts.emotic import d9_pca_width_fit as shared
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight_update import affine_logits
from scripts.emotic.d9_cocoer_full_gate import archive_predictions, verify_seal
from scripts.emotic.d9_full_train_oof_fit import blank_capture, capture_rows, prepare_for_model
from scripts.emotic.d9_stack_protocol import SCHEDULES
from scripts.emotic import d9_stack_protocol_io as io
from scripts.emotic.evaluate_d9_relation import write_json


METHODS = ('gate_on', 'mean_on')
COMPARISON = {'gate_on_minus_mean_on': {'gate_on': 1., 'mean_on': -1.}}


def assemble_training(out, protocol, task, full, fixed, reference):
    """Put each never-seen original back at its canonical TRAIN position exactly once."""
    manifest = read(out/'folds.json')
    canonical = manifest['tasks'][str(task)]
    if (set(full.image_ids.tolist()) != set(canonical['all_image_ids'])
            or set(full.sample_ids.tolist()) != set(canonical['all_score_ids'])):
        raise ValueError('Full TRAIN capture differs from the authorized native cohort')
    filled = np.zeros(len(full.image_ids), dtype=bool)
    oof = blank_capture(reference)
    for fold in range(5):
        part, native = io.load_capture(out, protocol, 'train', task, fold=fold)
        held = manifest['folds'][fold]['task_holdouts'][str(task)]
        if (set(part.image_ids.tolist()) != set(held['holdout_images'])
                or set(part.sample_ids.tolist()) != set(held['holdout_score_ids'])):
            raise ValueError(f'Fold {fold} contains examples outside its native holdout')
        images = np.flatnonzero(np.isin(full.image_ids, part.image_ids))
        if (not len(images) or len(images) != len(part.image_ids) or filled[images].any()
                or len(np.unique(part.image_ids)) != len(images)):
            raise ValueError(f'Unexpected holdout for {protocol} task {task} fold {fold}')
        own, people, part_people = capture_rows(full, part, images)
        prepared = prepare_for_model(part, fixed, native)
        torch.testing.assert_close(oof.face_fraction[images], prepared.face_fraction[own], rtol=0, atol=0)
        oof.image_means[images] = prepared.image_means[own]
        oof.aligned[people] = prepared.aligned[part_people]
        oof.reference[people] = prepared.reference[part_people]
        filled[images] = True
        del part, prepared
    if not filled.all():
        raise ValueError('Incomplete coverage of canonical TRAIN originals')
    return oof


def fit_one(out, protocol, task, steps):
    path = out/'fusion'/f'task{task}.pt'
    meta = path.with_suffix('.json')
    columns = list(task_indices(task))
    inputs = [io.capture_path(out, 'train', task, fold).with_suffix('.json') for fold in (None, *range(5))]
    config = dict(protocol=protocol, task=task, columns=columns, steps=steps, width=gate.PCA_DIM,
                  partition_sha256=sha256_file(out/'folds.json'),
                  capture_metadata_sha256={str(p.relative_to(out)): sha256_file(p) for p in inputs})
    if meta.exists():
        record = read(meta)
        if record['config'] != config:
            raise ValueError(f'Incompatible saved gate: {path}')
        require_digest(path, record['sha256'])
        return
    if (out/'validation_seal.json').exists():
        raise ValueError('Cannot fit a gate after Validation is sealed')
    full, native = io.load_capture(out, protocol, 'train', task)
    if full.targets.shape != (len(full.score_rows), len(columns)):
        raise ValueError(f'Incorrect TRAIN columns or roster for task {task}')
    fixed = gate.AnchorGate('fixed', *native).eval()
    reference = fixed.prepare(full)
    center, basis, _ = shared.shared_pca(reference)
    oof = assemble_training(out, protocol, task, full, fixed, reference)
    del reference
    model = shared.initialize(gate.PCA_DIM, *native, center, basis)
    report = shared.train_gate(model, oof, full, task, steps)
    with torch.no_grad():
        _, weights = model.forward_prepared(oof)
        anchor.checked_gates(weights, len(full.image_ids))
        means = anchor.training_mean_gates(anchor.face_patterns(full), weights)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(model=model.state_dict(), means=means), temp)
    temp.replace(path)
    write_json(meta, dict(config=config, sha256=sha256_file(path), people=len(full.sample_ids),
                          images=len(full.image_ids), training=report))
    print(f'Fitted {protocol} task {task} from {len(full.image_ids)} OOF originals', flush=True)


@torch.inference_mode()
def predict_one(out, protocol, split, task):
    stage, native = io.load_capture(out, protocol, split, task)
    path = out/'fusion'/f'task{task}.pt'
    record = read(path.with_suffix('.json'))
    require_digest(path, record['sha256'])
    columns = list(task_indices(task))
    config = record['config']
    if (config['task'] != task or config['protocol'] != protocol or config['columns'] != columns
            or config['partition_sha256'] != sha256_file(out/'folds.json')):
        raise ValueError(f'Incompatible gate or label order at task {task}')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    model = shared.WidthGate(gate.PCA_DIM, *native).eval()
    for name, head in zip(('head_weights', 'head_biases'), native):
        torch.testing.assert_close(payload['model'][name], head.double(), rtol=0, atol=0)
    model.load_state_dict(payload['model'])
    # Both routes see everybody on each original before attaching held-out annotations.
    all_people = SimpleNamespace(cls=stage.cls, image_ids=stage.image_ids,
                                 roster_inverse=stage.roster_inverse, inverse=stage.roster_inverse,
                                 roster_reliable=stage.roster_reliable, score_rows=torch.arange(len(stage.roster_ids)))
    prepared = model.prepare(all_people)
    weights = model.forward_prepared(prepared)[1]
    face = np.asarray(stage.roster_reliable, dtype=bool)
    q = io.teacher_probabilities(out, protocol, split, task, stage.roster_ids, face)
    means, pattern_usage = anchor.pooled_train_gates(anchor.face_patterns(stage), payload['means'])
    head = dict(roster_ids=stage.roster_ids, image_ids=stage.image_ids[np.asarray(stage.roster_inverse)],
                teacher_prob=q)
    for name, choice in zip(METHODS, (weights, means)):
        choice = choice[prepared.score_inverse].clone()
        choice[~prepared.score_reliable, 2] = 0.
        choice /= choice.sum(dim=1, keepdim=True)
        _, head[name] = affine_logits(prepared.aligned, choice, native[0][0], native[1][0], q, face,
                                       inside_lr=.001)
    rows = np.asarray(stage.score_rows, dtype=np.int64)
    np.testing.assert_array_equal(stage.roster_ids[rows], stage.sample_ids)
    if len(np.unique(rows)) != len(rows) or stage.targets.shape != (len(rows), 26):
        raise ValueError('Expected the complete, native 26-class evaluation cohort')
    head['row_ids'] = np.full(len(stage.roster_ids), -1, dtype=np.int64)
    head['row_ids'][rows] = np.arange(len(rows))
    head['targets26'] = np.zeros((len(stage.roster_ids), 26), dtype=np.uint8)
    head['targets26'][rows] = stage.targets.numpy()
    return head, pattern_usage


def evaluate(out, protocol, split, tasks, smoke):
    root = out
    signed = {str(p.relative_to(out)): sha256_file(p) for i in tasks
              for p in (out/'fusion'/f'task{i}.pt', out/'fusion'/f'task{i}.json', io.teacher_path(out, i))}
    config = dict(protocol=protocol, sizes=list(TASK_SIZES), classes=list(CLASS_ORDER),
                  smoke=smoke, steps=5 if smoke else 100, seed=1, inside_lr=.001, pseudo_threshold=.3,
                  fold_manifest_sha256=sha256_file(out/'folds.json'), gate_files=signed,
                  code_sha256={Path(m.__file__).name: sha256_file(Path(m.__file__)) for m in (io, scoring)},
                  script_sha256=sha256_file(Path(__file__)))
    seal = None
    if split == 'test' or (root/'validation_seal.json').exists():
        seal = verify_seal(root, config)
        if split == 'val':
            return
    heads, details = [], []
    for task in tasks:
        head, usage = predict_one(out, protocol, split, task)
        heads.append(head)
        details.append(usage)
    result = scoring.summarize(heads, draws=10 if smoke else 400, methods=METHODS,
                               contrasts=COMPARISON, with_teacher=False)
    pred = root/f'{split}_predictions.npz'
    archive_predictions(pred, heads, methods=METHODS)
    summary = root/f'{split}_summary.json'
    result.update(config=config, split=split, validation_seal_sha256=seal,
                  prediction_sha256=sha256_file(pred), train_mean_pattern_usage=details)
    write_json(summary, result)
    if split == 'val':
        write_json(root/'validation_seal.json', dict(config=config,
                   files={p.name: sha256_file(p) for p in (pred, summary)}))
    print(split, result['aggregate'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'val', 'test'))
    parser.add_argument('--protocol', required=True, choices=SCHEDULES)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if tuple(TASK_SIZES) != tuple(SCHEDULES[args.protocol]) or sum(TASK_SIZES) != 26:
        raise ValueError('Launch fusion through d9_stack_protocol to apply the native task partition')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    manifest = io.checked_manifest(args.out, args.protocol)
    if args.smoke != (manifest['mode'] == 'smoke') or (args.smoke and args.action == 'test'):
        raise ValueError('Mode and protocol manifest must match; smoke evaluates Validation only')
    tasks = range(len(TASK_SIZES))
    if args.action == 'fit':
        for task in tasks:
            fit_one(args.out, args.protocol, task, 5 if args.smoke else 100)
    else:
        evaluate(args.out, args.protocol, args.action, tasks, args.smoke)


if __name__ == '__main__':
    main()
