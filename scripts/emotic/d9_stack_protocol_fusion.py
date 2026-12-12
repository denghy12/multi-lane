"""Fit the sevenfold B gate, then score cumulative EMOTIC tasks without refitting."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES
from scripts.emotic import d9_cls_anchored_gate_eval as anchor
from scripts.emotic import d9_oof_shrink_eval as ev
from scripts.emotic import d9_oof_shrink_model as gate
from scripts.emotic import d9_stack_protocol_io as io
from scripts.emotic.d9_full_train_oof_fit import blank_capture, capture_rows, prepare_for_model
from scripts.emotic.d9_pca_width_fit import shared_pca
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


def fit(out, protocol, task):
    full, heads = io.load_capture(out, protocol, 'train', task)
    model = gate.build(*heads, 1.)
    ref = model.prepare(full)
    center, basis, _ = shared_pca(ref)
    model.pca_center.copy_(center)
    model.pca_basis.copy_(basis[:, :model.pca_basis.shape[1]])
    ready = blank_capture(ref)
    seen = np.zeros(len(full.image_ids), dtype=int)
    sources = [full.identity['capture_sha256']]
    for f in range(7):
        stage, native = io.load_capture(out, protocol, 'train', task, f)
        sources.append(stage.identity['capture_sha256'])
        p = prepare_for_model(stage, model, native)
        ids = np.flatnonzero(np.isin(full.image_ids, stage.image_ids))
        own, people, rows = capture_rows(full, stage, ids)
        if len(ids) != len(stage.image_ids) or len(people) != len(stage.sample_ids):
            raise ValueError('Unexpected extra held-out rows')
        ready.image_means[ids] = p.image_means[own]
        ready.aligned[people] = p.aligned[rows]
        ready.reference[people] = p.reference[rows]
        seen[ids] += 1
    if not np.all(seen == 1):
        raise ValueError('Every original must have exactly one held-out source')
    dest, meta = ev.fit_paths(out, task)
    if meta.exists():
        recorded = io.read(meta)
        if recorded['sources'] != sources:
            raise ValueError('Training inputs changed')
        io.require_digest(dest, recorded['weights_sha256'])
        return
    if (out/'validation_seal.json').exists():
        raise ValueError('Cannot refit after sealing')
    history = gate.train_prepared(ready, model, full.targets, 5 if out.name == 'smoke' else 100)
    with torch.no_grad():
        _, raw = model.forward_prepared(ready)
        means = anchor.training_mean_gates(anchor.face_patterns(full), raw)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.tmp')
    torch.save(dict(models={'B': model.state_dict()}, means={'B': means}), tmp)
    tmp.replace(dest)
    write_json(meta, dict(task=task, phase=out.name, sources=sources, history=history,
                          train_images=len(seen), train_people=len(full.sample_ids), weights_sha256=sha256_file(dest)))
    print('fit', task, history['final_bce'], flush=True)


@torch.inference_mode()
def evaluate(out, protocol, split):
    ev.ARMS = ('B',)
    seal = out/'validation_seal.json'
    def identity():
        files = [out/'folds.json', out/'val_metrics.json', Path(__file__), Path(io.__file__)]
        for task in range(len(TASK_SIZES)):
            files.extend(ev.fit_paths(out, task))
            files.append(out/'val_predictions'/f'task{task}.npz')
        return {str(p): sha256_file(p) for p in files}
    if split == 'test' or seal.exists():
        if io.read(seal) != identity():
            raise ValueError('Validation seal mismatch')
        if split == 'val':
            return
    scores, weights, stages = {}, {}, []
    for t, size in enumerate(TASK_SIZES):
        stage, heads = io.load_capture(out, protocol, split, t)
        if t == 0:
            first = stage
            donors, _, movable = ev.paired_donors(first)
            donors = donors[1:]
            save_npz(out/f'{split}_donors.npz', image_ids=first.image_ids, donor_indices=donors)
        else:
            for field in ('image_ids', 'sample_ids', 'roster_ids', 'targets', 'roster_reliable'):
                np.testing.assert_array_equal(getattr(first, field), getattr(stage, field))
        scores[t], weights[t] = ev.head_predictions(stage, heads, out, t, donors)
        stop = sum(TASK_SIZES[:t+1])
        rows = np.flatnonzero(stage.targets[:, :stop].numpy().any(1))
        images, inv = np.unique(stage.inverse.numpy()[rows], return_inverse=True)
        arrays = {k: np.concatenate([scores[h][k][..., rows, :] for h in range(t+1)], axis=-1)
                  for k in scores[t]}
        current = replace(stage, targets=stage.targets[rows, :stop], inverse=torch.from_numpy(inv),
                          sample_ids=stage.sample_ids[rows], image_ids=stage.image_ids[images],
                          reliable=stage.reliable[rows], score_rows=stage.score_rows[rows])
        classes = list(CLASS_ORDER[:stop])
        metrics, swaps = ev.summarize(current, arrays, classes, slice(stop-size, stop))
        dest = out/f'{split}_predictions'/f'task{t}.npz'
        save_npz(dest, sample_ids=current.sample_ids, image_ids=current.image_ids, targets=current.targets.numpy(),
                 inverse=inv, reliable=current.reliable.numpy(), **arrays)
        stages.append(dict(task=t, classes=classes, people=len(rows), images=len(images), metrics=metrics,
                           swaps=swaps, prediction_sha256=sha256_file(dest)))
        print(split, t, {k: round(v['mAP'], 4) for k,v in metrics.items()}, flush=True)
    agg = {k: dict(final_mAP=v['mAP'], final_image_bce=v['image_bce'],
                   average_mAP=float(np.mean([s['metrics'][k]['mAP'] for s in stages])))
           for k,v in stages[-1]['metrics'].items()}
    write_json(out/f'{split}_metrics.json', dict(protocol=protocol, phase=out.name, split=split, stages=stages,
               aggregate=agg, final_roster_head_weights=weights, movable_final_images=int(movable),
               swap_repeats=len(donors), validation_seal_sha256=sha256_file(seal) if split == 'test' else None))
    if split == 'val':
        write_json(seal, identity())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--phase', choices=['fit', 'val', 'test'], required=True)
    args = parser.parse_args()
    io.checked_manifest(args.out, args.protocol)
    if args.phase == 'fit':
        for task in range(len(TASK_SIZES)):
            fit(args.out, args.protocol, task)
    else:
        evaluate(args.out, args.protocol, args.phase)


if __name__ == '__main__':
    main()
