"""Fit a person-conditioned gate on B's held-out-fold per-person TRAIN features."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_full_train_oof_capture as legacy_capture
from scripts.emotic import d9_oof_shrink_fit as prior
from scripts.emotic import d9_person_oof_model as person
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json


OUT = Path('output/d9_person_oof/seed1')
B_ROOT = Path('../multi-lane-main-d9-oof-shrink-gate') / prior.OUT


def fold_person_features(phase, task, stage):
    """Extract native (pre-projection) scored CLS by canonical ID from each person's own holdout."""
    archive = prior.FOLD_REPO / prior.FOLDS / phase
    partition = read(archive / 'folds.json')
    captures = archive if task else prior.LEGACY_REPO / prior.LEGACY / phase
    signed = read(captures / 'validation_seal.json')['files']
    owners = stage.inverse.numpy()
    assigned = np.zeros(len(owners), dtype=bool)
    raw = torch.empty((len(owners), 3, 512), dtype=torch.float32)
    for entry in partition['folds']:
        fold = entry['fold']
        holdout = entry['task_holdouts'][str(task)]['holdout_images']
        selected = np.flatnonzero(np.isin(stage.image_ids, holdout)[owners])
        if assigned[selected].any():
            raise ValueError(f'Fold {fold} selected a previously assigned person')
        if task:
            path, _ = prior.fold_capture.capture_paths(captures, fold, 'train', task)
        else:
            path, _ = legacy_capture.capture_paths(captures, fold, 'train')
        require_digest(path, signed[str(path.relative_to(captures))])
        with np.load(path, allow_pickle=False) as source:
            names = source['roster_ids']
            lookup = {name: i for i, name in enumerate(names)}
            rows = np.asarray([lookup[name] for name in stage.sample_ids[selected]], dtype=np.int64)
            np.testing.assert_array_equal(np.repeat(source['image_ids'], source['counts'])[rows],
                                          stage.image_ids[owners[selected]])
            np.testing.assert_array_equal(source['roster_reliable'][rows], stage.reliable.numpy()[selected])
            raw[selected] = torch.from_numpy(source['cls'][rows])
        assigned[selected] = True
    if not assigned.all() or not torch.isfinite(raw).all():
        raise ValueError('Missing or nonfinite held-out native CLS')
    return raw


def fit_paths(phase, task):
    return prior.fold_fit.fit_paths(OUT / phase, task)


def load_model(phase, task, heads):
    path, meta = fit_paths(phase, task)
    info = read(meta)
    if info['task'] != task or info['phase'] != phase:
        raise ValueError(f'Task {task} person gate has inconsistent provenance')
    require_digest(path, info['weights_sha256'])
    model = person.build(*heads)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
    for fitted, original in zip((model.head_weights, model.head_biases), heads):
        torch.testing.assert_close(fitted, original.double(), rtol=0., atol=0.)
    return model.eval()


def fit(phase, task):
    stage, heads, assembled, b_identity = prior.load_train(phase, task)
    prepared = assembled.pop('oof')
    del assembled
    b_weights, b_meta = prior.fold_fit.fit_paths(B_ROOT / phase, task)
    original = read(b_meta)
    if original['identity'] != b_identity or original['task'] != task or original['phase'] != phase:
        raise ValueError('Archived B fit and current TRAIN source or protocol differ')
    require_digest(b_weights, original['weights_sha256'])
    identity = dict(source=b_identity, b_weights_sha256=original['weights_sha256'],
                    fit_code_sha256=sha256_file(Path(__file__)),
                    model_code_sha256=sha256_file(Path(person.__file__)))
    dest, meta = fit_paths(phase, task)
    if meta.exists():
        if read(meta)['identity'] != identity:
            raise ValueError(f'Task {task} person gate was fitted under a different identity')
        load_model(phase, task, heads)
        print(f'Task {task} existing {phase} fit verified', flush=True)
        return
    if (OUT / phase / 'validation_seal.json').exists():
        raise ValueError('Cannot change person gate weights after the Validation lock')
    raw = fold_person_features(phase, task, stage)
    archived = torch.load(b_weights, map_location='cpu', weights_only=True)['models']['B']
    model = person.build(*heads)
    for attr in ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights', 'log_prior'):
        torch.testing.assert_close(getattr(model, attr), archived[attr], rtol=0., atol=0.)
    for attr in ('pca_center', 'pca_basis'):
        getattr(model, attr).copy_(archived[attr])
    history = person.fit_gate(model, prepared, raw, stage.targets, prior.STEPS[phase])
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(model=model.state_dict()), temp)
    temp.replace(dest)
    write_json(meta, dict(phase=phase, task=task, identity=identity,
                          train_images=len(stage.image_ids), train_people=len(stage.sample_ids),
                          weights_sha256=sha256_file(dest), history=history))
    print(f'Task {task} {phase}: {len(raw)} OOF scored people, {len(stage.image_ids)} originals, '
          f'{history["steps"]} updates, TRAIN image BCE {history["final_bce"]:.6f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=tuple(prior.STEPS))
    parser.add_argument('task', type=int, choices=prior.fold_fit.TASKS)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    fit(args.phase, args.task)
