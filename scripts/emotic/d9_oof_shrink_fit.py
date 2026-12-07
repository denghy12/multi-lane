"""Fit four matched Full-reference gates on signed five-fold TRAIN features."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path

import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as anchor
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_full_train_oof_eight_capture as fold_capture
from scripts.emotic import d9_full_train_oof_eight_fit as fold_fit
from scripts.emotic import d9_full_train_oof_fit as task0_fit
from scripts.emotic import d9_oof_shrink_model as gate
from scripts.emotic import d9_pca_width_fit as pca
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.evaluate_d9_relation import write_json


OUT = Path('output/d9_oof_shrink/seed1')
FOLD_REPO = Path('../multi-lane-main-d9-full-train-oof-eight')
LEGACY_REPO = Path('../multi-lane-main-d9-full-train-oof-cls')
FOLDS = Path('output/d9_full_train_oof_eight/seed1')
LEGACY = Path('output/d9_full_train_oof_cls/seed1')
SOURCE = Path('../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1')
ANCHOR = Path('../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1')
STEPS = task0_fit.STEPS


@contextmanager
def archive_cwd(repo):
    # The original capture metadata records relative checkpoint paths in this worktree.
    current = Path.cwd()
    try:
        os.chdir(repo)
        yield
    finally:
        os.chdir(current)


def load_train(phase, task):
    archive = FOLD_REPO / FOLDS / phase
    seal_path = archive / 'validation_seal.json'
    seal = read(seal_path)
    require_digest(archive / 'folds.json', seal['files']['folds.json'])
    partition = fold_capture.check_manifest(archive, phase)
    if seal['mode'] != phase or any(seal[key] != partition[key] for key in fold_capture.SEALS):
        raise ValueError('Sealed TRAIN source or phase differs from the archived partition')
    _, train_sha = fold_fit.train_identity(SOURCE / phase, ANCHOR / phase, task, partition)
    smoke = phase == 'smoke'
    if task == 0:
        legacy = LEGACY_REPO / LEGACY / phase
        fold_fit.legacy_task0_artifacts(legacy, partition, phase, train_sha)
        stage = anchor.read_stage(ANCHOR / phase, 'train', smoke)
        heads = anchor.load_heads(stage)
        with archive_cwd(LEGACY_REPO):
            local = LEGACY / phase
            assembled = task0_fit.collect_train(local, stage, gate.build(*heads, 1.), read(local / 'folds.json'))
    else:
        for fold in range(partition['n_folds']):
            for path in fold_capture.capture_paths(archive, fold, 'train', task):
                require_digest(path, seal['files'][str(path.relative_to(archive))])
        block, stage = eight.read_capture(SOURCE / phase, 'train', task, smoke)
        heads = eight.head_rows(eight.checkpoint_state(block.identity), task)
        with archive_cwd(FOLD_REPO):
            assembled = fold_fit.assemble_train(FOLDS / phase, task, stage, gate.build(*heads, 1.), partition)
    roster = partition['tasks'][str(task)]
    if (stage.image_ids.tolist() != roster['all_image_ids']
            or stage.sample_ids.tolist() != roster['all_score_ids']):
        raise ValueError('Assembled TRAIN roster differs from the signed source')
    identity = dict(phase=phase, task=task, fold_seal_sha256=sha256_file(seal_path),
                    train_sha256=train_sha, steps=STEPS[phase],
                    arms={name: list(settings) for name, settings in gate.ARMS.items()},
                    fit_code_sha256=sha256_file(Path(__file__)), model_code_sha256=sha256_file(Path(gate.__file__)))
    return stage, heads, assembled, identity


def fit(phase, task):
    out = OUT / phase
    destination = out / 'fit' / f'task{task}.pt'
    sidecar = destination.with_suffix('.json')
    stage, heads, assembled, identity = load_train(phase, task)
    if sidecar.exists():
        previous = read(sidecar)
        if previous['identity'] != identity:
            raise ValueError('Saved task fit used different training inputs or code')
        require_digest(destination, previous['weights_sha256'])
        print(f'Task {task} verified existing {phase} fit', flush=True)
        return
    if (out / 'validation_seal.json').exists():
        raise ValueError('Cannot change gates after final Validation is sealed')
    center, basis, _ = pca.shared_pca(assembled.pop('full_seen'))
    patterns = anchor.face_patterns(stage)
    states, means, histories = {}, {}, {}
    for arm, (source, alpha) in gate.ARMS.items():
        prepared = assembled[source]
        model = gate.build(*heads, alpha)
        model.pca_center.copy_(center)
        model.pca_basis.copy_(basis[:, :model.pca_basis.shape[1]])
        with torch.no_grad():
            initial, _ = model.forward_prepared(prepared)
            torch.testing.assert_close(initial, prepared.reference, rtol=0, atol=1e-9)
        histories[arm] = gate.train_prepared(prepared, model, stage.targets, STEPS[phase])
        states[arm] = model.state_dict()
        with torch.no_grad():
            raw, _ = model._gate(model._input(prepared), len(patterns))
            anchor.checked_gates(raw, len(patterns))
            means[arm] = anchor.training_mean_gates(patterns, raw)
        print(f'Task {task} arm {arm}: {source}, alpha {alpha}, {len(patterns)} images', flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(models=states, means=means), temp)
    temp.replace(destination)
    write_json(sidecar, dict(task=task, phase=phase, identity=identity, weights_sha256=sha256_file(destination),
                             histories=histories, train_images=len(stage.image_ids), train_people=len(stage.sample_ids)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=tuple(STEPS))
    parser.add_argument('task', type=int, choices=fold_fit.TASKS)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    fit(args.phase, args.task)
