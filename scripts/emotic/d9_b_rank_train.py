"""Build TRAIN-only ranking evidence from unseen originals for the frozen text teacher."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, task_indices
from scripts.emotic import d9_full_train_oof_capture as first
from scripts.emotic import d9_full_train_oof_eight_capture as capture
from scripts.emotic import d9_oof_shrink_fit as source
from scripts.emotic import d9_oof_shrink_model as gate
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_eight import BRANCHES, CLIP
from scripts.emotic.d9_cocoer_targets import _cosines, _features
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_pca_width_fit import shared_pca
from scripts.emotic.d9_prob_channel_policy import _label_logits
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json

TEACHER = Path('../multi-lane-main-d9-cocoer-eight/output/d9_cocoer_eight/seed1/formal')
STEPS = source.STEPS['formal']


def native_fold(task, fold, files, prior_seal):
    """Use heads learned by this fold, including the reference Full head."""
    if task == 0:
        repo, where = source.LEGACY_REPO, source.LEGACY / 'formal'
        paths = first.capture_paths(where, fold, 'train')
        with source.archive_cwd(repo):
            require_digest(where/'validation_seal.json', prior_seal)
            expected = read(where/'validation_seal.json')['files']
            for path in paths:
                require_digest(path, expected[str(path.relative_to(where))])
            stage, heads = first.load_capture(where, fold, 'train')
            return stage, heads, expected[str(paths[0].relative_to(where))]
    where = source.FOLDS / 'formal'
    with source.archive_cwd(source.FOLD_REPO):
        paths = capture.capture_paths(where, fold, 'train', task)
        for path in paths:
            require_digest(path, files[str(path.relative_to(where))])
        stage, heads = capture.load_capture(where, fold, 'train', task)
        return stage, heads, files[str(paths[0].relative_to(where))]


def fit_subfold(prepared, heads, targets, gate_fit, gate_test):
    """Fit the PCA and gate using originals disjoint from every predicted row."""
    a, fit_rows = prepared.subset(torch.from_numpy(gate_fit))
    b, test_rows = prepared.subset(torch.from_numpy(gate_test))
    model = gate.build(*heads, 1.)
    center, basis, _ = shared_pca(a)
    model.pca_center.copy_(center)
    model.pca_basis.copy_(basis[:, :model.pca_basis.shape[1]])
    gate.train_prepared(a, model, targets[fit_rows], STEPS)
    with torch.no_grad():
        return model.forward_prepared(b)[0].numpy(), test_rows.numpy()


def build_task(task, partition, files, roles, teacher_seal, output):
    key = f'fit/task{task}.json'
    require_digest(TEACHER/key, teacher_seal[key])
    report = read(TEACHER/key)
    roles_path = BRANCHES/'train_image_roles.json'
    require_digest(roles_path, report['identity']['roles_sha256'])
    src = partition['tasks'][str(task)]
    originals = set(src['all_image_ids'])
    if not all(roles.get(i) in ('branch', 'fusion') for i in originals):
        raise ValueError(f'Unknown original role in Task {task}')
    # The deployed teacher was calibrated on all role=fusion originals in this task.
    teacher_fit = {i for i in originals if roles[i] == 'fusion'}
    if len(teacher_fit) != report['selector_images'] or report['identity']['smoke']:
        raise ValueError('Teacher calibration roster differs from the original fit')
    expected_people = {p for p in src['all_score_ids'] if group_key(p, 'train') not in teacher_fit}
    if len(src['all_score_ids']) - len(expected_people) != report['teacher']['people']:
        raise ValueError('Teacher calibration person count disagrees with the signed original roles')
    records, audits = [], []
    for entry in partition['folds']:
        outer = entry['fold']
        stage, heads, digest = native_fold(task, outer, files, partition['prior_task0_seal_sha256'])
        held_ids = entry['task_holdouts'][str(task)]['holdout_images']
        image_ids = stage.image_ids
        held = np.flatnonzero(np.isin(image_ids, held_ids))
        if sorted(image_ids[held].tolist()) != sorted(held_ids):
            raise ValueError('Missing stage-one held-out originals')
        # Assign originals before taking the teacher-disjoint scoring subset.
        rng = np.random.default_rng(np.random.SeedSequence([1, task, outer]))
        inner = np.full(len(image_ids), -1, dtype=int)
        inner[rng.permutation(held)] = np.arange(len(held)) % 2
        eligible = np.isin(image_ids, list(originals - teacher_fit))
        prepared = gate.build(*heads, 1.).prepare(stage)
        for sub in range(2):
            fit, predicted = inner == 1 - sub, (inner == sub) & eligible
            if not fit.any() or not predicted.any() or np.any(fit & predicted):
                raise ValueError('Empty or overlapping PCA/gate TRAIN and prediction cohorts')
            z, rows = fit_subfold(prepared, heads, stage.targets, fit, predicted)
            ids = stage.sample_ids[rows]
            y = stage.targets[rows].numpy()
            images = image_ids[stage.inverse.numpy()[rows]]
            folds = np.full(len(z), 2 * outer + sub)
            records.append((ids, images, folds, z, y, stage.reliable[rows].numpy()))
            audits.append(dict(fold=2*outer+sub, stage1_fold=outer, gate_subfold=sub,
                               capture_sha256=digest,
                               gate_fit_images=int(fit.sum()), gate_fit_people=int(fit[stage.inverse.numpy()].sum()),
                               predicted_images=int(predicted.sum()), predicted_people=len(z),
                               positives=y.sum(axis=0).astype(int).tolist(),
                               negatives=(len(y)-y.sum(axis=0)).astype(int).tolist()))
        print(f'Task {task} stage-one fold {outer} scored', flush=True)
    ids, images, folds, z, y, faces = (np.concatenate(c) for c in zip(*records))
    if (len(ids) != len(expected_people) or set(ids) != expected_people
            or set(images) != originals - teacher_fit or not np.isfinite(z).all()):
        raise ValueError('Incomplete or overlapping TRAIN evidence')
    ix = np.argsort(ids, kind='stable')
    ids, images, folds, z, y, faces = (a[ix] for a in (ids, images, folds, z, y, faces))
    np.testing.assert_array_equal(images, [group_key(person, 'train') for person in ids])
    cos, faces = _cosines(CLIP, 'train', ids, faces, task)
    if report['train_clip_sha256'] != read(CLIP/'train_clip.json')['sha256']:
        raise ValueError('Frozen teacher fit used different TRAIN cosines')
    teacher = report['teacher']
    q = expit(_label_logits(teacher['models'], _features(cos, faces, np.asarray(teacher['face_fill']))))
    if q.shape != y.shape or z.shape != y.shape or not np.isfinite(q).all():
        raise ValueError('Invalid or misaligned probabilities')
    path = output/f'task{task}.npz'
    save_npz(path, ids=ids, images=images, folds=folds, outer_folds=folds//2, gate_subfolds=folds%2,
             logits=z, teacher=q, targets=y)
    return dict(task=task, classes=[CLASS_ORDER[i] for i in task_indices(task)], sha256=sha256_file(path),
                images=len(set(images)), people=len(ids), excluded_teacher_images=len(teacher_fit),
                excluded_teacher_people=teacher['people'], teacher_fit_sha256=teacher_seal[key],
                roles_sha256=report['identity']['roles_sha256'], clip_sha256=report['train_clip_sha256'],
                folds=audits)


def run(output, seed):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    master = source.FOLD_REPO/source.FOLDS/'formal'
    seal = read(master/'validation_seal.json')
    require_digest(master/'folds.json', seal['files']['folds.json'])
    partition = capture.check_manifest(master, 'formal')
    roles = read(BRANCHES/'train_image_roles.json')
    teacher_seal = read(TEACHER/'validation_seal.json')
    provenance = dict(seed=seed, stage1_seed=1, gate_seed=seed, inner_split_seed=1,
                      protocol='b5c3', split='train', gate_steps=STEPS,
                      gate='B two-fold refits inside each stage-one excluded fold; PCA fit on same gate training originals',
                      teacher='exact deployed teacher, all its calibration originals excluded from scoring',
                      cohort='current-head training cohort with at least one current label',
                      code_sha256=sha256_file(Path(__file__)),
                      partition_sha256=sha256_file(master/'folds.json'),
                      source_seal_sha256=sha256_file(master/'validation_seal.json'),
                      teacher_seal_sha256=sha256_file(TEACHER/'validation_seal.json'), tasks=[])
    for task in range(len(TASK_SIZES)):
        row = build_task(task, partition, seal['files'], roles, teacher_seal, output)
        provenance['tasks'].append(row)
        print(f"Task {task} complete: {row['images']} images, {row['people']} people", flush=True)
    write_json(output/'provenance.json', provenance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, choices=(1,), default=1)
    args = parser.parse_args()
    run(args.output, args.seed)
