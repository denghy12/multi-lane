"""Capture no-CVA native Task CLS, their heads and complete per-original person rosters."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import set_seed, TASK_SIZES
from scripts.emotic import d9_cls_gate_eight_capture as official
from scripts.emotic import d9_cls_gate_eight_eval as signed
from scripts.emotic import d9_full_train_oof_eight_capture as old
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_channel_capture import BATCH, CLS_WIDTH
from scripts.emotic.d9_image_gate_extract import group_key, OriginalImages
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json
from scripts.emotic.run_d9_relation_training import make_model, read_state, restore
from scripts.emotic.run_r1_frozen_cross_view import input_paths


OWNERS = ('deploy', *(f'fold{i}' for i in range(5)))
LAST = len(TASK_SIZES) - 1
REFERENCE = Path('../multi-lane-main-d9-full-train-oof-eight/output/d9_full_train_oof_eight/seed1')


def capture_paths(out, owner, split, task=None):
    if owner not in OWNERS or split not in ('train', 'val', 'test'):
        raise ValueError('Unknown branch owner or split')
    root = Path(out) / 'capture' / owner
    if split == 'train':
        if task not in range(LAST + 1):
            raise ValueError('TRAIN requires a task index 0 through 7')
        path = root / split / f'task{task}.npz'
    else:
        if owner != 'deploy' or task not in (None, LAST):
            raise ValueError('Validation and Test use the final deployment checkpoint')
        path = root / f'{split}.npz'
    return path, path.with_suffix('.json')


def source_identity(out, owner, split, task, mode):
    branches = out / 'branches' / owner
    manifest = old.check_manifest(out, mode)
    old_folds = REFERENCE / mode / 'folds.json'
    fold_sha = sha256_file(old_folds)
    require_digest(old_folds, read(old_folds.parent / 'validation_seal.json')['files']['folds.json'])
    require_digest(out / 'folds.json', fold_sha)
    config_path = branches / 'config.json'
    config = read(config_path)
    fold = 'deploy' if owner == 'deploy' else int(owner[4:])
    if (config['fold'] != fold or config['folds_sha256'] != fold_sha
            or not config['branches_only'] or config['seed'] != manifest['seed']
            or config['smoke'] != (mode == 'smoke') or set(config['learned_views']) != {'person', 'face'}
            or set(config['branches']) != set(VIEWS)
            or any(config['branches'][v]['r1_kind'] != 'native' for v in VIEWS)
            or config['mode'] != ('sample_full' if owner == 'deploy' else 'sample_holdout')):
        raise ValueError('Checkpoint owner, folds, training settings or native branch identity changed')
    if owner != 'deploy':
        old.check_training_roles(branches, manifest, fold, task)
    else:
        roles = read(branches / 'train_image_roles.json')
        if any(roles.get(img) not in ('both', 'branch') for img in manifest['all_image_ids']):
            raise ValueError('Deployment training excludes an original from the signed roster')
    checkpoint = f'compact_checkpoints/task{task}.pth'
    reference = Path(config['reused_full_root']) / checkpoint
    require_digest(reference, config['full_sources_sha256'][str(task)])
    sources = {k: sha256_file(branches / k) for k in (
        'config.json', 'train_image_roles.json', f'cohorts/task{task}.json', checkpoint)}
    identity = dict(owner=owner, mode=mode, split=split, task=task, folds_sha256=fold_sha,
                    branches_path=str(branches), branch_files=sources, full_source_path=str(reference),
                    full_source_sha256=config['full_sources_sha256'][str(task)],
                    code_sha256=sha256_file(Path(__file__)), view_order=list(VIEWS))
    if split == 'test':
        identity['validation_seal_sha256'] = sha256_file(out / 'validation_seal.json')
    return identity, manifest, config


def score_cohort(manifest, owner, split, task):
    # Only person identities, labels and face availability are read from the reference
    # score archive. Neither its model predictions nor pre-existing CLS enter the fit.
    native, reference = official.read_native(split, task)
    ids = native['sample_ids']
    imgs = np.asarray([group_key(person, split) for person in ids])
    if split == 'train':
        scope = manifest['tasks'][str(task)]
        if manifest['mode'] == 'formal':
            np.testing.assert_array_equal(ids, scope['all_score_ids'])
        if owner == 'deploy':
            images, people = scope['all_image_ids'], scope['all_score_ids']
        else:
            held = manifest['folds'][int(owner[4:])]['task_holdouts'][str(task)]
            images, people = held['holdout_images'], held['holdout_score_ids']
        take = np.isin(imgs, images)
        np.testing.assert_array_equal(ids[take], people)
    elif manifest['mode'] == 'smoke':
        take = official.smoke_mask(native, imgs, np.zeros(len(ids), dtype=bool))
    else:
        take = np.ones(len(ids), dtype=bool)
    return {k: native[k][take] for k in ('sample_ids', 'targets', 'reliable')}, reference['native_sha256']


class NativeBranches(torch.nn.Module):
    """The historical CLS collector hooks each head. Supply that head its own view."""
    def __init__(self, branches):
        super().__init__()
        self.branches = branches

    def forward(self, inputs, *, all_seen, sample_branch_only, independent_branches):
        if not sample_branch_only or not independent_branches:
            raise ValueError('Only the independent native branch readout is supported')
        for name in VIEWS:
            self.branches[name].lane_logits(inputs[name], all_seen_lanes=all_seen)


def capture_model(config, identity, task):
    root = Path(identity['branches_path'])
    state = read_state(root / f'compact_checkpoints/task{task}.pth', config, task)
    if state['reused_full_checkpoint_sha256'] != identity['full_source_sha256']:
        raise ValueError('Reuse of historical Full was not certified by stage 1')
    prior = torch.load(identity['full_source_path'], map_location='cpu', weights_only=False)['branches']['full']
    current = state['branches']['full']
    if set(current) != set(prior) or any(not torch.equal(prior[k], current[k]) for k in prior):
        raise ValueError('The purported reused Full branch differs from its historical parameters')
    model = make_model(config)
    restore(model, state, task)
    if any(model.branches[v].r1_kind != 'native' or len(model.branches[v].r1_bank) for v in VIEWS):
        raise ValueError('All three encoders must be native, with no cross-view block')
    return NativeBranches(model.branches).requires_grad_(False).eval()


@torch.inference_mode()
def capture(out, owner, split, task, mode, batch_size, workers):
    path, sidecar = capture_paths(out, owner, split, task)
    identity, manifest, config = source_identity(out, owner, split, task, mode)
    scored, roster_source = score_cohort(manifest, owner, split, task)
    identity.update(roster_source_sha256=roster_source, batch=batch_size, workers=workers)
    if sidecar.exists():
        previous = read(sidecar)
        if previous['identity'] != identity:
            raise ValueError(f'Existing capture provenance changed: {sidecar}')
        require_digest(path, previous['sha256'])
        return
    if split != 'test' and (out / 'validation_seal.json').exists():
        raise ValueError('Cannot introduce new training or validation features after sealing Validation')
    ids, reliable = scored['sample_ids'], scored['reliable']
    data = OriginalImages(input_paths(), split, ids, reliable, False)
    counts = np.asarray([len(rows) for rows in data.rows], dtype=np.int64)
    if data.names != sorted({group_key(p, split) for p in ids}) or data.scored_people != len(ids):
        raise ValueError('The complete original or scored-person roster changed')
    if split == 'train':
        folds = manifest['folds'] if owner == 'deploy' else [manifest['folds'][int(owner[4:])]]
        held = [f['task_holdouts'][str(task)] for f in folds]
        if int(counts.sum()) != sum(h['holdout_full_roster_people'] for h in held):
            raise ValueError('Complete same-original TRAIN person count differs from the signed folds')
        np.testing.assert_array_equal(scored['targets'].sum(0), np.sum([h['holdout_positives'] for h in held], axis=0))
    model = capture_model(config, identity, task)
    all_lanes = split != 'train'
    cols = old.lane_columns(range(task + 1) if all_lanes else (task,))
    weight, bias = (x.numpy() for x in old.fold_heads(model, cols))
    if all_lanes:
        old.check_frozen_heads(Path(identity['branches_path']), weight, bias)
    cls, native = old.capture_pixels(model, data, cols, all_lanes, batch_size, workers)
    roster = np.asarray(data.sample_ids)
    np.testing.assert_array_equal([group_key(p, split) for p in roster], np.repeat(data.names, counts))
    expected = (len(roster), *((len(cols),) if all_lanes else ()), len(VIEWS), CLS_WIDTH)
    if cls.dtype != np.float32 or cls.shape != expected or not np.isfinite(cls).all():
        raise ValueError('Invalid classifier inputs')
    np.testing.assert_allclose(np.linalg.norm(cls, axis=-1), 1., rtol=0, atol=1e-5)
    pos = {person: i for i, person in enumerate(roster)}
    idx = np.asarray([pos[p] for p in ids])
    logits = old.cpu_readout(cls[idx], reliable, weight, bias, cols)
    expected_logits = native[idx]
    expected_logits[~reliable, :, 2] = 0.
    np.testing.assert_allclose(logits, expected_logits, atol=1e-5, rtol=0)
    save_npz(path, image_ids=np.asarray(data.names), counts=counts, roster_ids=roster,
             roster_reliable=np.asarray(data.face_reliable, dtype=bool), cls=cls, **scored,
             branch_logits=logits, head_weight=weight, head_bias=bias)
    write_json(sidecar, dict(identity=identity, sha256=sha256_file(path), classes=[list(c) for c in cols],
                             images=len(data.names), roster_people=len(roster), scored_people=len(ids),
                             max_abs_native_readout_error=float(np.abs(logits - expected_logits).max())))
    print(f'{owner} {split} task{task}: {len(data.names)} images, {len(roster)} roster, {len(ids)} scored', flush=True)


def load_capture(out, owner, split, task=None):
    out = Path(out)
    task = LAST if split != 'train' and task is None else task
    path, sidecar = capture_paths(out, owner, split, task)
    meta = read(sidecar)
    saved = meta['identity']
    identity, manifest, _ = source_identity(out, owner, split, task, saved['mode'])
    official_rows, roster_source = score_cohort(manifest, owner, split, task)
    identity.update(roster_source_sha256=roster_source, batch=saved['batch'], workers=saved['workers'])
    if identity != saved:
        raise ValueError(f'Frozen capture identity differs: {path}')
    require_digest(path, meta['sha256'])
    cols = old.lane_columns((task,) if split == 'train' else range(task + 1))
    with np.load(path, allow_pickle=False) as data:
        for key, expected in official_rows.items():
            np.testing.assert_array_equal(data[key], expected)
        block = signed.Capture(data['cls'], data['roster_reliable'], data['image_ids'], data['roster_ids'],
                               data['counts'], dict(saved, capture_sha256=meta['sha256']))
        selected, stage = signed.select_stage(block, {**official_rows, 'branch_logits': data['branch_logits']},
                                              split, smoke=False)
        weight, bias = data['head_weight'], data['head_bias']
    if (not selected.all() or not np.array_equal(stage.image_ids, block.image_ids)
            or meta['classes'] != [list(c) for c in cols] or len(set(block.roster_ids)) != len(block.cls)
            or block.counts.sum() != len(block.cls) or (block.counts <= 0).any()):
        raise ValueError('Invalid saved original roster, classification heads or scored-person rows')
    np.testing.assert_array_equal([group_key(p, split) for p in block.roster_ids], np.repeat(block.image_ids, block.counts))
    np.testing.assert_array_equal(old.cpu_readout(block.cls[stage.score_rows.numpy()], official_rows['reliable'],
                                                  weight, bias, cols), stage.branch_logits.numpy())
    heads = torch.from_numpy(weight), torch.from_numpy(bias)
    if split == 'train':
        return stage, heads
    offsets = np.r_[0, np.cumsum([len(c) for c in cols])]
    return block, stage, tuple((heads[0][:, a:b], heads[1][:, a:b]) for a, b in zip(offsets[:-1], offsets[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--owner', choices=OWNERS, required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    parser.add_argument('--task', type=int, choices=range(LAST + 1))
    parser.add_argument('--mode', choices=['smoke', 'formal'], required=True)
    parser.add_argument('--batch-size', type=int, default=BATCH)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    set_seed(1, True)
    tasks = range(LAST + 1) if args.split == 'train' else (LAST,)
    for task in (tasks if args.task is None else (args.task,)):
        capture(args.out, args.owner, args.split, task, args.mode, args.batch_size, args.workers)


if __name__ == '__main__':
    main()
