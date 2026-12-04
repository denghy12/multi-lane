"""Paired Task 0 residual ablation on the frozen probability-based channel model."""
import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_prob_channel_source as source
from scripts.emotic import d9_residual_fit as residual
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_prob_channel import load_deployment
from scripts.emotic.d9_prob_channel_live import get_live_split
from scripts.emotic.d9_prob_channel_policy import apply_policy
from scripts.emotic.d9_residual_teacher import make_teacher
from scripts.emotic.d9_residual_eval import evaluate
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


PRIOR = Path('../multi-lane-main-d9-prob-channel/output/d9_prob_channel/seed1/formal')
CLIP = Path('../multi-lane-main-d9-viewclip-eight/output/d9_viewclip_eight/seed1/formal')
OUT = Path('output/d9_residual_teacher/seed1')
SCORES = ('baseline', 'hard', 'soft')


def frozen_train(prior, smoke):
    deployed = prior / 'selection'
    lock_path = deployed / 'train_lock.json'
    seal = read(deployed / 'validation_seal.json')
    require_digest(lock_path, seal['train_lock.json'])
    lock = read(lock_path)
    for name, digest in lock['artifacts'].items():
        require_digest(deployed / name, digest)
    require_digest(prior / 'branches/compact_checkpoints/task0.pth', lock['inputs']['branch_checkpoint'])
    require_digest(prior / 'capture/train.npz', lock['inputs']['train_cls'])
    model, fit = load_deployment(deployed)
    stage, heads, seen = source._read_stage(prior / 'capture', 'train', False)
    if stage.identity['checkpoint_sha256'] != lock['inputs']['branch_checkpoint']:
        raise ValueError('TRAIN features and frozen branch checkpoint differ')
    assigned = np.unique(stage.image_ids[stage.inverse.numpy()[~seen]])
    if len(assigned) != 496 or (~seen).sum() != 558:
        raise ValueError('Expected exactly 496 branch-unseen originals and 558 scored people')
    model.unseen_ids = source._even(assigned, 50) if smoke else assigned
    model.train_originals, model.smoke = stage.image_ids, smoke
    model.branch_identity = stage.identity.copy()
    train = source.block_from_stage(model, 'train', smoke, stage, heads, seen)
    # Only the checkpoint directory moves between the historic and current worktrees.
    model.branch_identity['source_path'] = str(prior / 'branches')
    return model, fit, train, sha256_file(lock_path)


def verify_prior(prior, split, block, baseline):
    old_dir = prior / 'selection'
    path = old_dir / f'{split}_predictions.npz'
    require_digest(path, read(old_dir / f'{split}_summary.json')['prediction_sha256'])
    with np.load(path, allow_pickle=False) as old:
        for name in ('sample_ids', 'image_ids', 'labels', 'inverse'):
            np.testing.assert_array_equal(block[name], old[name])
        np.testing.assert_allclose(baseline, old['policy_logits'], atol=1e-9, rtol=0)
        return float(np.abs(baseline - old['policy_logits']).max())


def run(mode, prior, clip_root, directory):
    smoke = mode == 'smoke'
    directory.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model, policy, train, parent_hash = frozen_train(prior, smoke)
    actions = apply_policy(policy, train)['switched']
    prepared = residual.prepare_features(model, train, actions)
    teacher, teacher_meta = make_teacher(train, clip_root)
    arms, training = residual.fit_models(model, prepared, train, teacher, smoke=smoke)
    before = residual.predict(model, prepared, arms)
    weights = directory / 'residual_parameters.pt'
    temporary = weights.with_suffix('.tmp')
    torch.save(arms.state_dict(), temporary)
    temporary.replace(weights)
    states = torch.load(weights, map_location='cpu', weights_only=True)
    reloaded = residual.new_models()
    reloaded.load_state_dict(states, strict=True)
    reloaded.requires_grad_(False).eval()
    for name, logits in residual.predict(model, prepared, reloaded).items():
        np.testing.assert_array_equal(logits, before[name])
    lock = dict(mode=mode, seed=1, images=len(train['image_ids']), people=len(train['labels']),
                source_train_lock=parent_hash, parameter_sha256=sha256_file(weights),
                training=training, teacher=teacher_meta)
    lock_path = directory / 'train_lock.json'
    write_json(lock_path, lock)
    sealed = {'train_lock.json': sha256_file(lock_path), weights.name: lock['parameter_sha256']}
    del train, teacher, prepared, before, arms
    heldout = set()
    for split in (('val',) if smoke else ('val', 'test')):
        for name, expected in sealed.items():
            require_digest(directory / name, expected)
        block = get_live_split(model, split, smoke=smoke, fit=policy)
        ids = {s.partition(':')[2] for s in block['image_ids']}
        if ids & heldout:
            raise ValueError('Evaluation splits overlap')
        heldout.update(ids)
        choices = block['live_policy']['switched']
        prepared = residual.prepare_features(model, block, choices)
        predictions = residual.predict(model, prepared, reloaded)
        np.testing.assert_allclose(predictions['baseline'], block['live_policy']['logits'][block['score_rows']],
                                   atol=1e-9, rtol=0)
        prior_error = None if smoke else verify_prior(prior, split, block, predictions['baseline'])
        stats = evaluate(block, predictions, draws=10 if smoke else 400)
        scored = directory / f'{split}_predictions.npz'
        save_npz(scored, image_ids=block['image_ids'], sample_ids=block['sample_ids'], inverse=block['inverse'],
                 labels=block['labels'], **{key+'_logits': predictions[key] for key in SCORES})
        summary = directory / f'{split}_summary.json'
        stats.update(prior_max_abs=prior_error, train_lock_sha256=sealed['train_lock.json'],
                     images=len(ids), roster_people=len(block['roster_inverse']), people=len(block['labels']),
                     prediction_sha256=sha256_file(scored))
        write_json(summary, stats)
        print(split, stats['methods'], flush=True)
        if split == 'val':
            sealed[scored.name] = stats['prediction_sha256']
            sealed[summary.name] = sha256_file(summary)
            write_json(directory / 'validation_seal.json', sealed)
            sealed['validation_seal.json'] = sha256_file(directory / 'validation_seal.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'formal'))
    parser.add_argument('--prior', type=Path, default=PRIOR)
    parser.add_argument('--clip-root', type=Path, default=CLIP)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.mode, args.prior, args.clip_root, args.out / args.mode)
