"""Fresh Task 0 channel actions, person probabilities and original-image decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_prob_channel_policy as policy
from scripts.emotic import d9_prob_channel_source as source
from scripts.emotic.d9_pca_width_fit import WidthGate
from scripts.emotic.d9_prob_channel_eval import evaluate
from scripts.emotic.d9_prob_channel_live import get_live_split, predict_original
from scripts.emotic.evaluate_d9_relation import write_json


def save_deployment(out, model, fit):
    # The candidate family is regenerated from these learned directions on every call.
    torch.save(dict(directions=model.channel_basis.detach().cpu(), heads=model.head_weights.cpu(),
                    biases=model.head_biases.cpu()), out / 'channel_parameters.pt')
    write_json(out / 'probability_policy.json', fit)


def load_deployment(out):
    state = torch.load(out / 'channel_parameters.pt', map_location='cpu', weights_only=True)
    model = WidthGate(128, state['heads'], state['biases'])
    with torch.no_grad():
        model.channel_basis.copy_(state['directions'])
    model.requires_grad_(False).eval()
    return model, json.loads((out / 'probability_policy.json').read_text())


def verify_deployment(model, fit, block, decisions):
    indices = np.unique([0, np.argmax(block['roster_n']), len(block['image_ids']) - 1])
    for i in indices:
        rows = block['roster_inverse'] == i
        prediction = predict_original(model, fit, block['roster_cls'][rows], block['roster_reliable'][rows])
        action = prediction['action']
        if action != decisions['switched'][i]:
            raise ValueError('Single-original and batch choices disagree')
        np.testing.assert_allclose(prediction['logits'], block['roster_logits'][rows, action], atol=1e-9, rtol=0)
        np.testing.assert_allclose(prediction['q'], decisions['q'][rows], atol=1e-9, rtol=0)
    return len(indices)


def main(mode, capture_dir, out):
    smoke = mode == 'smoke'
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = capture_dir.parent / 'branches/compact_checkpoints/task0.pth'
    inputs = dict(branch_checkpoint=sha256_file(checkpoint), train_cls=sha256_file(capture_dir / 'train.npz'))
    model, menu = source.build(smoke, capture_dir)
    train = source.get_split(model, 'train', smoke)
    fit, oof, _ = policy.fit_policy(train)
    qa = policy.checks(train)
    names = menu['action_names']
    save_deployment(out, model, fit)
    inference, locked = load_deployment(out)
    decisions = policy.apply_policy(locked, train)
    qa['single_image_replays'] = verify_deployment(inference, locked, train, decisions)
    lock = dict(inputs=inputs, method=menu, train_oof=oof, checks=qa,
                shared_action=names[fit['default_action']], rule=fit['rule'], threshold=fit['threshold'],
                artifacts={p: sha256_file(out / p) for p in ('channel_parameters.pt','probability_policy.json')})
    write_json(out / 'train_lock.json', lock)
    print(f"Locked from TRAIN: common={lock['shared_action']}, switch={fit['rule']}", flush=True)
    del train, decisions
    seal = {'train_lock.json': sha256_file(out / 'train_lock.json'), **lock['artifacts']}
    # Training metadata is used only to verify checkpoint identity and disjoint splits.
    inference.branch_identity = model.branch_identity
    inference.train_originals, inference.smoke = model.train_originals, smoke
    for split in ('val', 'test'):
        for path, expected in seal.items():
            if sha256_file(out / path) != expected:
                raise RuntimeError(f'Sealed output changed: {path}')
        block = get_live_split(inference, split, smoke, fit=locked)
        # Selection has access to the complete roster and no annotations or scored-person mask.
        visible = {key: block[key] for key in ('image_ids', 'roster_native_logits', 'roster_reliable',
                                               'roster_logits', 'roster_inverse')}
        decision = policy.apply_policy(locked, visible)
        qa = policy.checks(block)
        qa['full_live_originals'] = len(block['live_policy']['switched'])
        qa['single_image_replays'] = verify_deployment(inference, locked, block, decision)
        summary, predictions = evaluate(block, decision, locked['default_action'], 8 if smoke else 400)
        path = out / f'{split}_predictions.npz'
        np.savez_compressed(path, **predictions)
        summary.update(checks=qa, input=block['capture_identity'], prediction_sha256=sha256_file(path),
                       train_lock_sha256=seal['train_lock.json'])
        write_json(out / f'{split}_summary.json', summary)
        for key in ('fixed','shared','policy','greedy','direct_q','oracle'):
            row = summary['methods'][key]
            print(f"{split} {key:8s} mAP={row['mAP']:.4f} BCE={row['image_bce']:.6f}", flush=True)
        if split == 'val':
            seal[path.name] = sha256_file(path)
            seal['val_summary.json'] = sha256_file(out / 'val_summary.json')
            write_json(out / 'validation_seal.json', seal)
            seal['validation_seal.json'] = sha256_file(out / 'validation_seal.json')
    print('Completed fresh Task 0 probability-based selection.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=('smoke','formal'))
    p.add_argument('--capture-dir', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    main(args.mode, args.capture_dir, args.out)
