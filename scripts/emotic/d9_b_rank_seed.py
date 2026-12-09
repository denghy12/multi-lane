"""Refit the B image/channel gate with a different initialization on identical frozen CLS."""
import argparse
from pathlib import Path

import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_oof_shrink_fit as frozen
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_b_order_predict import B_ROOT
from scripts.emotic.d9_oof_shrink_model import ShrinkGate
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_d9_relation_training import save_atomic


BASE = Path('output/d9_b_rank_trust/seed2')
ROOT = BASE / 'gate'
GATE_SEED = 2


def seeded_gate(weights, biases, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ShrinkGate(weights, biases, alpha=1.)


def fit_task(task):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f'task{task}.pt'
    sidecar = path.with_suffix('.json')
    prior = B_ROOT / 'fit' / f'task{task}.pt'
    seal = read(B_ROOT / 'eight/validation_seal.json')
    for old in (prior, prior.with_suffix('.json')):
        require_digest(old, seal['inputs'][str(old.relative_to(B_ROOT))])
    identity = dict(task=task, phase='formal', branch_seed=1, gate_seed=GATE_SEED,
                    prior_gate_sha256=sha256_file(prior), code=sha256_file(Path(__file__)))
    if sidecar.exists():
        meta = read(sidecar)
        if meta['identity'] != identity:
            raise ValueError('Invalid independent gate identity')
        require_digest(path, meta['weights_sha256'])
        return
    stage, heads, features, train_proof = frozen.load_train('formal', task)
    old = torch.load(prior, map_location='cpu', weights_only=True)['models']['B']
    model = seeded_gate(*heads, GATE_SEED)
    for name in ('head_weights', 'head_biases'):
        torch.testing.assert_close(getattr(model, name), old[name], atol=0, rtol=0)
    # The signed PCA was fitted on precisely the same full TRAIN images.
    model.pca_basis.copy_(old['pca_basis'])
    model.pca_center.copy_(old['pca_center'])
    train = features.pop('oof')
    del features
    history = frozen.gate.train_prepared(train, model, stage.targets, frozen.STEPS['formal'])
    patterns = frozen.anchor.face_patterns(stage)
    with torch.no_grad():
        gates, _ = model._gate(model._input(train), len(patterns))
    frozen.anchor.checked_gates(gates, len(patterns))
    means = frozen.anchor.training_mean_gates(patterns, gates)
    shift = float((model.network[-1].weight - old['network.2.weight']).abs().mean())
    if not shift > 0:
        raise ValueError('Independent initialization produced identical learned weights')
    save_atomic(path, dict(model=model.state_dict(), means=means))
    write_json(sidecar, dict(identity=identity, train=train_proof, train_people=len(stage.sample_ids),
                             train_images=len(stage.image_ids), weight_difference_against_seed1=shift,
                             history=history, weights_sha256=sha256_file(path)))
    print(f'Task {task} seed 2 gate: {len(stage.image_ids)} TRAIN originals, mean last-layer change {shift}',
          flush=True)


def load_gate(task, heads, signed):
    path = ROOT / f'task{task}.pt'
    record = read(path.with_suffix('.json'))
    identity = record['identity']
    if (identity['task'] != task or identity['gate_seed'] != GATE_SEED or identity['branch_seed'] != 1
            or identity['code'] != sha256_file(Path(__file__))
            or identity['prior_gate_sha256'] != signed[f'fit/task{task}.pt']):
        raise ValueError('Unexpected independent stage-two gate')
    require_digest(path, record['weights_sha256'])
    fit = torch.load(path, map_location='cpu', weights_only=True)
    model = seeded_gate(*heads, GATE_SEED)
    model.load_state_dict(fit['model'])
    for native, saved in zip(heads, (model.head_weights, model.head_biases)):
        torch.testing.assert_close(native.double(), saved, rtol=0, atol=0)
    return model.eval(), fit['means'], record['weights_sha256']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', type=int, nargs='*', choices=range(8))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for task in args.tasks or range(8):
        fit_task(task)
