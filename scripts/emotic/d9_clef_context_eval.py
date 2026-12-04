"""Compare target and background masking as inputs to whole-image CLS fusion gates."""

import argparse
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_clef_context_capture as capture
from scripts.emotic import d9_clef_context_fit as fit
from scripts.emotic import d9_clef_context_diagnose as diagnose
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_eval import gate_groups
from scripts.emotic.d9_cls_anchored_gate_model import AnchorGate
from scripts.emotic.d9_direction_permutation import batch_map
from scripts.emotic.d9_classwise_gate_eval import metrics
from scripts.emotic.d9_pca_width_eval import summarize_gate
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


METHODS = ('fixed', 'bce', 'target', 'background')
ADAPTIVE = METHODS[1:]
REPEATS = 20
SEED = 1
BOOTSTRAPS = 400


def assign_donors(stage, geometry):
    """Swap only within identical complete-roster face and mask-availability patterns."""
    boundaries = np.cumsum(stage.counts)[:-1]
    face = np.split(stage.roster_reliable.numpy(), boundaries)
    eligible = np.split(geometry, boundaries)
    patterns = [(tuple(a), tuple(b)) for a, b in zip(face, eligible)]
    groups = gate_groups(patterns)
    identity = np.arange(len(patterns))
    donors = np.tile(identity, (REPEATS, 1))
    rng = np.random.default_rng(SEED)
    for row in donors:
        for group in groups:
            order = rng.permutation(group)
            row[order] = np.roll(order, 1)
        np.testing.assert_array_equal(np.sort(row), identity)
    movable = sum(map(len, groups))
    np.testing.assert_array_equal((donors != identity).sum(1), movable)
    for row in donors:
        if any(pattern != patterns[d] for pattern, d in zip(patterns, row)):
            raise ValueError('A donor has a different complete-roster pattern')
    return donors, movable


def paired_comparisons(values):
    return np.array([values[left] - values[right] for _, left, right in CONTRASTS])


CONTRASTS = (
    ('target_minus_fixed', 'target', 'fixed'),
    ('target_minus_bce', 'target', 'bce'),
    ('target_minus_background', 'target', 'background'),
    ('target_minus_its_swap', 'target', 'target_swap'),
    ('target_minus_its_input_swap', 'target', 'target_input_swap'),
    ('background_minus_bce', 'background', 'bce'),
    ('bce_minus_its_swap', 'bce', 'bce_swap'),
)


def measure(stage, outputs, draws):
    y, owners = stage.targets.numpy(), stage.inverse.numpy()
    sizes = np.bincount(owners, minlength=len(stage.image_ids))
    people_by_image = np.split(np.argsort(owners, kind='stable'), np.cumsum(sizes)[:-1])
    names, logits = zip(*outputs.items())
    packs = [v[None] if v.ndim == 2 else v for v in logits]
    bounds = np.r_[0, np.cumsum([len(v) for v in packs])]
    scores = np.concatenate(packs).astype(np.float32)
    logits64 = scores.astype(np.float64)
    loss = np.logaddexp(0., np.where(y == 1, -logits64, logits64)).mean(axis=2)
    sums = np.zeros((len(sizes), len(scores)), dtype=np.float64)
    np.add.at(sums, owners, loss.T)
    image_loss = (sums / sizes[:, None]).T

    def reduce(vector):
        return {name: float(vector[bounds[i]:bounds[i+1]].mean()) for i, name in enumerate(names)}

    aps = batch_map(scores, y)
    losses = image_loss.mean(1)
    maps_by_method, bce_by_method = reduce(aps), reduce(losses)
    main = {name: metrics(stage, outputs[name]) for name in METHODS}
    for name in METHODS:
        np.testing.assert_allclose(main[name]['mAP'], maps_by_method[name], atol=1e-8, rtol=0)
        np.testing.assert_allclose(main[name]['image_bce'], bce_by_method[name], atol=1e-10, rtol=0)
    swaps = {key: dict(mAP=maps_by_method[key], image_bce=bce_by_method[key],
                       mAP_each=aps[bounds[i]:bounds[i+1]].tolist())
             for i, key in enumerate(names) if key not in METHODS}
    rng = np.random.default_rng(SEED)
    samples = dict(mAP=[], image_bce=[])
    for _ in range(draws):
        images = rng.integers(len(sizes), size=len(sizes))
        rows = np.concatenate([people_by_image[i] for i in images])
        samples['mAP'].append(paired_comparisons(reduce(batch_map(scores[:, rows], y[rows]))))
        samples['image_bce'].append(paired_comparisons(reduce(image_loss[:, images].mean(1))))
    comparisons = {}
    for key, observed in (('mAP', maps_by_method), ('image_bce', bce_by_method)):
        estimates = paired_comparisons(observed)
        intervals = np.quantile(samples[key], [0.025, 0.975], axis=0).T
        comparisons[key] = {column[0]: dict(delta=float(estimate), interval_95=interval.tolist())
                            for column, estimate, interval in zip(CONTRASTS, estimates, intervals)}
    return dict(methods=main, swaps=swaps, paired=comparisons, draws=draws)


def seal_identity(args):
    filenames = ('fit/task0.json', 'fit/task0.pt', 'capture/train.npz', 'capture/train.json',
                 'capture/val.npz', 'capture/val.json', 'val_context_diagnostic.json',
                 'val_predictions.npz', 'val_metrics.json')
    files = {name: sha256_file(args.out / name) for name in filenames}
    modules = (__file__, capture.__file__, fit.__file__, diagnose.__file__)
    return dict(files=files, code={Path(p).name: sha256_file(Path(p)) for p in modules},
                source_seal=sha256_file(args.source / 'validation_seal.json'),
                task0_train_seal=sha256_file(args.task0_source / 'validation_seal.json'),
                mode=args.mode)


def verify_seal(args):
    if read(args.out / 'validation_seal.json') != seal_identity(args):
        raise ValueError('Validation data, fits, or code differ from the lock')


@torch.inference_mode()
def evaluate(args):
    smoke = args.mode == 'smoke'
    split = args.split
    seal = args.out / 'validation_seal.json'
    if split == 'test' or seal.is_file():
        verify_seal(args)
        if split == 'val':
            return
    stage = capture.load_stage(args.source, args.task0_source, split, smoke)
    evidence = capture.load_capture(args.out, stage, split, smoke)
    features = fit.contexts(stage, evidence)
    models = fit.load_models(args.out)
    baseline = models['bce']
    fixed = AnchorGate('fixed', baseline.head_weights, baseline.head_biases).eval()
    prepared = fixed.prepare(stage)
    base_logits, _ = fixed.forward_prepared(prepared)
    torch.testing.assert_close(base_logits, prepared.reference, atol=1e-9, rtol=0)
    outputs = {'fixed': base_logits.numpy()}
    geometry = evidence['target_valid'] & evidence['control_valid']
    donors, movable = assign_donors(stage, geometry)
    summaries, replays = {}, {}
    for name in ADAPTIVE:
        gate = models[name]
        for parameter in ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights', 'pca_basis'):
            torch.testing.assert_close(getattr(gate, parameter), getattr(baseline, parameter), atol=0, rtol=0)
        context = features.get(name)
        logits, weights = fit.predict(gate, prepared, context)
        outputs[name] = logits.numpy()
        summaries[name] = summarize_gate(weights)
        copies = []
        for index in donors:
            donor = torch.from_numpy(index)
            copied, _ = fit.predict(gate, prepared, context, gate_override=weights.index_select(0, donor))
            copies.append(copied.numpy())
        outputs[f'{name}_swap'] = np.stack(copies)

        # Re-run the gate on a single complete original and the same person's CLS.
        image = int(np.argmax(stage.counts))
        single = torch.arange(len(stage.image_ids)) == image
        subset, scored = prepared.subset(single)
        seen = None if context is None else context[single]
        again, again_weights = fit.predict(gate, subset, seen)
        torch.testing.assert_close(again_weights[0], weights[image], atol=1e-10, rtol=0)
        torch.testing.assert_close(again, logits[scored], atol=1e-9, rtol=0)
        replays[name] = dict(people=int(stage.counts[image]), max_logit_error=float((again - logits[scored]).abs().max()))
        if name == 'target':
            outputs['target_input_swap'] = np.stack([
                fit.predict(gate, prepared, context[torch.from_numpy(row)])[0].numpy() for row in donors
            ])

    previous = args.source / f'{split}_predictions/task0.npz'
    if split == 'val':
        require_digest(previous, read(args.source / 'validation_seal.json')['files']['val_predictions/task0.npz'])
    with np.load(previous, allow_pickle=False) as old:
        for name, value in (('sample_ids', stage.sample_ids), ('image_ids', stage.image_ids),
                            ('labels', stage.targets.numpy()), ('inverse', stage.inverse.numpy())):
            np.testing.assert_array_equal(old[name], value)
        np.testing.assert_allclose(outputs['fixed'], old['fixed_anchor'], atol=1e-9, rtol=0)
        if not smoke:
            np.testing.assert_allclose(outputs['bce'], old['image_channel'], atol=1e-6, rtol=0)

    draws = 12 if smoke else BOOTSTRAPS
    summary = measure(stage, outputs, draws)
    path = args.out / f'{split}_predictions.npz'
    save_npz(path, image_ids=stage.image_ids, sample_ids=stage.sample_ids, labels=stage.targets.numpy(),
             inverse=stage.inverse.numpy(), **outputs)
    owner = stage.roster_inverse.numpy()
    eligible_images = np.bincount(owner[geometry], minlength=len(stage.image_ids)) > 0
    summary.update(split=split, mode=args.mode, images=len(stage.image_ids), scored_people=len(stage.sample_ids),
                   roster_people=len(stage.roster_ids), eligible_people=int(geometry.sum()),
                   eligible_images=int(eligible_images.sum()), movable_images=movable, exchange_repeats=REPEATS,
                   gate_summary=summaries, one_image_replay=replays, prediction_sha256=sha256_file(path))
    write_json(args.out / f'{split}_metrics.json', summary)
    if split == 'val':
        write_json(seal, seal_identity(args))
    for key in METHODS:
        values = summary['methods'][key]
        print(split, key, f"mAP {values['mAP']:.4f}", f"BCE {values['image_bce']:.6f}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test', 'verify-val'))
    parser.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--task0-source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.split == 'verify-val':
        verify_seal(args)
    else:
        evaluate(args)
