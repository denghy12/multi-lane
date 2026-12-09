"""Fit three Task 0 gates on identical TRAIN originals with different CLS exposure."""

import argparse
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as task0
from scripts.emotic import d9_cls_anchored_gate_model as gate
from scripts.emotic import d9_full_train_gate_loss_fit as prior
from scripts.emotic import d9_full_train_loss_eight_fit as archived_fit
from scripts.emotic import d9_pca_width_fit as shared
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_gate_eight_model import task_metrics
from scripts.emotic.evaluate_d9_relation import write_json


ARMS = ('full_seen', 'fold_seen', 'oof')
STEPS = {'smoke': 5, 'formal': 100}
TOL = 1e-9


@torch.no_grad()
def prepare_for_model(stage, readout, native_heads):
    """Preserve native affine branch scores in the full-TRAIN Full head's frame.

    CLS coming from the shared architecture stays in its native axis order. The
    minimum-norm residual projects native head logits into the reference Full
    head's row space. Raw image means used by the gate remain in the input frame.
    """
    weights, biases = (torch.as_tensor(value, dtype=torch.float64, device='cpu') for value in native_heads)
    prepared = readout.prepare(stage)
    if torch.equal(weights, readout.head_weights) and torch.equal(biases, readout.head_biases):
        return prepared

    raw = stage.cls[stage.score_rows].double()
    raw[:, 2].masked_fill_(~prepared.score_reliable[:, None], 0.)
    native = torch.einsum('nvd,vcd->nvc', raw, weights) + biases
    full_logits = F.linear(raw, readout.head_weights[0], readout.head_biases[0])
    aligned = raw + (native - full_logits) @ readout.full_pseudoinverse.T
    aligned_logits = F.linear(aligned, readout.head_weights[0], readout.head_biases[0])
    torch.testing.assert_close(aligned_logits, native, rtol=0, atol=TOL)
    fixed = (readout.mix_weights[prepared.score_reliable.long(), :, None] * native).sum(dim=1)
    return replace(prepared, aligned=aligned, reference=fixed)


def capture_rows(full_stage, stage, full_image_rows):
    """Map matching source rosters and labels to the canonical TRAIN row order."""
    wanted = set(full_stage.image_ids[full_image_rows].tolist())
    image_rows = np.flatnonzero(np.isin(stage.image_ids, list(wanted)))
    np.testing.assert_array_equal(full_stage.image_ids[full_image_rows], stage.image_ids[image_rows])
    full_people = np.flatnonzero(np.isin(full_stage.inverse.numpy(), full_image_rows))
    full_roster = np.flatnonzero(np.isin(full_stage.roster_inverse.numpy(), full_image_rows))

    score_map = {name: i for i, name in enumerate(stage.sample_ids)}
    roster_map = {name: i for i, name in enumerate(stage.roster_ids)}
    score_rows = np.asarray([score_map[name] for name in full_stage.sample_ids[full_people]])
    roster_rows = np.asarray([roster_map[name] for name in full_stage.roster_ids[full_roster]])
    if (not np.isin(stage.inverse[score_rows].numpy(), image_rows).all()
            or not np.isin(stage.roster_inverse[roster_rows].numpy(), image_rows).all()
            or len(full_people) != np.isin(stage.inverse.numpy(), image_rows).sum()
            or len(full_roster) != stage.counts[image_rows].sum()):
        raise ValueError('The source capture does not preserve the complete TRAIN roster')
    np.testing.assert_array_equal(full_stage.image_ids[full_stage.inverse[full_people].numpy()],
                                  stage.image_ids[stage.inverse[score_rows].numpy()])
    np.testing.assert_array_equal(full_stage.image_ids[full_stage.roster_inverse[full_roster].numpy()],
                                  stage.image_ids[stage.roster_inverse[roster_rows].numpy()])
    np.testing.assert_array_equal(full_stage.counts[full_image_rows], stage.counts[image_rows])
    torch.testing.assert_close(full_stage.targets[full_people], stage.targets[score_rows], rtol=0, atol=0)
    if (not torch.equal(full_stage.reliable[full_people], stage.reliable[score_rows])
            or not torch.equal(full_stage.roster_reliable[full_roster], stage.roster_reliable[roster_rows])):
        raise ValueError('The fold extraction changed reliable Face assignments')
    return image_rows, full_people, score_rows


def blank_capture(reference):
    """Allocate only the fields that vary across checkpoint captures."""
    return replace(reference, aligned=torch.empty_like(reference.aligned),
                   image_means=torch.empty_like(reference.image_means),
                   reference=torch.empty_like(reference.reference))


def collect_train(out, full_stage, full_readout, partition, capture_loader=None):
    from scripts.emotic.d9_full_train_oof_capture import load_capture

    if capture_loader is None:
        capture_loader = load_capture

    full_prepared = full_readout.prepare(full_stage)
    assembled = {'full_seen': full_prepared, **{arm: blank_capture(full_prepared) for arm in ARMS[1:]}}
    folds = partition['folds']
    review = {arm: np.zeros(len(full_stage.image_ids), dtype=np.int8) for arm in ARMS[1:]}
    for fold, row in enumerate(folds):
        seen = row['cyclic_seen_fold']
        fold_stage, heads = capture_loader(out, fold, 'train')
        expected_images = set(row['holdout_images']) | set(folds[seen]['holdout_images'])
        if set(fold_stage.image_ids.tolist()) != expected_images:
            raise ValueError(f'Incomplete held-out or cyclic seen TRAIN capture from fold {fold}')
        prepared = prepare_for_model(fold_stage, full_readout, heads)
        for arm, index in (('oof', fold), ('fold_seen', seen)):
            master = np.flatnonzero(np.isin(full_stage.image_ids, folds[index]['holdout_images']))
            own, full_people, current_people = capture_rows(full_stage, fold_stage, master)
            target = assembled[arm]
            if review[arm][master].any() or not torch.equal(target.face_fraction[master], prepared.face_fraction[own]):
                raise ValueError(f'Duplicate originals or changed Face roster in {arm} from fold {fold}')
            review[arm][master] += 1
            target.image_means[master] = prepared.image_means[own]
            target.aligned[full_people] = prepared.aligned[current_people]
            target.reference[full_people] = prepared.reference[current_people]
    if any(not (arr == 1).all() for arr in review.values()):
        raise ValueError('Every TRAIN original must be processed once for each fold arm')
    return assembled


@torch.no_grad()
def frame_drift(first, second, pca, center=None):
    """Describe matched-original effects in the raw and classifier coordinates."""
    def stats(reference, alternative, valid):
        first_values, second_values = reference[valid], alternative[valid]
        if not len(first_values):
            return None
        norms = (first_values - second_values).norm(dim=-1)
        same = F.cosine_similarity(first_values, second_values, dim=-1)
        return dict(count=len(norms), rms_l2=float(norms.square().mean().sqrt()),
                    p95_l2=float(norms.quantile(.95)), mean_cosine=float(same.mean()))

    if not torch.equal(first.face_fraction, second.face_fraction):
        raise ValueError('Expected same original images and matching reliable Face rosters for drift')
    center = 0. if center is None else center
    pca_a, pca_b = (first.image_means - center) @ pca, (second.image_means - center) @ pca
    names = ('full', 'person', 'face')
    result = {}
    for i, name in enumerate(names):
        image_mask = torch.ones_like(first.face_fraction, dtype=torch.bool) if i != 2 else first.face_fraction > 0
        person_mask = torch.ones_like(first.score_reliable) if i != 2 else first.score_reliable
        result[name] = dict(original_means=stats(first.image_means[:, i], second.image_means[:, i], image_mask),
                            pca_original_means=stats(pca_a[:, i], pca_b[:, i], image_mask),
                            anchored_people=stats(first.aligned[:, i], second.aligned[:, i], person_mask))
    result['fixed_logit_rms'] = float((first.reference - second.reference).square().mean().sqrt())
    return result


def capture_fingerprints(out, n_folds):
    return {
        str(rel): sha256_file(out / rel)
        for fold in range(n_folds)
        for suffix in ('npz', 'json')
        for rel in (Path('capture') / f'fold{fold}' / f'train.{suffix}',)
    }


def fit_paths(out):
    return Path(out) / 'fit.pt', Path(out) / 'fit.json'


def load_fit(out):
    path, sidecar = fit_paths(out)
    details = read(sidecar)
    identity = details['identity']
    if (identity['methods'] != list(ARMS) or identity['fit_code_sha256'] != sha256_file(Path(__file__))
            or identity['partition_sha256'] != sha256_file(Path(out) / 'folds.json')):
        raise ValueError('Current fold or implementation differs from the fitted models')
    require_digest(path, details['weights_sha256'])
    payload = torch.load(path, map_location='cpu', weights_only=True)
    states, means = payload['models'], payload['train_mean_gates']
    if set(states) != set(ARMS) or set(means) != set(ARMS):
        raise ValueError('Incomplete stage-two model state')
    models = {}
    for name, state in states.items():
        model = shared.WidthGate(gate.PCA_DIM, state['head_weights'], state['head_biases'])
        model.load_state_dict(state)
        models[name] = model.eval()
        if 'all_train' not in means[name]:
            raise ValueError(f'Missing global TRAIN average for {name}')
        task0.checked_gates(torch.stack(list(means[name].values())), len(means[name]))
    details['train_mean_gates'] = means
    return models, details


def fit(out, anchored, mode, baseline=None):
    if mode not in STEPS:
        raise ValueError(f'Unsupported run mode: {mode}')
    partition_path = out / 'folds.json'
    partition = read(partition_path)
    train_seal = anchored / 'validation_seal.json'
    if (partition['mode'] != mode or partition['task'] != 0 or partition['n_folds'] != 5
            or partition['source_seal_sha256'] != sha256_file(train_seal)):
        raise ValueError('Unexpected Task 0 source for this TRAIN partition')
    train_sha = partition['source_train_sha256']
    require_digest(anchored / 'train.npz', train_sha)
    require_digest(anchored / 'train.json', read(train_seal)['files']['train.json'])
    baseline_path = None
    if baseline is not None and mode == 'formal':
        baseline_path, baseline_info = archived_fit.fit_paths(baseline, 0, 'bce')
        archived_fit.signed_files(baseline, [str(p.relative_to(baseline)) for p in (baseline_path, baseline_info)])
        source = read(baseline_info)['identity']
        if source['train_sha256'] != train_sha or source['steps'] != STEPS[mode]:
            raise ValueError('The archived BCE gate used a different TRAIN capture or budget')
    path, sidecar = fit_paths(out)
    identity = dict(
        mode=mode, task=0, methods=list(ARMS), opt='AdamW', objective='image_equal_bce',
        lr=gate.LEARNING_RATE, weight_decay=gate.WEIGHT_DECAY, offset_max=gate.OFFSET_CAP,
        offset_penalty=gate.PENALTY, seed=gate.SEED, rank=gate.RANK, pca_width=gate.PCA_DIM,
        steps=STEPS[mode], fit_code_sha256=sha256_file(Path(__file__)), source_train_sha256=train_sha,
        source_seal_sha256=partition['source_seal_sha256'], partition_sha256=sha256_file(partition_path),
        baseline_sha256=sha256_file(baseline_path) if baseline_path is not None else None,
        train_capture_sha256=capture_fingerprints(out, partition['n_folds']),
        frame='shared_architecture_native_axes_with_full_head_score_preserving_projection',
        pca='shared_legacy_full_seen_train_pca',
    )
    if sidecar.is_file():
        if read(sidecar)['identity'] != identity:
            raise ValueError(f'Existing stage-two fit differs: {sidecar}')
        return load_fit(out)
    if (out / 'validation_seal.json').exists():
        raise ValueError('Do not fit new weights after Validation has been sealed')
    full_stage = task0.read_stage(anchored, 'train', mode == 'smoke')
    if (full_stage.image_ids.tolist() != partition['all_image_ids']
            or full_stage.sample_ids.tolist() != partition['all_score_ids']):
        raise ValueError('The shared full-TRAIN scoring manifest changed')
    heads = task0.load_heads(full_stage)
    fixed = gate.AnchorGate('fixed', *heads).eval()
    assembled = collect_train(out, full_stage, fixed, partition)
    center, basis, eigenvalues = shared.shared_pca(assembled['full_seen'])
    width = gate.PCA_DIM
    drift = {key: frame_drift(assembled[first], assembled[second], basis[:, :width], center)
             for key, first, second in (('fold_seen_vs_full_seen', 'full_seen', 'fold_seen'),
                                        ('oof_vs_full_seen', 'full_seen', 'oof'),
                                        ('oof_vs_fold_seen', 'fold_seen', 'oof'))}
    states, histories, train_means = {}, {}, {}
    patterns = task0.face_patterns(full_stage)
    digest = None
    for arm, data in assembled.items():
        fixed_logits, _ = fixed.forward_prepared(data)
        torch.testing.assert_close(fixed_logits, data.reference, rtol=0, atol=TOL)
        model = shared.initialize(gate.PCA_DIM, *heads, center, basis)
        initialized = prior.tensor_digest(model.state_dict())
        if digest is None:
            digest = initialized
        elif digest != initialized:
            raise ValueError('The three stage-two arms must share their initialization')
        report = shared.train_gate(model, data, full_stage, 0, STEPS[mode])
        with torch.no_grad():
            _, current_weights = model.forward_prepared(data)
            task0.checked_gates(current_weights, len(patterns))
            train_means[arm] = task0.training_mean_gates(patterns, current_weights)
            report.update(fixed_metrics=task_metrics(full_stage, fixed_logits.float().numpy(), 0),
                          fixed_logit_parity=float((fixed_logits - data.reference).abs().max()),
                          gate_variation=task0.variation(current_weights),
                          train_mean_pattern_count=len(train_means[arm]))
        if arm == 'full_seen' and baseline_path is not None:
            archived = torch.load(baseline_path, map_location='cpu', weights_only=True)
            report['historical_full_seen_parameter_parity'] = archived_fit.state_parity(
                model.state_dict(), archived, 'previous full-TRAIN gate')
        states[arm], histories[arm] = model.state_dict(), report
        print(arm, report['train_metrics'], flush=True)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(dict(models=states, train_mean_gates=train_means), temporary)
    temporary.replace(path)
    details = dict(identity=identity, weights_sha256=sha256_file(path), histories=histories,
                   initial_gate_sha256=digest, drift=drift,
                   retained_pca_train_variance=float(eigenvalues[:width].sum() / eigenvalues.sum()),
                   train_images=len(full_stage.image_ids), train_people=len(full_stage.sample_ids),
                   train_full_roster_people=len(full_stage.roster_ids))
    write_json(sidecar, details)
    return load_fit(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=tuple(STEPS))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--anchored', required=True, type=Path)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fit(args.out, args.anchored, args.mode, args.baseline)
