"""Evaluate cached Task 0 CLS and seal both anchored readouts before Test."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchor_inputs as inputs
from scripts.emotic import d9_cls_anchor_model as model
from scripts.emotic import d9_cls_linear_fit as linear
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_box_attention_fit import image_mean
from scripts.emotic.d9_cls_linear_probe import metrics
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import write_json


GROUP_SOURCES = linear.GROUP_SOURCES
SEALED_FILES = ('fit.pt', 'fit.json', 'val_metrics.json', 'val_predictions.npz')
PARITY_TOLERANCE = 1e-12


def score_archive(stage):
    return torch.from_numpy(linear.original_scores(stage)['original_fixed'])


def score_native_cls(stage, heads):
    """Apply the old frozen heads independently, then mix their logits."""
    weights, biases = (torch.as_tensor(t, dtype=torch.float64) for t in heads)
    branch = torch.einsum('nvd,vld->nvl', stage.cls.double(), weights) + biases.unsqueeze(0)
    prior = branch.new_tensor([.64, .16, .20])
    fallback = branch.new_tensor([.80, .20, 0.])
    mixture = torch.where(stage.roster_reliable[:, None], prior, fallback)
    return (branch * mixture.unsqueeze(-1)).sum(dim=1), branch


def per_image_bce(stage, logits):
    scores = logits.float().numpy().astype(np.float64)
    terms = np.logaddexp(0., scores) - stage.targets.numpy() * scores
    return image_mean(terms.mean(axis=1), stage.inverse.numpy(), len(stage.image_ids))


def evaluated(stage, logits):
    return metrics(stage, logits.numpy())


def parity(stage, anchor, reference, measured):
    torch.testing.assert_close(anchor, reference, rtol=0, atol=PARITY_TOLERANCE)
    readout = evaluated(stage, anchor)
    delta = linear.score_delta(readout, measured)
    np.testing.assert_allclose(
        [delta['mAP'], delta['image_bce'], *delta['class_AP'].values()], 0, rtol=0, atol=PARITY_TOLERANCE)
    return readout, float((anchor - reference).abs().max())


def delta_stats(stage, norms):
    if norms.shape != (len(stage.targets), 2) or not torch.isfinite(norms).all():
        raise ValueError('Expected bounded Person and Face correction norms for the scored people')
    none = ~stage.roster_reliable
    if (norms < 0).any() or (norms > model.DELTA_CAP + PARITY_TOLERANCE).any() or (norms[none, 1] != 0).any():
        raise ValueError('A residual exceeds its norm cap or changed a masked Face')
    person = norms[:, 0]
    face = norms[stage.roster_reliable, 1]

    def summarize(values):
        return dict(people=len(values),
                    mean=float(values.mean()) if len(values) else None,
                    maximum=float(values.max()) if len(values) else None)

    return {'person': summarize(person), 'face': summarize(face)}


@torch.inference_mode()
def group_diagnostic(stage, fitted, heads, native=None, native_metrics=None):
    if native is None:
        native, _ = score_native_cls(stage, heads)
        native_metrics = evaluated(stage, native)
    before = fitted(stage, adapted=False)
    _, max_delta = parity(stage, before, native, native_metrics)
    adapted = fitted(stage, adapted=True)
    norms = fitted.delta_norms(stage)
    norm_stats = delta_stats(stage, norms)
    applied_prior = torch.where(stage.roster_reliable[:, None], norms.new_tensor([.16, .20]),
                                norms.new_tensor([.20, 0.]))
    feature_bound = (norms * applied_prior).sum(dim=1)
    full_head_norm = torch.linalg.vector_norm(heads[0][0].double(), dim=1)
    logit_delta = (adapted - before).abs()
    if (logit_delta > feature_bound[:, None] * full_head_norm + PARITY_TOLERANCE).any():
        raise ValueError('The adapted logit change exceeds the bounded feature residual')
    result = evaluated(stage, adapted)
    return adapted, norms, dict(adapted=result, delta_vs_native=linear.score_delta(result, native_metrics),
                                frozen_anchor_max_abs_logit_delta=max_delta, correction_norms=norm_stats,
                                adapted_abs_logit_delta=dict(mean=float(logit_delta.mean()),
                                                             maximum=float(logit_delta.max())))


@torch.inference_mode()
def report(directory, split, stages, heads, models):
    first = stages['equal90']
    saved = dict(image_ids=first.image_ids, sample_ids=first.sample_ids, inverse=first.inverse.numpy(),
                 targets=first.targets.numpy(), reliable=first.roster_reliable.numpy())
    results = dict(images=len(first.image_ids), people=len(first.sample_ids), sources={}, groups={})
    native_by_source = {}

    def record(name, stage, logits):
        saved[f'{name}_logits'] = logits.numpy()
        saved[f'{name}_image_bce'] = per_image_bce(stage, logits)

    for source, stage in stages.items():
        archived = score_archive(stage)
        reference, branch = score_native_cls(stage, heads[source])
        native_metrics = evaluated(stage, reference)
        native_by_source[source] = reference, native_metrics
        frozen = model.AnchorFusion(*heads[source]).eval()
        anchor = frozen(stage, adapted=False)
        feature_metrics, max_delta = parity(stage, anchor, reference, native_metrics)
        gaps = (branch - stage.branch_logits.transpose(1, 2)).abs()
        populations = (gaps[:, 0], gaps[:, 1], gaps[stage.roster_reliable, 2])
        raw_gap = {name: dict(entries=values.numel(), mean=float(values.mean()) if values.numel() else None,
                              maximum=float(values.max()) if values.numel() else None)
                   for name, values in zip(('full', 'person', 'face'), populations)}
        results['sources'][source] = dict(
            archived_fixed=evaluated(stage, archived),
            native_on_cached_cls=native_metrics,
            feature_anchor=feature_metrics,
            anchor_native_max_abs_logit_delta=max_delta,
            raw_archive_vs_same_cls_branch_logit_abs_difference=raw_gap,
        )
        for name, logits in (('archived_fixed', archived), ('native_on_cached_cls', reference), ('feature_anchor', anchor)):
            record(f'{source}_{name}', stage, logits)

    for group, source in GROUP_SOURCES.items():
        stage = stages[source]
        adapted, norms, row = group_diagnostic(stage, models[group], heads[source], *native_by_source[source])
        results['groups'][group] = dict(source=source, **row)
        record(f'{group}_adapted', stage, adapted)
        saved[f'{group}_correction_norms'] = norms.numpy()

    save_npz(directory / f'{split}_predictions.npz', **saved)
    write_json(directory / f'{split}_metrics.json', results)
    return {group: row['delta_vs_native']['mAP'] for group, row in results['groups'].items()}


def code_digests():
    return {'eval': sha256_file(Path(__file__)), 'inputs': sha256_file(Path(inputs.__file__)),
            'model': sha256_file(Path(model.__file__))}


def verify_seal(directory, smoke):
    seal = read(directory / 'validation_seal.json')
    if seal['code_sha256'] != code_digests() or set(seal['files']) != set(SEALED_FILES):
        raise ValueError('The global Validation seal differs from the current anchor code or file contract')
    if seal['previous_input_provenance'] != inputs.prior_provenance(smoke):
        raise ValueError('The locked previous TRAIN or Validation source identity changed')
    for name, digest in seal['files'].items():
        require_digest(directory / name, digest)


def fit_models(directory, training, heads, smoke):
    groups = dict(A=linear.heldout(training['equal90'], smoke), B=training['equal90'], C=training['full'])
    models, summary = {}, {}
    for group, stage in groups.items():
        source = GROUP_SOURCES[group]
        fitted, history = model.fit(stage, *heads[source], smoke=smoke)
        models[group] = fitted
        with torch.inference_mode():
            _, _, check = group_diagnostic(stage, fitted, heads[source])
            summary[group] = dict(source=source, images=len(stage.image_ids), people=len(stage.sample_ids),
                                  exposed_people=int(stage.exposure.sum()), training=history, **check)
    dest = directory / 'fit.pt'
    temporary = dest.with_suffix(f'.{os.getpid()}.tmp')
    torch.save({group: fitted.state_dict() for group, fitted in models.items()}, temporary)
    temporary.replace(dest)
    write_json(directory / 'fit.json', dict(task=0, seed=model.SEED, smoke=smoke, rank=model.RANK,
                                           delta_cap=model.DELTA_CAP, learning_rate=model.LEARNING_RATE,
                                           weight_decay=model.WEIGHT_DECAY,
                                           steps=model.SMOKE_STEPS if smoke else model.STEPS, groups=summary))
    return models


def run(split, smoke):
    directory = inputs.OUT / ('smoke' if smoke else 'formal')
    seal = directory / 'validation_seal.json'
    if split == 'val':
        if seal.exists():
            verify_seal(directory, smoke)
            print('Both Validation sources already sealed', flush=True)
            return
        directory.mkdir(parents=True, exist_ok=True)
        provenance = inputs.prior_provenance(smoke)
        training = inputs.load_stages('train', smoke)
        validation = inputs.load_stages('val', smoke)
        for source in linear.SOURCES:
            linear.assert_same_source(training[source].identity, validation[source].identity)
        heads = inputs.load_heads(training)
        models = fit_models(directory, training, heads, smoke)
        summary = report(directory, split, validation, heads, models)
        if provenance != inputs.prior_provenance(smoke):
            raise ValueError('The previous TRAIN or Validation provenance changed during the fit')
        write_json(seal, dict(code_sha256=code_digests(), previous_input_provenance=provenance,
                              files={name: sha256_file(directory / name) for name in SEALED_FILES}))
    else:
        verify_seal(directory, smoke)
        config = read(directory / 'fit.json')
        if config['smoke'] != smoke:
            raise ValueError('Requested Test mode differs from the sealed fit mode')
        test = inputs.load_stages('test', smoke, validation_seal_sha=sha256_file(seal))
        heads = inputs.load_heads(test)
        states = torch.load(directory / 'fit.pt', map_location='cpu', weights_only=True)
        if set(states) != set(GROUP_SOURCES):
            raise ValueError('Incomplete anchored fusion fit archive')
        models = {}
        for group, state in states.items():
            fitted = model.AnchorFusion(*heads[GROUP_SOURCES[group]])
            fitted.load_state_dict(state)
            models[group] = fitted.eval()
        summary = report(directory, split, test, heads, models)
    print(split, {'adapted_minus_same_cls_mAP': summary}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('val', 'test'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(args.split, args.smoke)
