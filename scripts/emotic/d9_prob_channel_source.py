"""Rebuild Task 0 candidate directions from the current run's frozen branches."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.emotic import d9_cls_exposure_match as matching
from scripts.emotic import d9_pca_width_fit as width
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_action_gain_data import losses_by_image, menu_logits
from scripts.emotic.d9_cls_anchored_gate_eval import FORMAL_COUNTS, Stage
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_oracle_source import candidate_gates


def _even(values, size):
    if len(values) < size:
        raise ValueError(f'Need {size} originals but capture only provides {len(values)}')
    return values[np.linspace(0, len(values) - 1, size, dtype=int)]


def _native(cls, reliable, weights, biases):
    values = torch.einsum('nvd,vcd->ncv', cls.double(), weights.double()) + biases.double().T
    values[~reliable, :, 2] = 0.
    return values


def _read_stage(directory, split, smoke):
    path = directory / f'{split}.npz'
    meta = read(path.with_suffix('.json'))
    provenance = meta['identity']
    if provenance['task'] != 0 or provenance['split'] != split:
        raise ValueError(f'Wrong stage-one capture: {path}')
    require_digest(path, meta['sha256'])
    with np.load(path, allow_pickle=False) as src:
        return stage_from_arrays(src, split, smoke, dict(provenance, capture_sha256=meta['sha256']))


def stage_from_arrays(src, split, smoke, provenance):
    people, raw, face, keep, seen, y, logits, weights, biases = (
        src[k] for k in ('sample_ids', 'cls', 'reliability', 'score_mask', 'branch_seen',
                         'targets', 'raw_logits', 'head_weight', 'head_bias'))
    n = len(people)
    if (people.shape != (n,) or len(np.unique(people)) != n or raw.shape != (n, 3, 512)
            or any(v.shape != (n,) or v.dtype != np.bool_ for v in (face, keep, seen))
            or y.shape != (n, 5) or logits.shape != (n, 5, 3)
            or weights.shape != (3, 5, 512) or biases.shape != (3, 5)
            or not np.isin(y[keep], [0, 1]).all() or not np.isfinite(raw).all()
            or not np.isfinite(logits).all() or (split != 'train' and seen.any())):
        raise ValueError(f'Malformed fresh {split} arrays')
    originals = np.asarray([group_key(p, split) for p in people])
    images = np.unique(originals[keep])
    # All detectable roster members of every scored original participate in selection.
    rows = np.flatnonzero(np.isin(originals, images))
    order = rows[np.argsort(originals[rows], kind='stable')]
    owners = np.searchsorted(images, originals[order])
    np.testing.assert_array_equal(originals[order], images[owners])
    counts = np.bincount(owners, minlength=len(images))
    seen_counts = np.bincount(owners[seen[order]], minlength=len(images))
    if np.any((seen_counts != 0) & (seen_counts != counts)):
        raise ValueError('Branch exposure changes within an original')
    score_rows = np.flatnonzero(keep[order])
    if not smoke and (len(images), len(score_rows)) != FORMAL_COUNTS[split]:
        raise ValueError(f'Official Task 0 {split} cohort changed')
    cls, reliable = torch.from_numpy(raw[order]), torch.from_numpy(face[order])
    heads = torch.from_numpy(weights), torch.from_numpy(biases)
    calculated = _native(cls, reliable, *heads).numpy()
    native = logits[order].copy()
    native[~face[order], :, 2] = 0
    np.testing.assert_allclose(calculated, native, rtol=1e-5, atol=1e-5,
                               err_msg=f'Fresh Task CLS/native linear readout mismatch on {split}')
    ids = people[order]
    scored = order[score_rows]
    identity = dict(provenance, split=split, smoke=smoke,
                    max_abs_native_replay_error=float(np.abs(native - calculated).max()))
    stage = Stage(cls, reliable, torch.from_numpy(owners), torch.from_numpy(score_rows),
                  torch.from_numpy(y[scored].astype(np.float32)), reliable[score_rows],
                  torch.from_numpy(owners[score_rows]), torch.from_numpy(native[score_rows]),
                  images, ids[score_rows], ids, counts, identity)
    return stage, heads, seen[scored]


def build(smoke=False, capture_dir=None):
    """Fit all stage-two candidate directions in memory using this run's own TRAIN capture."""
    if capture_dir is None:
        raise ValueError('The current run must explicitly supply its fresh capture directory')
    directory = Path(capture_dir)
    stage, heads, exposure = _read_stage(directory, 'train', smoke)
    groups, match = matching.match_roles(stage, exposure)
    unseen = groups['unseen'].image_ids
    support = stage.image_ids[~np.isin(stage.image_ids, np.concatenate((unseen, groups['seen'].image_ids)))]
    if (not exposure[np.isin(stage.image_ids[stage.inverse.numpy()], support)].all()
            or exposure[np.isin(stage.image_ids[stage.inverse.numpy()], unseen)].any()):
        raise ValueError('Support and selector must contain only seen and unseen originals respectively')
    if smoke:
        support, unseen = _even(support, 160), _even(unseen, 50)
    elif (len(support), len(unseen)) != (3825, 496):
        raise ValueError(f'Unexpected formal fit/support pools: {len(support)}, {len(unseen)}')
    mask = np.isin(stage.image_ids, support)
    fixed = width.old.AnchorGate('fixed', *heads)
    prepared, people = fixed.prepare(stage).subset(torch.from_numpy(mask))
    center, basis, _ = width.shared_pca(prepared)
    model = width.initialize(128, *heads, center, basis)
    fit_stage = SimpleNamespace(targets=stage.targets[people], inverse=prepared.score_inverse,
                                image_ids=stage.image_ids[mask])
    steps = 5 if smoke else 100
    history = width.train_gate(model, prepared, fit_stage, 0, steps)
    model.requires_grad_(False).eval()
    model.capture_dir, model.smoke = directory, smoke
    model.branch_identity = stage.identity.copy()
    model.train_originals, model.unseen_ids = stage.image_ids, unseen
    names, _ = candidate_gates(model)
    meta = dict(seed=width.old.SEED, smoke=smoke, candidate_steps=steps, support_images=len(support),
                matched_pairs=len(unseen), candidate_fit=history, action_names=names.tolist(),
                matching=match['balance'], capture=stage.identity)
    return model, meta


@torch.no_grad()
def _candidates(model, cls, reliable, owners, images):
    raw = torch.as_tensor(cls, device='cpu')
    flags = torch.as_tensor(reliable, device='cpu')
    if flags.dtype != torch.bool or not torch.isfinite(raw).all():
        raise ValueError('Fresh finite CLS and boolean reliable-face flags required')
    owners = torch.as_tensor(owners, device='cpu')
    all_rows = SimpleNamespace(cls=raw, roster_reliable=flags, roster_inverse=owners,
                               score_rows=torch.arange(len(raw)), inverse=owners, image_ids=images)
    names, logits = menu_logits(model, model.prepare(all_rows))
    native = _native(raw, flags, model.head_weights, model.head_biases).numpy()
    return names, logits, native


def live_candidates(model, cls, reliable):
    """Run all candidates on one complete image roster without labels, IDs or a stored weight table."""
    return _candidates(model, cls, reliable, torch.zeros(len(cls), dtype=torch.long), [0])


def get_split(model, split, smoke=False):
    return block_from_stage(model, split, smoke, *_read_stage(model.capture_dir, split, smoke))


def block_from_stage(model, split, smoke, stage, heads, exposure):
    if split not in ('train', 'val', 'test') or smoke != model.smoke:
        raise ValueError(f'Unexpected split or run mode: {split}/{smoke}')
    for key in ('checkpoint_sha256', 'config_sha256', 'roles_sha256', 'source_path'):
        if stage.identity[key] != model.branch_identity[key]:
            raise ValueError(f'{split} and TRAIN do not use the same stage-one {key}')
    for from_capture, from_train in zip(heads, (model.head_weights, model.head_biases)):
        torch.testing.assert_close(from_capture.double(), from_train, atol=0, rtol=0)
    if split == 'train':
        selected = model.unseen_ids
        if exposure[np.isin(stage.image_ids[stage.inverse.numpy()], selected)].any():
            raise ValueError('A selector-training example was seen in stage one')
    else:
        if ({i.partition(':')[2] for i in stage.image_ids}
                & {i.partition(':')[2] for i in model.train_originals}):
            raise ValueError(f'TRAIN contains an original from {split}')
        selected = _even(stage.image_ids, 100) if smoke else stage.image_ids
    mask = np.isin(stage.image_ids, selected)
    np.testing.assert_array_equal(stage.image_ids[mask], np.sort(selected))
    part = matching._subset(stage, np.flatnonzero(mask))
    images, owners, score_rows = part.image_ids, part.roster_inverse.numpy(), part.score_rows.numpy()
    flags, cls = part.roster_reliable.numpy(), part.cls.numpy()
    names, all_logits, native = _candidates(model, cls, flags, owners, images)
    np.testing.assert_array_equal(part.roster_ids[score_rows], part.sample_ids)
    np.testing.assert_array_equal(owners[score_rows], part.inverse.numpy())
    np.testing.assert_array_equal(flags[score_rows], part.reliable.numpy())
    labels, logits, inverse = part.targets.numpy(), all_logits[score_rows], owners[score_rows]
    count = np.bincount(inverse, minlength=len(images))
    loss = losses_by_image(logits, labels, inverse, count)
    # Independently forward the largest complete roster to detect batch-dependent choices.
    rows = owners == np.argmax(part.counts)
    replay_names, replay, raw_replay = live_candidates(model, cls[rows], flags[rows])
    np.testing.assert_array_equal(replay_names, names)
    np.testing.assert_allclose(replay, all_logits[rows], atol=1e-9, rtol=0)
    np.testing.assert_allclose(raw_replay, native[rows], atol=1e-9, rtol=0)
    return dict(image_ids=images, roster_ids=part.roster_ids, roster_inverse=owners,
                roster_cls=cls, roster_n=part.counts, roster_reliable=flags,
                roster_logits=all_logits, roster_native_logits=native, score_rows=score_rows,
                logits=logits, labels=labels, inverse=inverse, sample_ids=part.sample_ids,
                reliable=flags[score_rows], scored_n=count, action_names=names,
                image_loss=loss, capture_identity=stage.identity)
