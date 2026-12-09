"""Replay frozen Task 0 CLS scores for a fixed menu of channel-wise adjustments."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as first
from scripts.emotic import d9_cls_gate_eight_eval as eight
from scripts.emotic import d9_pca_width_fit as fit
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cls_anchored_gate_model import CLS_DIM, OFFSET_CAP, RANK
from scripts.emotic.d9_pca_width_swap import read_borrowed
from scripts.emotic.d9_viewclip_swap import paired_donors


WIDTH_DIR = Path('../multi-lane-main-d9-pca-width-eight/output/d9_pca_width_eight/seed1/formal')
EIGHT_DIR = Path('../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/formal')
TRAIN_DIR = Path('../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/formal')


@torch.inference_mode()
def candidate_gates(model):
    """Each nonzero action changes one view's log-odds across channels relative to Full."""
    basis = model.channel_basis
    if basis.shape != (2, RANK, CLS_DIM) or not torch.isfinite(basis).all():
        raise ValueError('Unexpected archived channel basis')
    names, offsets = ['fixed'], [basis.new_zeros(3, CLS_DIM)]
    for view, name in enumerate(('person', 'face'), start=1):
        for rank, vector in enumerate(basis[view - 1]):
            maximum = vector.abs().max()
            if maximum <= 0:
                raise ValueError('A candidate direction is identically zero')
            for sign, suffix in ((1, 'plus'), (-1, 'minus')):
                delta = torch.zeros_like(offsets[0])
                delta[view] = sign * OFFSET_CAP * (vector / maximum)
                offsets.append(delta)
                names.append(f'{name}_direction{rank + 1}_{suffix}')
    gates = (model.log_prior + torch.stack(offsets)).softmax(dim=1)
    torch.testing.assert_close(gates.sum(dim=1), torch.ones_like(gates[:, 0]), rtol=0, atol=1e-12)
    return np.asarray(names), gates


def _read_task(split, eight_dir, train_dir):
    if split == 'train':
        require_digest(train_dir / 'train.npz', read(train_dir / 'validation_seal.json')['files']['train.npz'])
        return first.read_stage(train_dir, 'train', smoke=False)
    if split not in ('val', 'test'):
        raise ValueError('Expected train, val, or test')
    seal = eight_dir / 'validation_seal.json'
    if split == 'val':
        require_digest(eight_dir / 'val.npz', read(seal)['files']['val.npz'])
    checksum = sha256_file(seal) if split == 'test' else None
    block, final = eight.read_capture(eight_dir, split, max(eight.TASKS), False, checksum)
    del final
    native, _ = eight.capture.read_native(split, 0)
    # The archived eight-task evaluation applies head 0 at the final frozen checkpoint,
    # then scores exactly the Task 0 people and their own original-image rosters.
    return eight.select_stage(replace(block, cls=block.cls[:, 0]), native, split, smoke=False)[1]


def _smoke_subset(stage, limit):
    if limit is None or limit >= len(stage.image_ids):
        return stage
    if limit < 1:
        raise ValueError('max_images must be positive')
    # Keep whole originals spread across the archive, including any unscored people.
    selected = np.linspace(0, len(stage.image_ids) - 1, num=limit, dtype=np.int64)
    index = np.full(len(stage.image_ids), -1, dtype=np.int64)
    index[selected] = np.arange(len(selected))
    roster_owner = index[stage.roster_inverse.numpy()]
    scored_owner = index[stage.inverse.numpy()]
    keep_roster, keep_scored = roster_owner >= 0, scored_owner >= 0
    old_to_new = np.cumsum(keep_roster) - 1
    return replace(stage, cls=stage.cls[keep_roster], roster_ids=stage.roster_ids[keep_roster],
                   roster_reliable=stage.roster_reliable[keep_roster],
                   roster_inverse=torch.from_numpy(roster_owner[keep_roster]),
                   image_ids=stage.image_ids[selected], counts=stage.counts[selected],
                   sample_ids=stage.sample_ids[keep_scored], reliable=stage.reliable[keep_scored],
                   inverse=torch.from_numpy(scored_owner[keep_scored]), targets=stage.targets[keep_scored],
                   branch_logits=stage.branch_logits[keep_scored],
                   score_rows=torch.from_numpy(old_to_new[stage.score_rows.numpy()[keep_scored]]))


def _verify_evaluation(stage, width_dir, split, fixed, own, subset):
    file = width_dir / f'{split}_predictions/task0.npz'
    require_digest(file, read(width_dir / f'{split}_metrics.json')['stages'][0]['prediction_sha256'])
    with np.load(file, allow_pickle=False) as saved:
        rows = np.isin(saved['sample_ids'], stage.sample_ids) if subset else slice(None)
        ids = saved['image_ids']
        images = np.isin(ids, stage.image_ids) if subset else slice(None)
        for reference, observed in (
            (ids[images], stage.image_ids), (saved['sample_ids'][rows], stage.sample_ids),
            (ids[saved['inverse'][rows]], stage.image_ids[stage.inverse.numpy()]),
            (saved['reliable'][rows], stage.reliable.numpy()), (saved['labels'][rows], stage.targets.numpy())
        ):
            np.testing.assert_array_equal(reference, observed)
        fixed_dif = fixed - saved['fixed_anchor'][rows]
        own_dif = own - saved['pca128'][rows]
    np.testing.assert_allclose(fixed_dif, 0, atol=1e-9, rtol=0)
    np.testing.assert_allclose(own_dif, 0, atol=1e-8, rtol=0)
    return dict(archived_fixed=float(np.abs(fixed_dif).max()), archived_pca128=float(np.abs(own_dif).max()))


@torch.inference_mode()
def load_split(split, *, width_dir=WIDTH_DIR, eight_dir=EIGHT_DIR, train_dir=TRAIN_DIR, max_images=None):
    width_dir, eight_dir, train_dir = map(Path, (width_dir, eight_dir, train_dir))
    signed = read(width_dir / 'validation_seal.json')['files']
    for file in ('fit/task0.pt', 'fit/task0.json'):
        require_digest(width_dir / file, signed[file])
    model = fit.load_models(width_dir, 0)[128]
    fit_info = read(width_dir / 'fit/task0.json')['identity']
    if (fit_info['mode'] != 'formal' or fit_info['source_seal'] != sha256_file(eight_dir / 'validation_seal.json')
            or fit_info['train_sha256'] != read(train_dir / 'validation_seal.json')['files']['train.npz']):
        raise ValueError('The 128D formal model and replay sources do not match')
    stage = _smoke_subset(_read_task(split, eight_dir, train_dir), max_images)
    prepared = model.prepare(stage)
    names, gates = candidate_gates(model)
    n_images = len(stage.image_ids)
    logits = np.stack([model._readout(prepared, gate.expand(n_images, -1, -1)).numpy() for gate in gates], axis=1)
    fixed = logits[:, 0]
    native = first.native_reference(stage, (model.head_weights, model.head_biases)).numpy()
    np.testing.assert_allclose(fixed, native, atol=1e-9, rtol=0)
    parity = dict(native_fixed=float(np.abs(fixed - native).max()))
    # Changing Face alone has no effect after dropping Face and renormalizing the remaining views.
    no_face = ~stage.reliable.numpy()
    for action in np.flatnonzero(np.char.startswith(names, 'face_')):
        np.testing.assert_allclose(logits[no_face, action], fixed[no_face], atol=1e-10, rtol=0)
        logits[no_face, action] = fixed[no_face]
    donors, _, movable = paired_donors(stage)
    own_and_swaps = np.stack([x.numpy() for x in read_borrowed(model, prepared, donors)])
    if not np.isfinite(logits).all() or not np.isfinite(own_and_swaps).all():
        raise ValueError('Non-finite classification logits')
    if split in ('val', 'test'):
        parity.update(_verify_evaluation(stage, width_dir, split, fixed, own_and_swaps[0], max_images is not None))
    return dict(image_ids=stage.image_ids, sample_ids=stage.sample_ids, inverse=stage.inverse.numpy(),
                reliable=stage.reliable.numpy(), labels=stage.targets.numpy(), counts=stage.counts,
                scored_counts=np.bincount(stage.inverse.numpy(), minlength=n_images),
                roster_reliable=stage.roster_reliable.numpy(), action_names=names, action_weights=gates.numpy(),
                logits=logits,
                pca128=own_and_swaps[0], pca128_swaps=own_and_swaps[1:], swap_donors=donors[1:],
                movable_images=int(movable), parity=parity)
