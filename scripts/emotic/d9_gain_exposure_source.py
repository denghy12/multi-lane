"""Prepare one independent equal90 action menu and the original matched exposure cohorts."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic import d9_cls_anchored_gate_eval as anchored
from scripts.emotic import d9_pca_width_fit as width
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_action_gain_data import losses_by_image, menu_logits
from scripts.emotic.d9_cls_linear_capture import read_native, source_path
from scripts.emotic.d9_image_gate_extract import group_key
from scripts.emotic.d9_oracle_source import candidate_gates
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.evaluate_d9_relation import VIEWS, write_json


CAPTURE = Path('../multi-lane-main-d9-cls-exposure/output/d9_cls_exposure/seed1/formal')
GROUPS = ('seen', 'unseen')


def sealed_files(split):
    seal = CAPTURE / 'validation_seal.json'
    if split != 'test':
        return read(seal)['files']
    manifest = read(CAPTURE / 'test_manifest.json')
    require_digest(seal, manifest['validation_seal_sha256'])
    return manifest['files']


def read_stage(split):
    signed = sealed_files(split)
    sidecar = CAPTURE / f'{split}.json'
    source = CAPTURE / f'{split}.npz'
    require_digest(sidecar, signed[sidecar.name])
    require_digest(source, signed[source.name])
    meta = read(sidecar)
    ident = meta['identity']
    if (meta['sha256'] != signed[source.name] or ident['source'] != 'equal90'
            or ident['split'] != split or ident['smoke'] or ident['task'] != 0
            or ident['probe'] != 'cls_exposure_raw' or tuple(meta['view_order']) != VIEWS
            or (meta['images'], meta['scored_people']) != anchored.FORMAL_COUNTS[split]
            or Path(ident['source_path']) != source_path('equal90')):
        raise ValueError(f'Unexpected equal90 capture identity: {split}')
    native, identity = read_native('equal90', split)
    for key in ('native_sha256', 'checkpoint_sha256', 'config_sha256', 'source_path'):
        if identity[key] != ident[key]:
            raise ValueError(f'Equal90 capture and native checkpoint disagree on {key}')
    require_digest(source_path('equal90') / 'train_image_roles.json', ident['roles_sha256'])
    with np.load(source, allow_pickle=False) as f:
        ids, n, roster, face, cls, ppl, y, reliable, logits = (
            f[k] for k in ('image_ids', 'counts', 'roster_ids', 'roster_reliable', 'cls', 'sample_ids',
                           'targets', 'reliable', 'branch_logits'))
        exposure = f['exposure'] if split == 'train' else None
    owners = np.repeat(np.arange(len(ids)), n)
    np.testing.assert_array_equal(ids[owners], [group_key(p, split) for p in roster])
    index = {p: i for i, p in enumerate(roster)}
    if len(index) != len(roster) or not np.array_equal(ids, np.unique(ids)):
        raise ValueError('Duplicate complete roster entries or invalid image order')
    rows = np.array([index[p] for p in ppl])
    inv = owners[rows]
    np.testing.assert_array_equal(reliable, face[rows])
    if len(np.unique(inv)) != len(ids) or len(np.unique(rows)) != len(rows):
        raise ValueError('Missing or duplicate scored people')
    if split == 'train':
        roles = read(source_path('equal90') / 'train_image_roles.json')
        actual = np.array([roles[i] for i in ids])
        if not np.isin(actual, ('fusion', 'branch')).all():
            raise ValueError('Unknown TRAIN role')
        np.testing.assert_array_equal(exposure, actual[inv] == 'branch')
        native_rows = ~exposure
    else:
        native_rows = slice(None)
    for name, field in [('sample_ids', ppl), ('targets', y), ('reliable', reliable)]:
        np.testing.assert_array_equal(native[name], field[native_rows])
    if split != 'train':
        np.testing.assert_array_equal(native['branch_logits'], logits)
    stage = anchored.Stage(*(torch.from_numpy(v) for v in
                              (cls, face, owners, rows, y.astype(np.float32), reliable, inv, logits)),
                           ids, ppl, roster, n, ident)
    return stage, exposure


def take_even(ids, size):
    return ids[np.linspace(0, len(ids) - 1, num=min(size, len(ids)), dtype=int)]


@torch.no_grad()
def make_block(model, stage, selected):
    keep = np.isin(stage.image_ids, selected)
    prepared, rows = model.prepare(stage).subset(torch.from_numpy(keep))
    names, logits = menu_logits(model, prepared)
    labels = stage.targets[rows].numpy()
    owners = prepared.score_inverse.numpy()
    counts = np.bincount(owners, minlength=int(keep.sum()))
    losses = losses_by_image(logits, labels, owners, counts)
    return dict(x=model._input(prepared).numpy(), image_ids=stage.image_ids[keep],
                action_names=names, logits=logits, labels=labels, inverse=owners,
                scored_n=counts, roster_n=stage.counts[keep], sample_ids=stage.sample_ids[rows.numpy()],
                reliable=stage.reliable[rows].numpy(), image_loss=losses, gains=losses[:, :1] - losses,
                roster_reliable=stage.roster_reliable[keep[stage.roster_inverse.numpy()]].numpy())


def training_indices(stage, exposure):
    signed = sealed_files('train')
    for file in ('match.json', 'match.npz'):
        require_digest(CAPTURE / file, signed[file])
    summary = read(CAPTURE / 'match.json')
    pairs = np.asarray([[item[f'{role}_image_id'] for role in GROUPS] for item in summary['pairs']])
    if pairs.shape != (496, 2) or np.unique(pairs).size != pairs.size:
        raise ValueError('Unexpected sealed original-image pairs')
    with np.load(CAPTURE / 'match.npz', allow_pickle=False) as manifest:
        for col, role in enumerate(GROUPS):
            selected = np.isin(stage.image_ids, pairs[:, col])
            rows = selected[stage.inverse.numpy()]
            np.testing.assert_array_equal(stage.image_ids[selected], np.sort(pairs[:, col]))
            np.testing.assert_array_equal(manifest[f'{role}_image_ids'], stage.image_ids[selected])
            np.testing.assert_array_equal(manifest[f'{role}_sample_ids'], stage.sample_ids[rows])
            if rows.sum() != 558 or (exposure[rows] != (role == 'seen')).any():
                raise ValueError(f'Unexpected {role} role or person count')
    support = ~np.isin(stage.image_ids, pairs)
    if support.sum() != 3825 or not exposure[support[stage.inverse.numpy()]].all():
        raise ValueError('Unexpected independent menu-fit pool')
    return pairs, stage.image_ids[support], summary['balance']


def build_train(out, smoke=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stage, exposure = read_stage('train')
    pairs, support, balance = training_indices(stage, exposure)
    if smoke:
        pairs, support = take_even(pairs, 50), take_even(support, 160)
    frozen_heads = anchored.load_heads(stage)
    base = width.old.AnchorGate('fixed', *frozen_heads)
    mask = np.isin(stage.image_ids, support)
    prep, people = base.prepare(stage).subset(torch.from_numpy(mask))
    center, basis, _ = width.shared_pca(prep)
    model = width.initialize(128, *frozen_heads, center, basis)
    fit_stage = SimpleNamespace(targets=stage.targets[people], inverse=prep.score_inverse,
                                image_ids=stage.image_ids[mask])
    steps = 5 if smoke else 100
    fit_info = width.train_gate(model, prep, fit_stage, 0, steps)
    state = out / 'common_menu.pt'
    tmp = state.with_suffix('.pt.tmp')
    torch.save(model.state_dict(), tmp)
    tmp.replace(state)
    names, weights = candidate_gates(model)
    archive = out / 'common_menu.npz'
    save_npz(archive, action_names=names, action_weights=weights.numpy(), support_images=support,
             seen_images=pairs[:, 0], unseen_images=pairs[:, 1])
    group = {}
    for col, role in enumerate(GROUPS):
        part = make_block(model, stage, pairs[:, col])
        paired = dict(zip(pairs[:, col], pairs[:, 1-col]))
        part['paired_ids'] = np.array([paired[key] for key in part['image_ids']])
        group[role] = part
    meta = dict(smoke=smoke, seed=1, support_images=len(support), matched_pairs=len(pairs),
                candidate_steps=steps, complete_match_balance=balance, action_names=names.tolist(),
                weights_sha256=sha256_file(state), menu_sha256=sha256_file(archive),
                match_sha256=sealed_files('train')['match.npz'], capture_identity=stage.identity,
                train_capture_sha256=sealed_files('train')['train.npz'], menu_fit=fit_info)
    write_json(out / 'source_lock.json', meta)
    return group, meta


def load_eval(out, split, smoke=False):
    if split not in ('val', 'test') or (smoke and split == 'test'):
        raise ValueError('Expected formal Validation/Test or smoke Validation')
    out = Path(out)
    lock = read(out / 'source_lock.json')
    if lock['smoke'] != smoke:
        raise ValueError('TRAIN source lock does not match requested run')
    state = out / 'common_menu.pt'
    require_digest(state, lock['weights_sha256'])
    require_digest(out / 'common_menu.npz', lock['menu_sha256'])
    stage, _ = read_stage(split)
    for field in ('checkpoint_sha256', 'config_sha256', 'roles_sha256', 'source_path'):
        if stage.identity[field] != lock['capture_identity'][field]:
            raise ValueError(f'TRAIN and evaluation use different {field}')
    weights = torch.load(state, map_location='cpu', weights_only=True)
    model = width.WidthGate(128, *anchored.load_heads(stage))
    for field in ('head_weights', 'head_biases', 'full_pseudoinverse', 'mix_weights'):
        torch.testing.assert_close(getattr(model, field), weights[field], atol=0, rtol=0)
    model.load_state_dict(weights)
    model.eval()
    names, gates = candidate_gates(model)
    with np.load(out / 'common_menu.npz', allow_pickle=False) as menu:
        np.testing.assert_array_equal(names, menu['action_names'])
        np.testing.assert_array_equal(gates.numpy(), menu['action_weights'])
        occupied = {p.partition(':')[2] for f in ('support_images', 'seen_images', 'unseen_images') for p in menu[f]}
        if any(p.partition(':')[2] in occupied for p in stage.image_ids):
            raise ValueError('Evaluation originals overlap TRAIN covariates')
    selected = take_even(stage.image_ids, 100) if smoke else stage.image_ids
    block = make_block(model, stage, selected)
    key = f'{split}_predictions.npz'
    require_digest(CAPTURE / key, sealed_files(split)[key])
    with np.load(CAPTURE / key, allow_pickle=False) as hist:
        images = np.isin(hist['image_ids'], selected)
        rows = images[hist['inverse']]
        np.testing.assert_array_equal(hist['image_ids'][images], block['image_ids'])
        np.testing.assert_array_equal(hist['sample_ids'][rows], block['sample_ids'])
        np.testing.assert_array_equal(hist['targets'][rows], block['labels'])
        np.testing.assert_array_equal(hist['reliable'][rows], block['reliable'])
        np.testing.assert_array_equal(hist['image_ids'][hist['inverse'][rows]], block['image_ids'][block['inverse']])
        np.testing.assert_allclose(hist['fixed_old_logits'][rows], block['logits'][:, 0], atol=1e-9, rtol=0)
    return block
