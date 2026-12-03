"""Original-image selector features and out-of-fold targets for the 17 Task 0 actions."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from scripts.emotic import d9_oracle_source as oracle
from scripts.emotic import d9_pca_width_fit as prior
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_oracle_metrics import image_means


ORACLE_DIR = Path('../multi-lane-main-d9-shared-action-oracle/output/d9_shared_action_oracle/seed1/formal')
FOLDS = 5
SMOKE_IMAGES = 100


@torch.no_grad()
def menu_logits(model, prepared):
    names, gates = oracle.candidate_gates(model)
    size = len(prepared.image_means)
    logits = np.stack([model._readout(prepared, gate.expand(size, -1, -1)).numpy()
                       for gate in gates], axis=1)
    np.testing.assert_allclose(logits[:, 0], prepared.reference.numpy(), atol=1e-9, rtol=0)
    missing = ~prepared.score_reliable.numpy()
    for action in np.flatnonzero(np.char.startswith(names, 'face_')):
        np.testing.assert_allclose(logits[missing, action], logits[missing, 0], atol=1e-10, rtol=0)
        logits[missing, action] = logits[missing, 0]
    return names, logits


def losses_by_image(logits, labels, inverse, counts):
    signs = np.where(labels == 1, -1., 1.)
    people = np.logaddexp(0., signs[:, None, :] * logits).mean(2)
    return image_means(people, inverse, counts)


def read_source(split, smoke):
    """Check exact full-fit replay and take a whole-image subset only for smoke."""
    stage = oracle._read_task(split, oracle.EIGHT_DIR, oracle.TRAIN_DIR)
    stage = oracle._smoke_subset(stage, SMOKE_IMAGES if smoke else None)
    model = prior.load_models(oracle.WIDTH_DIR, 0)[128]
    lock = read(ORACLE_DIR / 'train_lock.json')
    require_digest(oracle.WIDTH_DIR / 'fit/task0.pt', lock['model_sha256'])
    require_digest(ORACLE_DIR / 'candidate_weights.npz', lock['menu_sha256'])
    prepared = model.prepare(stage)
    names, gates = oracle.candidate_gates(model)
    with np.load(ORACLE_DIR / 'candidate_weights.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(names, saved['action_names'])
        np.testing.assert_array_equal(gates.numpy(), saved['action_weights'])
    _, logits = menu_logits(model, prepared)
    inverse = stage.inverse.numpy()
    scored_counts = np.bincount(inverse, minlength=len(stage.image_ids))
    labels = stage.targets.numpy()
    image_loss = losses_by_image(logits, labels, inverse, scored_counts)
    predictions = ORACLE_DIR / f'{split}_predictions.npz'
    require_digest(predictions, read(ORACLE_DIR / f'{split}_summary.json')['prediction_sha256'])
    with np.load(predictions, allow_pickle=False) as old:
        image_rows = np.isin(old['image_ids'], stage.image_ids)
        rows = image_rows[old['inverse']]
        roster_rows = np.repeat(image_rows, old['roster_n'])
        for value, historical in (
            (stage.image_ids, old['image_ids'][image_rows]), (stage.counts, old['roster_n'][image_rows]),
            (scored_counts, old['scored_n'][image_rows]), (stage.sample_ids, old['sample_ids'][rows]),
            (stage.image_ids[inverse], old['person_image_ids'][rows]),
            (stage.roster_reliable.numpy(), old['roster_reliable'][roster_rows]),
            (stage.reliable.numpy(), old['reliable'][rows]), (labels, old['labels'][rows]),
        ):
            np.testing.assert_array_equal(value, historical)
        np.testing.assert_allclose(logits, old['logits'][rows], atol=1e-10, rtol=0)
        np.testing.assert_allclose(image_loss, old['image_loss'][image_rows], atol=1e-12, rtol=0)
        archive = dict(image_ids=stage.image_ids, inverse=inverse, logits=logits, image_loss=image_loss,
                       person_image_ids=stage.image_ids[inverse], sample_ids=stage.sample_ids, labels=labels,
                       reliable=stage.reliable.numpy(), roster_n=stage.counts, scored_n=scored_counts,
                       roster_reliable=stage.roster_reliable.numpy(), image_action=old['image_action'][image_rows],
                       action_names=names, pca128=old['pca128'][rows])
    return model, prepared, archive


def similarity_to_seed(basis, seed_basis):
    """Check identity/sign against the label-independent initialization in each view."""
    a = F.normalize(basis.detach(), dim=-1)
    b = F.normalize(seed_basis.detach(), dim=-1)
    similarity = a @ b.transpose(1, 2)
    diagonals = torch.diagonal(similarity, dim1=1, dim2=2)
    expected = torch.arange(similarity.size(1)).expand(similarity.size(0), -1)
    if not torch.equal(similarity.abs().argmax(2), expected) or not (diagonals > 0).all():
        raise ValueError('Fold action identity/sign has drifted from common initial directions')
    cross = similarity.abs().clone()
    torch.diagonal(cross, dim1=1, dim2=2).zero_()
    return dict(diagonals=diagonals.tolist(), min_diagonal=float(diagonals.min()),
                max_off_diagonal=float(cross.max()))


def load_train(smoke=False):
    model, prepared, archive = read_source('train', smoke)
    counts = archive['scored_n']
    labels = archive['labels']
    owners = archive['inverse']
    image_ids = archive['image_ids']
    rng = np.random.default_rng(prior.old.SEED)
    folds = np.empty(len(image_ids), dtype=np.int64)
    folds[rng.permutation(len(folds))] = np.arange(len(folds)) % FOLDS
    oof_logits = np.full_like(archive['logits'], np.nan)
    oof_gains = np.full_like(archive['image_loss'], np.nan)
    fold_data, diagnostics = [], []
    steps = 5 if smoke else 100
    for slot in range(FOLDS):
        held = folds == slot
        train, train_rows = prepared.subset(torch.from_numpy(~held))
        center, basis, _ = prior.shared_pca(train)
        fold_model = prior.initialize(128, model.head_weights, model.head_biases, center, basis)
        initial_basis = fold_model.channel_basis.detach().clone()
        stage = SimpleNamespace(targets=torch.from_numpy(labels)[train_rows], inverse=train.score_inverse,
                                image_ids=image_ids[~held])
        print(f'Fitting candidate directions on {len(stage.image_ids)} originals, fold {slot + 1}/{FOLDS}', flush=True)
        prior.train_gate(fold_model, train, stage, 0, steps)
        names, logits = menu_logits(fold_model, prepared)
        np.testing.assert_array_equal(names, archive['action_names'])
        current = losses_by_image(logits, labels, owners, counts)
        gains = current[:, :1] - current
        oof_logits[held[owners]] = logits[held[owners]]
        oof_gains[held] = gains[held]
        diag = similarity_to_seed(fold_model.channel_basis, initial_basis)
        diag.update(fold=slot, train_images=int((~held).sum()), held_images=int(held.sum()),
                    steps=steps, gain_mean=float(gains[held, 1:].mean()))
        # Final-menu comparison is descriptive. Only the seed basis fixes the action labels.
        a = F.cosine_similarity(fold_model.channel_basis.detach(), model.channel_basis.detach(), dim=2)
        diag['cosine_to_final_directions'] = a.tolist()
        diagnostics.append(diag)
        fold_data.append(dict(held=held, x=fold_model._input(prepared).detach().numpy(), gains=gains))
    full_identity = similarity_to_seed(model.channel_basis, initial_basis)
    if not np.isfinite(oof_logits).all() or not np.isfinite(oof_gains).all():
        raise ValueError('Missing held-image scores or gain targets')
    oof_loss = losses_by_image(oof_logits, labels, owners, counts)
    np.testing.assert_allclose(oof_loss[:, :1] - oof_loss, oof_gains, atol=1e-12, rtol=0)
    return dict(image_ids=image_ids, archive=archive, x=model._input(prepared).detach().numpy(),
                action_names=archive['action_names'], gains=oof_gains, folds=folds, fold_data=fold_data,
                oof_logits=oof_logits, diagnostics=dict(folds=diagnostics, final_identity=full_identity))


def load_eval(split, smoke=False):
    if split not in ('val', 'test'):
        raise ValueError('Evaluation requires val or test')
    model, prepared, archive = read_source(split, smoke)
    return dict(image_ids=archive['image_ids'], x=model._input(prepared).detach().numpy(),
                archive=archive, action_names=archive['action_names'])
