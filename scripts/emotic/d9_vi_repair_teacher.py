"""Train image-disjoint V-I teachers and calibrate without the outer fold."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from multi_lane.track_a.openai_clip_loader import sha256_file
from multi_lane.track_a.runner import task_indices
from scripts.emotic.d9_a_eight_eval import read, require_digest
from scripts.emotic.d9_cocoer_vi_teacher import TRAINING, VocabularyHead, prototype_loss
from scripts.emotic.d9_k7_consistent_fit import K7, FOLD_REPO, TEXT
from scripts.emotic.d9_prob_channel_capture import read_label_rows
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.d9_vi_repair_capture import ROOT, PRIOR, FEATURES, claim_gpu, context
from scripts.emotic.evaluate_d9_relation import write_json
from scripts.emotic.run_d9_relation_training import save_atomic

# D and E use identical weights. H isolates same-image negatives from G.
VARIANTS = {'C': 'prior', 'D': 'full', 'E': 'full', 'F': 'views',
            'G': 'align', 'H': 'extra'}
ALIGN_WEIGHT = .1
FITS = ROOT / 'teachers'


class PersonTeacher(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.projection = nn.Linear(512, 512, bias=False)
        nn.init.orthogonal_(self.projection.weight)
        self.ffn = nn.Sequential(nn.Linear(1537, 256), nn.GELU(), nn.Linear(256, 128),
                                 nn.GELU(), nn.Linear(128, classes))

    def project(self, x):
        views = x[:, :-1].reshape(-1, 3, 512)
        mask = x[:, -1:]
        mapped = self.projection(views)
        return torch.cat((mapped[:, :2].flatten(1), mapped[:, 2]*mask, mask), dim=1)

    def forward(self, x):
        return self.ffn(self.project(x))


def model_for(kind, classes):
    if kind in ('prior', 'full'):
        return VocabularyHead(512, classes)
    return PersonTeacher(classes)


def projection_loss(model, x, y, text, supervised):
    if isinstance(model, VocabularyHead):
        return prototype_loss(model.projection(x), text)
    mapped = model.project(x)
    combined = mapped[:, :-1].reshape(-1, 3, 512).sum(1) / (2 + mapped[:, -1:])
    loss = prototype_loss(combined, text)
    if supervised:
        similarity = F.normalize(combined, dim=1) @ text.T
        loss = loss + ALIGN_WEIGHT * F.binary_cross_entropy_with_logits(10 * similarity, y)
    return loss


def classification_loss(logits, labels, negative_weight=1.):
    if negative_weight == 1.:
        return F.binary_cross_entropy_with_logits(logits, labels)
    weights = torch.where(labels == 0, negative_weight, 1.)
    return F.binary_cross_entropy_with_logits(logits, labels, weight=weights)


def fit_model(kind, vectors, targets, text, device, epochs, *, negative_weight=1.):
    torch.manual_seed(TRAINING['seed'])
    generator = torch.Generator().manual_seed(TRAINING['seed'])
    model = model_for(kind, targets.shape[1]).to(device)
    x, y, text = [a.to(device) for a in (vectors, targets, text)]
    for project, layer, lr in [(True, model.projection, TRAINING['projection_lr']),
                               (False, model.ffn, TRAINING['ffn_lr'])]:
        optimizer = torch.optim.AdamW(layer.parameters(), lr=lr, betas=(.9, .96),
                                      weight_decay=TRAINING['weight_decay'])
        for _ in range(epochs):
            total = torch.zeros((), device=device)
            order = torch.randperm(len(y), generator=generator).to(device)
            for rows in order.split(TRAINING['batch_size']):
                optimizer.zero_grad(set_to_none=True)
                if project:
                    loss = projection_loss(model, x[rows], y[rows], text, kind in ('align','extra'))
                else:
                    loss = classification_loss(model(x[rows]), y[rows], negative_weight)
                total += loss.detach()
                loss.backward()
                optimizer.step()
            if not torch.isfinite(total):
                raise ValueError('Nonfinite V-I loss')
        model.projection.requires_grad_(False)
    return model.eval().cpu()


def temperature(logits, labels):
    # A single scalar per task. T=1 is a candidate including at the boundary.
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if z.shape != y.shape or not z.size or not np.isfinite(z).all():
        raise ValueError('Invalid calibration cohort')
    def objective(t):
        return float(np.logaddexp(0., np.where(y, -z, z) / t).mean())
    solution = minimize_scalar(objective, bounds=(1., 10.), method='bounded')
    return float(min((1., solution.x, 10.), key=objective))


def inputs(data, kind, split, *, features=FEATURES):
    owners = np.repeat(np.arange(len(data['counts'])), data['counts'])
    full = data['vectors'][owners]
    if kind in ('prior', 'full'):
        return torch.from_numpy(full)
    path = features/f'{split}.npz'
    require_digest(path, read(path.with_suffix('.json'))['sha256'])
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ids'], data['ids'])
        crops = saved['crops']
    np.testing.assert_array_equal(crops[~data['face'],1], 0.)
    return torch.from_numpy(np.column_stack((full, crops.reshape(len(full), -1), data['face'])))


def prepare():
    FEATURES.mkdir(parents=True, exist_ok=True)
    data = context('train')
    manifest = read(K7/'folds.json')
    signed = read(K7/'eight/validation_seal.json')['inputs']
    if manifest['n_folds'] != 7 or manifest['seed'] != 1:
        raise ValueError('Expected the original seven folds')
    owner = np.repeat(data['image_ids'], data['counts'])
    slots = {image: f['fold'] for f in manifest['folds'] for image in f['holdout_images']}
    if len(slots) != sum(len(f['holdout_images']) for f in manifest['folds']):
        raise ValueError('Image belongs to multiple held-out folds')
    fold = np.array([slots[name] for name in owner])
    index = {person: i for i, person in enumerate(data['ids'])}
    for task in range(8):
        task_meta = K7/'fit'/f'task{task}.json'
        require_digest(task_meta, signed[f'fit/task{task}.json'])
        sources = read(task_meta)['identity']['sources']
        require_digest(K7/'folds.json', sources[str((K7/'folds.json').relative_to(FOLD_REPO))])
        cohort = manifest['tasks'][str(task)]
        rows = np.array([index[p] for p in cohort['all_score_ids']])
        selected = np.isin(owner, cohort['all_image_ids'])
        for f in manifest['folds']:
            held = f['task_holdouts'][str(task)]['holdout_images']
            np.testing.assert_array_equal(np.unique(owner[selected & (fold == f['fold'])]), sorted(held))
        labels = read_label_rows('train', task_indices(task))
        y = np.zeros((len(owner), len(task_indices(task))), dtype=np.float32)
        # Unknown labels are never used as negative examples.
        annotated = np.array([p in labels for p in data['ids']])
        for row in np.flatnonzero(selected & annotated):
            y[row] = labels[data['ids'][row]][1]
        np.testing.assert_array_equal(np.flatnonzero(y.any(1)), np.sort(rows))
        extra = np.flatnonzero(selected & annotated & ~y.any(1))
        prior = TEXT/'fit'/f'task{task}.npz'
        require_digest(prior, read(PRIOR/'teacher'/f'task{task}.json')['cohort'])
        with np.load(prior, allow_pickle=False) as old:
            prior_rows = np.array([index[p] for p in old['ids']])
            np.testing.assert_array_equal(y[prior_rows], old['labels'])
            groups = dict(zip(old['images'], old['image_folds']))
            prior_fold = np.array([groups.get(i, -1) for i in owner])
            np.testing.assert_array_equal(prior_fold[prior_rows], old['person_fold'])
        save_npz(FITS/f'cohort{task}.npz', rows=rows, y=y, extra=extra, fold=fold,
                 prior_rows=prior_rows, prior_fold=prior_fold)
        print('cohort', task, len(rows), 'prior', len(prior_rows), 'extra', len(extra), flush=True)


@lru_cache(maxsize=1)
def training_inputs(local):
    data = context('train')
    return inputs(data, 'views' if local else 'full', 'train'), torch.from_numpy(data['text'])


def cohort(task, kind):
    with np.load(FITS/f'cohort{task}.npz', allow_pickle=False) as data:
        rows = data['prior_rows'] if kind == 'prior' else data['rows']
        if kind == 'extra':
            rows = np.concatenate((rows, data['extra']))
        fold = data['prior_fold'] if kind == 'prior' else data['fold']
        return rows, fold, torch.from_numpy(data['y'])


def fit_part(job):
    kind, task, outer, smoke = job
    dest = FITS/('smoke' if smoke else kind)/f'task{task}'/f'fold{outer}.pt'
    meta = dest.with_suffix('.json')
    params = dict(kind=kind, task=task, outer=outer, smoke=smoke, training=TRAINING,
                  code=sha256_file(Path(__file__)), cohort=sha256_file(FITS/f'cohort{task}.npz'),
                  full=sha256_file(PRIOR/'features/train.npz'))
    if kind not in ('prior', 'full'):
        params['crops'] = sha256_file(FEATURES/'train.npz')
    if kind == 'prior':
        original = PRIOR/'teacher'/f'task{task}.pt'
        require_digest(original, read(original.with_suffix('.json'))['weights'])
        params['old_weights'] = sha256_file(original)
    if meta.exists():
        saved = read(meta)
        if saved['params'] != params:
            raise ValueError(f'Incompatible existing teacher {meta}')
        require_digest(dest, saved['sha256'])
        return
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    x, text = training_inputs(kind not in ('prior', 'full'))
    text = text[list(task_indices(task))]
    rows, fold, y = cohort(task, kind)
    train = rows[fold[rows] != outer]
    if outer == -1:
        train = rows
    held = np.flatnonzero(fold == outer)
    epochs = 1 if smoke else TRAINING['epochs']
    device, lock = claim_gpu()
    try:
        def train_on(ix):
            return fit_model(kind, x[ix], y[ix], text, device, epochs)
        if kind == 'prior':
            model = model_for(kind, y.shape[1])
            state = torch.load(original, map_location='cpu', weights_only=True)
            model.load_state_dict(state[str(outer)])
            model.eval()
        else:
            model = train_on(train)
        # The calibrator for an outer holdout cannot use even an indirect
        # prediction from a teacher that has seen labels from that holdout.
        scale = 1.
        inner = None
        if outer >= 0:
            inner = (outer + 1) % (3 if kind == 'prior' else 7)
            validation = train[fold[train] == inner]
            fit = train[fold[train] != inner]
            if not len(fit) or np.isin(held, train).any():
                raise ValueError('Invalid nested training split')
            calibrator = train_on(fit)
            with torch.no_grad():
                scale = temperature(calibrator(x[validation]).numpy(), y[validation].numpy())
        with torch.no_grad():
            logits = model(x[held]) if len(held) else torch.empty((0, y.shape[1]))
        save_atomic(dest, dict(state=model.state_dict(), logits=logits))
        write_json(meta, dict(params=params, sha256=sha256_file(dest), inner=inner,
                              temperature=scale, train=len(train), held=len(held), device=str(device)))
        print(kind, task, outer, len(train), device, 'T', round(scale,3),
              round(time.monotonic()-start,1), 's', flush=True)
    finally:
        if lock is not None:
            lock.close()


def assemble(kind, task):
    rows, fold, y = cohort(task, kind)
    data = context('train')
    logits = np.full(y.shape, np.nan, dtype=np.float64)
    temp = np.ones((len(y), 1))
    files = {}
    for outer in range(-1, 3 if kind == 'prior' else 7):
        path = FITS/kind/f'task{task}'/f'fold{outer}.pt'
        record = read(path.with_suffix('.json'))
        require_digest(path, record['sha256'])
        files[str(outer)] = sha256_file(path.with_suffix('.json'))
        logits[fold == outer] = torch.load(path, weights_only=True, map_location='cpu')['logits'].numpy()
        temp[fold == outer] = record['temperature']
    if not np.isfinite(logits).all() or (fold[rows] < 0).any():
        raise ValueError('Incomplete cross-fitted scores')
    scale = temperature(logits[rows], y[rows].numpy())
    temp[fold == -1] = scale
    if kind == 'prior':
        path = PRIOR/'teacher'/f'task{task}.npz'
        require_digest(path, read(path.with_suffix('.json'))['probabilities'])
        with np.load(path, allow_pickle=False) as old:
            np.testing.assert_array_equal(old['ids'], data['ids'])
            np.testing.assert_allclose(expit(logits), old['q'], atol=2e-5, rtol=0)
    for arm, source in VARIANTS.items():
        if source != kind:
            continue
        path = ROOT/arm/'teacher'/f'task{task}.npz'
        q = expit(logits if arm == 'D' else logits/temp)
        save_npz(path, ids=data['ids'], face=data['face'], slot=fold, q=q)
        write_json(path.with_suffix('.json'), dict(task=task, arm=arm, kind=kind, folds=files,
                   temperature=1. if arm == 'D' else scale, people=len(rows), sha256=sha256_file(path)))
        print('assembled', arm, task, len(rows), 'T', round(scale, 4), flush=True)


def train_q(arm, task):
    path = ROOT/arm/'teacher'/f'task{task}.npz'
    require_digest(path, read(path.with_suffix('.json'))['sha256'])
    with np.load(path, allow_pickle=False) as data:
        return {p: i for i, p in enumerate(data['ids'])}, data['face'], data['q'], data['slot']


@torch.inference_mode()
def deploy(arm, task, x):
    meta = read(ROOT/arm/'teacher'/f'task{task}.json')
    kind = VARIANTS[arm]
    path = FITS/kind/f'task{task}'/'fold-1.pt'
    require_digest(path.with_suffix('.json'), meta['folds']['-1'])
    require_digest(path, read(path.with_suffix('.json'))['sha256'])
    model = model_for(kind, len(task_indices(task)))
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state'])
    return expit(model.eval()(x).numpy().astype(np.float64) / meta['temperature'])


def train_all(kinds, workers):
    tasks = (3, 0, 1, 4, 5, 7, 2, 6)
    jobs = [(kind, t, fold, False) for t in tasks for kind in kinds
            for fold in range(-1, 3 if kind == 'prior' else 7)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fit_part, jobs):
            pass
    for kind in kinds:
        for task in range(8):
            assemble(kind, task)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'smoke', 'full', 'local'))
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare()
    elif args.phase == 'smoke':
        fit_part(('full', 6, 0, True))
    else:
        train_all(('prior', 'full') if args.phase == 'full' else ('views', 'align', 'extra'), args.workers)
