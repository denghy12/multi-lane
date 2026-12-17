"""Probe how person-conditioned Full features interact with the frozen PAF.

Run smoke, val, lock, test in order. No optimization against evaluation labels.
"""
import argparse
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from multi_lane.track_a.runner import compute_metrics, TASK_SIZES
from scripts.emotic import guard_data as gd, guard_fit as gf, pcps_capture as cap
from scripts.emotic.pcps_eval import rank, groups

PRIOR = Path('../multi-lane-main-pcps-guard/output/pcps_guard/seed1/formal')
ROOT = Path('output/pcps_paf/seed1')
SEAL = ROOT / 'validation_seal.json'
INDEX = ('ids', 'images', 'targets', 'face')
CONTROLS = ('E', 'Q10', 'raw_E', 'raw_Q10', 'fixed_E', 'fixed_Q10', 'no_text',
            'no_text_Q', 'gate_only', 'same_weights', 'original_gate_Q10',
            'direct_1', 'private_1', 'common', 'teacher')
SCALES = (.5, 1, 2)
REG = (.5, 5.)
CONFIG = dict(seed=1, stages=list(TASK_SIZES), folds=7, correction=.003,
              scales=list(SCALES), ridge_trace_factors=list(REG),
              teacher_mix=[.1, .25, .4], criterion='mean of final and average validation mAP')


def setup():
    gd.init()
    gd.ROOT = gf.ROOT = cap.ROOT = PRIOR
    cap.require_digest(PRIOR/'folds.json', cap.read(PRIOR/'validation_seal.json')['folds.json'])
    ROOT.mkdir(parents=True, exist_ok=True)


def center(x, index):
    """Group the *complete* roster, before any evaluation mask or TRAIN scoring subset."""
    n = torch.bincount(index)
    total = x.new_zeros((len(n), x.size(1))).index_add_(0, index, x)
    return x - (total / n[:, None])[index]


def residual_fit(x, residual, wt, factor):
    """Same total weight per image. Regularize relative to mean feature variance."""
    wt = wt[:, None] / wt.sum()
    mu = (wt * x).sum(0)
    u = x - mu
    b = residual - (wt * residual).sum(0)
    cov = u.T @ (wt * u)
    penalty = cov.diag().mean().clamp_min(1e-15) * factor
    cov.diagonal().add_(penalty)
    coef = torch.linalg.solve(cov, u.T @ (wt * b))
    return mu, coef


def raw(d, g):
    return gf.prepare(d.stage, (d.w, d.b), g, d.q, 'none')


def train(t, g):
    # Use only the native OOF fixed mixture for the residual target. The existing
    # adaptive gate has seen TRAIN labels and is deliberately excluded here.
    parts, seen, ids, src = [], set(), set(), []
    for f in range(7):
        d = gf.load('train', t, f)
        s = d.stage
        assert seen.isdisjoint(s.image_ids) and ids.isdisjoint(s.sample_ids)
        seen.update(s.image_ids)
        ids.update(s.sample_ids)
        src.append(d.src)
        h = (gf.view(d, 'Q10').cls[:, 0].double() - s.cls[:, 0].double())[s.score_rows]
        base = raw(d, g).reference
        assert base.shape == s.targets.shape and base.shape[1] == TASK_SIZES[t]
        wt = torch.bincount(s.inverse)[s.inverse].double().reciprocal()
        parts.append((h, s.targets.double() - base.sigmoid(), wt))
    whole, labels = cap.scope('train', t, -1)
    assert seen == set(whole) and ids == set(labels)
    data = [torch.cat(a) for a in zip(*parts)]
    fits = {}
    for i, factor in enumerate(REG):
        mu, coef = residual_fit(*data, factor)
        fits['mu'] = mu.numpy()
        fits[f'r{i}'] = coef.numpy()
    path = ROOT / f'fit/task{t}.npz'
    cap.store(path, dict(task=t, sources=src, people=len(ids), images=len(seen),
                         config=CONFIG), **fits)
    print('OOF', t, len(ids), 'scored people', len(seen), 'originals', flush=True)


def load_gate(t):
    file = PRIOR/f'fit/task{t}.pt'
    cap.require_digest(file, cap.read(PRIOR/'validation_seal.json')[f'fit/task{t}.pt'])
    states = torch.load(file, map_location='cpu', weights_only=True)
    return gf.model_for(states['E']), gf.model_for(states['Q10'])


def compare_teacher(e, teacher, lam):
    return (1 - lam) * e + lam * teacher


def selective(e, original, no_text, teacher, delta):
    """Use per-person scores from this task only. Compare both complementary masks."""
    pred, controls = {}, {}
    directions = {'correction': e-no_text, 'teacher': teacher-e, 'fusion': e-original}
    for source, direction in directions.items():
        aligned = direction * delta > 0
        for route, mask in [('agree', aligned), ('other', ~aligned)]:
            change = .5 * delta * mask
            label = f'{source}_{route}'
            pred[label] = e + change
            controls[label] = 'E'
            pred['mix_' + label] = compare_teacher(e + change, teacher, .1)
            controls['mix_' + label] = 'text_0.1'
    pred['mix_half'] = compare_teacher(e+.5*delta, teacher, .1)
    controls['mix_half'] = 'text_0.1'
    return pred, controls


def candidates(e, delta, private, teacher, h, fit):
    """Return scores and the matched ablation without PCPS for each candidate."""
    pred, controls = {}, {}
    for scale in SCALES:
        for key, diff in [('direct', delta), ('private', private)]:
            name = f'{key}_{scale}'
            pred[name] = e + scale * diff
            controls[name] = 'E'
    for j in range(len(REG)):
        # Linearized logistic update, unit curvature 1/4.
        update = 4 * (h - fit['mu']) @ fit[f'r{j}']
        for scale in SCALES:
            name = f'ridge{j}_{scale}'
            pred[name] = e + scale * update
            controls[name] = 'E'
    for lam in CONFIG['teacher_mix']:
        alt = f'text_{lam}'
        pred[alt] = compare_teacher(e, teacher, lam)
        for key, diff in [('direct', delta), ('private', private)]:
            name = f'{alt}_{key}'
            pred[name] = pred[alt] + (1 - lam) * diff
            controls[name] = alt
    return pred, controls


def moments(x, z):
    x, z = x.flatten(), z.flatten()
    rho = ((x-x.mean()) @ (z-z.mean())) / max(1e-20, len(z)*x.std()*z.std())
    return dict(rms=float(np.sqrt(np.mean(x*x))), correlation=float(rho))


@torch.no_grad()
def stage(split, t, smoke=False):
    if split == 'test':
        lock = verify()
    elif SEAL.exists():
        raise RuntimeError('Validation sealed')
    g, qg = load_gate(t)
    if split == 'val' and not (ROOT/f'fit/task{t}.json').exists():
        train(t, g)
    path = ROOT/f'fit/task{t}.npz'
    trained = cap.checked(path)
    assert trained['config'] == CONFIG and trained['task'] == t
    fitsha = trained['sha256']
    with np.load(path) as a:
        fit = dict(a)
    d = gf.load(split, t)
    s, q = d.stage, gf.view(d, 'Q10')
    p = PRIOR/f'predictions/{split}/task{t}.npz'
    cap.checked(p)
    with np.load(p) as a:
        ref = {k: a[k] for k in (*INDEX, 'E', 'Q10', 'raw_E', 'raw_Q10',
                                 'original_gate_Q10', 'fixed_E', 'fixed_Q10')}
    np.testing.assert_array_equal(s.sample_ids, ref['ids'])
    np.testing.assert_array_equal(s.targets.numpy(), ref['targets'])
    np.testing.assert_array_equal(s.image_ids[s.inverse.numpy()], ref['images'])
    heads = d.w, d.b
    a, b = raw(d, g), gf.prepare(q, heads, g, d.q, 'none')
    ac, bc = (gf.prepare(u, heads, g, d.q, 'all') for u in (s, q))
    y, w = g.forward_prepared(ac)
    e = y.numpy()
    # Hold the numeric weights W fixed, not just the parameters generating W.
    r0, r1, r2 = [g._readout(u, w).numpy() for u in (a, b, bc)]
    original = g.forward_prepared(bc)[0].numpy()
    refit = qg.forward_prepared(bc)[0].numpy()
    for name, z in [('E', e), ('original_gate_Q10', original), ('Q10', refit)]:
        np.testing.assert_allclose(z, ref[name], atol=1e-9, rtol=0)
    h = q.cls[:, 0].double() - s.cls[:, 0].double()
    dz = h @ g.head_weights[0].T
    delta = dz[s.score_rows].numpy()
    np.testing.assert_allclose(delta, ref['raw_Q10']-ref['raw_E'], atol=1e-9, rtol=0)
    private = center(dz, s.roster_inverse)[s.score_rows].numpy()
    teacher = torch.logit(torch.as_tensor(d.q).double(), eps=1e-6)[s.score_rows].numpy()
    pred, controls = candidates(e, delta, private, teacher, h[s.score_rows].numpy(), fit)
    extra, refs = selective(e, ref['raw_E'], r0, teacher, delta)
    pred.update(extra)
    controls.update(refs)
    rows = s.inverse.numpy()
    mean_full = g.effective(w[s.inverse], s.reliable)[:, 0].mean(1).numpy()
    diag = {k: moments(v, delta) for k, v in {
        'delta': delta, 'private': private, 'gated': r1-r0, 'corrected_gated': r2-e,
        'text_change': e-r0, 'input_change': original-r2, 'fit_change': refit-original,
        'refit_total': refit-e, 'local': r0-ref['raw_E']}.items()}
    diag['full_weight'] = float(mean_full.mean())
    diag['multi'] = int((np.asarray(s.counts)[rows] > 1).sum())
    pred.update(ref, common=e+delta-private, no_text=r0, no_text_Q=r1,
                gate_only=e+(r1-r0), same_weights=r2, teacher=teacher)
    if split == 'test':
        pred = {k: pred[k] for k in (*INDEX, *lock['test'])}
    assert all(np.isfinite(v).all() for k, v in pred.items() if k not in INDEX)
    dest = ROOT / ('smoke' if smoke else split) / f'task{t}.npz'
    cap.store(dest, dict(controls=controls, diagnostics=diag, sources=d.src,
                         fit=fitsha, config=CONFIG), **pred)
    print(split, t, 'replayed E, Q10, original_gate_Q10, raw delta', flush=True)

def collect(split):
    parts, controls = {}, None
    for t in range(8):
        p = ROOT/split/f'task{t}.npz'
        rec = cap.checked(p)
        assert rec['config'] == CONFIG
        assert rec['fit'] == cap.checked(ROOT/f'fit/task{t}.npz')['sha256']
        with np.load(p) as f:
            if t == 0:
                meta = {k: f[k] for k in INDEX}
                parts = {k: [] for k in f if k not in INDEX}
                controls = rec['controls']
            assert controls == rec['controls']
            for k in INDEX:
                np.testing.assert_array_equal(meta[k], f[k])
            for k in parts:
                assert f[k].shape[1] == TASK_SIZES[t]
                parts[k].append(f[k])
    return {k: np.concatenate(v, axis=1) for k, v in parts.items()}, meta, controls


def report(split):
    scores, meta, controls = collect(split)
    y, images = meta['targets'], meta['images']
    history = []
    for t, n in enumerate(np.cumsum(TASK_SIZES)):
        keep = y[:, :n].any(1)
        labels = y[keep, :n]
        metrics = {k: asdict(compute_metrics(t, torch.from_numpy(z[keep, :n]).float().sigmoid(),
                                             torch.from_numpy(labels), .5))
                   for k, z in scores.items()}
        history.append(metrics)
    pairs = np.array([p for group in groups(images).values() for p in combinations(group, 2)])
    assert y.any(1).all()
    results = {}
    for k, z in scores.items():
        stages = [m[k]['mAP'] for m in history]
        results[k] = dict(last=stages[-1], avg=float(np.mean(stages)),
                          rank=rank(z, y, images, pairs), cf=history[-1][k]['cF1'],
                          of=history[-1][k]['oF1'])
    old = cap.read(PRIOR/f'predictions/{split}/prefix8.json')['methods']
    for k in ('E', 'Q10'):
        assert abs(results[k]['last'] - old[k]['final_mAP']) < 1e-6
        assert abs(results[k]['avg'] - old[k]['average_mAP']) < 1e-6
    cap.write_json(ROOT/split/'results.json', dict(methods=results, stages=history, controls=controls))
    print('method last avg rank cf of')
    for k in sorted(results, key=lambda x: value(results[x]), reverse=True):
        m = results[k]
        print(k, *(f'{a:.5f}' for a in (m['last'], m['avg'], m['rank']['accuracy'], m['cf'], m['of'])))


def value(row):
    return .5 * (row['last'] + row['avg'])


def manifest():
    files = [ROOT/'val/results.json']
    for folder in ('fit', 'val'):
        files += [ROOT/folder/f'task{t}.{ext}' for t in range(8) for ext in ('npz', 'json')]
    return {str(p.relative_to(ROOT)): gd.sha256_file(p) for p in files}


def lock():
    result = cap.read(ROOT/'val/results.json')
    m, controls = result['methods'], result['controls']
    # Select one overall route and a PCPS-only route without additional teacher mixing.
    primary = max(controls, key=lambda k: value(m[k]))
    pure = max((k for k in controls if controls[k] == 'E'), key=lambda k: value(m[k]))
    first = max((k for k in controls if k.startswith(('direct_', 'private_', 'ridge', 'text_'))),
                key=lambda k: value(m[k]))
    test = list(dict.fromkeys((*CONTROLS, primary, controls[primary], pure, first, controls[first], 'text_0.1')))
    payload = dict(initial=first, primary=primary, without=controls[primary], pure=pure, test=test,
                   config=CONFIG, files=manifest(), script=gd.sha256_file(Path(__file__)))
    if SEAL.exists():
        assert cap.read(SEAL) == payload
    else:
        cap.write_json(SEAL, payload)
    print('locked', primary, controls[primary], pure, gd.sha256_file(SEAL))


def verify():
    seal = cap.read(SEAL)
    assert seal['files'] == manifest() and seal['config'] == CONFIG
    cap.require_digest(Path(__file__), seal['script'])
    return seal


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('smoke', 'val', 'summary', 'lock', 'test', 'report'))
    parser.add_argument('task', type=int, nargs='?', choices=range(8))
    args = parser.parse_args()
    setup()
    if args.action == 'smoke':
        stage('val', 0, True)
    elif args.action == 'summary':
        report('val')
    elif args.action == 'lock':
        report('val')
        lock()
    elif args.action == 'report':
        verify()
        report('test')
    else:
        assert args.task is not None
        stage(args.action, args.task)
