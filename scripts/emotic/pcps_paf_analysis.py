"""Paired image-cluster bootstrap and attribution for the locked fusion experiment."""
import csv
import multiprocessing as mp

import numpy as np

from scripts.emotic.pcps_paf import ROOT, cap, groups, setup, verify, collect, TASK_SIZES
from scripts.emotic.pcps_eval import batch_map, CLASS_ORDER

REPORT = ROOT/'analysis'
STEPS = np.cumsum(TASK_SIZES)
CHUNKS, DRAWS = 20, 100
DATA = {}


def table(name, headers, rows):
    with (REPORT/name).open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(headers.split())
        writer.writerows(rows)


def metrics(a, y, rows):
    out = []
    for n in STEPS:
        ix = rows[y[rows, :n].any(1)]
        out.append(batch_map(a[:, ix, :n], y[ix, :n]))
    return np.array(out)


def replicate(args):
    split, block = args
    clusters, y, a = DATA[split]
    rng = np.random.default_rng(81217 + block)
    draws = []
    for _ in range(DRAWS):
        sample = rng.integers(len(clusters), size=len(clusters))
        rows = np.fromiter((r for i in sample for r in clusters[i]), dtype=np.int64)
        m = metrics(a, y, rows)
        draws.append(np.stack([m[-1], m.mean(axis=0)]))
    return np.stack(draws)


def run():
    setup()
    seal = verify()
    REPORT.mkdir(exist_ok=True)
    p, c, k = seal['primary'], seal['without'], seal['pure']
    assert (p, c, k) == ('mix_teacher_agree', 'text_0.1', 'teacher_agree')
    keys = ['E', p, c, k, 'Q10']
    compare = [(p, 'E'), (p, c), (c, 'E'), (k, 'E'), (p, 'Q10')]
    stage_rows, by_label, flow, slices = [], [], [], []
    for split in ('val', 'test'):
        z, meta, _ = collect(split)
        y, images = meta['targets'], meta['images']
        clusters = list(groups(images).values())
        res = cap.read(ROOT/split/'results.json')
        order = seal['test']
        # Recover the primary choices from the raw stored scores alone.
        delta = z['raw_Q10'] - z['raw_E']
        mask = delta * (z['teacher'] - z['E']) > 0
        np.testing.assert_allclose(z[k], z['E']+.5*mask*delta, atol=1e-9, rtol=0)
        np.testing.assert_allclose(z[p], .9*z[k]+.1*z['teacher'], atol=1e-9, rtol=0)
        np.testing.assert_allclose(z[c], .9*z['E']+.1*z['teacher'], atol=1e-9, rtol=0)
        a = np.stack([z[m] for m in keys])
        DATA[split] = clusters, y, a
        all_rows = metrics(a, y, np.arange(len(y)))
        for t, record in enumerate(res['stages']):
            np.testing.assert_allclose(all_rows[t], [record[m]['mAP'] for m in keys], atol=1e-6, rtol=0)
            stage_rows.append([split, t+1, STEPS[t], record['E']['samples'],
                               *[record[m]['mAP'] for m in order]])
        for j, name in enumerate(CLASS_ORDER):
            ap = batch_map(a[:, :, j:j+1], y[:, j:j+1])
            by_label.append([split, name, int(y[:, j].sum()), *ap, ap[1]-ap[0], ap[1]-ap[2]])
        multi = np.zeros(len(y), bool)
        for group in clusters:
            multi[group] = len(group) > 1
        for label, take in [('single', ~multi), ('multi', multi), ('face', meta['face']),
                            ('missing', ~meta['face']), ('all', np.ones(len(y), bool))]:
            keep = y[take].any(0)
            ap = batch_map(a[:, take][:, :, keep], y[take][:, keep])
            slices.append([split, label, int(take.sum()), int(keep.sum()), float(mask[take].mean()),
                           *ap, ap[1]-ap[0], ap[1]-ap[2]])
        for new, old in [('raw_Q10','raw_E'), ('fixed_Q10','fixed_E'), ('no_text_Q','no_text'),
                         ('direct_1','E'), ('gate_only','E'), ('same_weights','E'),
                         ('original_gate_Q10','E'), ('Q10','E'), (k,'E'), (p,c), (p,'E')]:
            v = z[new]-z[old]
            m = res['methods']
            flow.append([split, new, old, m[new]['last']-m[old]['last'], m[new]['avg']-m[old]['avg'],
                         m[new]['rank']['accuracy']-m[old]['rank']['accuracy'],
                         np.sqrt(np.mean(v**2)), np.sqrt(np.mean(v**2)/np.mean(delta**2)),
                         np.corrcoef(v.ravel(), delta.ravel())[0,1]])
        diff = z['private_1'] - z['E']
        print(split, len(clusters), len(images), 'aligned fraction', mask.mean(),
              'private energy fraction', np.sum(diff**2)/np.sum(delta**2), flush=True)
    fields = ' '.join(keys)
    table('stages.csv', 'split stage classes people '+' '.join(order), stage_rows)
    table('classes.csv', 'split class positives '+fields+' total_gain pcps_gain', by_label)
    table('slices.csv', 'split subset people classes agreement '+fields+' total_gain pcps_gain', slices)
    table('path.csv', 'split new base final_gain avg_gain rank_gain rms relative_rms correlation', flow)
    jobs = [(s,i) for i in range(CHUNKS) for s in ('test','val')]
    with mp.get_context('fork').Pool(20) as pool:
        outputs = pool.map(replicate, jobs, chunksize=1)
    rows = []
    for split in ('val','test'):
        draws = np.concatenate([a for job,a in zip(jobs,outputs) if job[0] == split])
        for first, second in compare:
            gain = draws[:, :, keys.index(first)] - draws[:, :, keys.index(second)]
            result = [split, first, second, len(gain), *np.percentile(gain, [2.5,97.5], axis=0).T.ravel()]
            print(*result, flush=True)
            rows.append(result)
    table('bootstrap.csv', 'split first second draws last_low last_high avg_low avg_high', rows)


if __name__ == '__main__':
    run()
