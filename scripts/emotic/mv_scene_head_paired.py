"""Image-paired intervals for the pre-head mean vs. the frozen full-method scores."""
from collections import defaultdict
from multiprocessing import get_context

import numpy as np
import torch

from scripts.emotic import multilane_mv_bootstrap as boot
from scripts.emotic.mv_scene_head import OUT, METHODS, archive, check, read, score, table


def check_pair_order(ids, y, z, names, reported):
    # Independent enumeration of all pairs with unequal binary targets.
    groups = defaultdict(list)
    for i, key in enumerate(ids):
        groups[key.rsplit('#person=', 1)[0]].append(i)
    checked = {}
    for img, rows in groups.items():
        if len(rows) < 2:
            continue
        cols = defaultdict(list)
        for k, a in enumerate(rows):
            for b in rows[k+1:]:
                for c in np.flatnonzero(y[a] != y[b]):
                    positive, negative = (a, b) if y[a,c] else (b, a)
                    cols[c].append(.5 + .5*np.sign(z[positive,c] - z[negative,c]))
        if cols:
            checked[img] = 100*np.mean([np.mean(v,dtype=np.float64) for v in cols.values()])
    assert sorted(checked) == names.tolist()
    np.testing.assert_allclose([checked[k] for k in names],reported,atol=1.e-10,rtol=0)


def summarize(split):
    root = OUT/split
    data = {r['method']:r for r in read(root/'summary.json')['rows']}
    with np.load(root/'task7.npz') as d, np.load(root/'ranks.npz') as ranks:
        images = np.unique(boot.blocks(d['ids']))
        assert ranks['methods'].tolist() == list(METHODS)
        a = ranks['scores'][:,[0,-1]]
        check_pair_order(d['ids'],d['y'],d['feature_scene'],ranks['images'],a[:,0])
    boot._GROUPS = len(images)
    boot._DATA.clear()
    for t in range(8):
        path = root/f'task{t}.npz'
        meta = read(path.with_suffix('.json'))
        check(path,meta['sha256'])
        with np.load(path) as d, np.load(archive(split,path.name)) as old:
            keys = boot.blocks(d['ids'])
            owner = np.searchsorted(images,keys)
            np.testing.assert_array_equal(images[owner],keys)
            np.testing.assert_array_equal(d['ids'],old['ids'])
            np.testing.assert_array_equal(d['y'],old['y'])
            prob = torch.from_numpy(d['feature_scene']).sigmoid().numpy()
            boot._DATA.append((owner,d['y'].astype(np.int32),np.stack([prob.T,old['ours'].T])))
    np.testing.assert_allclose(score(prob,boot._DATA[-1][1]),data['feature_scene']['Last'],atol=1.e-8,rtol=0)
    with get_context('fork').Pool(8) as pool:
        draws = np.stack(pool.map(boot.draw,np.random.SeedSequence(1).spawn(boot.N_MAP)))
    rng = np.random.default_rng(1)
    rank = np.stack([a[rng.integers(len(a),size=len(a))].mean(0) for _ in range(boot.N_RANK)])
    rows = []
    for key, values in [('Last',draws[:,0]), ('Avg',draws[:,1]), ('Ranking',rank)]:
        delta = data['ours'][key]-data['feature_scene'][key]
        lo,hi = np.quantile(values[:,1]-values[:,0],[.025,.975])
        rows.append(dict(split=split,contrast='ours - feature_scene',metric=key,delta=delta,
                         lo=lo,hi=hi,draws=len(values)))
    print(split, 'manual pair check passed', rows, flush=True)
    return rows


if __name__ == '__main__':
    torch.set_num_threads(2)
    table(OUT/'paired.csv',summarize('val')+summarize('test'))
