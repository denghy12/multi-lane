"""Description of raw Full scores on identical TRAIN people with and without exposure.

Only current-task classes enter each AP computation. This is not cumulative Val/Test.
The full model and fold models also differ in the size of their training set.
"""
import sys
import numpy as np
from scripts.emotic.pcps_oof_eval import BASE,setup,gd,gf,scenes
from scripts.emotic.pcps_eval import batch_map

ARMS = ('A','B','C','D','Frozen')


def data(t,f):
    d = gf.load('train',t,f)
    def scores(s,w,b):
        return s.cls[s.score_rows,0].numpy().astype(float) @ w[0].T+b[0]
    v = {k:scores(s,*heads) for k,s,heads in scenes(d,'train',t,f)}
    for k,source in [('A','E'),('D','Q10'),('Frozen','Frozen')]:
        v[k] = scores(gf.view(d,source),d.w,d.b)
    return d.stage,np.stack([v[k] for k in ARMS])


def run(t):
    setup()
    s,z = data(t,-1)
    y = s.targets.numpy()
    held = np.full_like(z,np.nan)
    lookup = {v:i for i,v in enumerate(s.sample_ids)}
    parts = []
    for f in range(7):
        h,q = data(t,f)
        pos = [lookup[v] for v in h.sample_ids]
        np.testing.assert_array_equal(h.targets.numpy(),y[pos])
        assert np.isnan(held[:,pos]).all()
        held[:,pos] = q
        parts.append([batch_map(x,y[pos]) for x in (z[:,pos],q)])
    assert np.isfinite(held).all()
    a,b = np.mean(parts,axis=0)
    info = dict(task=t+1,methods=list(ARMS),people=len(y),images=len(s.image_ids),
                seen=batch_map(z,y).tolist(),oof=batch_map(held,y).tolist(),
                within_seen=a.tolist(),within_oof=b.tolist())
    out = BASE/'analysis'
    out.mkdir(parents=True,exist_ok=True)
    gd.write_json(out/f'train_task{t}.json',info)
    print('raw Full TRAIN audit',t,info,flush=True)


if __name__=='__main__':
    run(int(sys.argv[2]))
