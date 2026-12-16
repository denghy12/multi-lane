"""Exercise every gate and the paired intervention on the real TRAIN smoke cache."""
from dataclasses import replace
import numpy as np
import torch

from scripts.emotic.pcps_capture import BASE, checked
from scripts.emotic.pcps_fit import ARMS, read_data, compose, prepare, gates, shared_pca
from scripts.emotic.pcps_eval import exchange, fixed_logits


def main():
    torch.set_num_threads(1)
    path = BASE/'smoke/capture.npz'
    checked(path)
    d = read_data('train', 0, archive_only=True)
    with np.load(path) as z:
        d.z = dict(z)
    a = d.stage
    n = len(d.z['ids'])
    np.testing.assert_array_equal(d.z['ids'], a.roster_ids[:n])
    np.testing.assert_array_equal(d.z['face_mask'],a.roster_reliable[:n])
    m = int(a.roster_inverse[n-1])+1
    assert sum(a.counts[:m]) == n
    active = a.score_rows < n
    d.stage = replace(a, cls=a.cls[:n], roster_reliable=a.roster_reliable[:n],
                      roster_inverse=a.roster_inverse[:n], score_rows=a.score_rows[active],
                      targets=a.targets[active], reliable=a.reliable[active], inverse=a.inverse[active],
                      branch_logits=a.branch_logits[active], image_ids=a.image_ids[:m],
                      sample_ids=a.sample_ids[active.numpy()], roster_ids=a.roster_ids[:n], counts=a.counts[:m])
    d.q = d.q[:n]
    for name, (_,_,mode) in ARMS.items():
        stage,heads = compose(d,name)
        g = gates.build(*(torch.from_numpy(a) for a in heads),1.)
        center,basis,_ = shared_pca(g.prepare(stage))
        g.pca_center.copy_(center)
        g.pca_basis.copy_(basis[:,:g.pca_basis.shape[1]])
        pre = prepare(stage,heads,g,d.q,mode)
        h = gates.train_prepared(pre,g,stage.targets,2)
        with torch.no_grad():
            pred,weights = g.forward_prepared(pre)
            assert torch.isfinite(pred).all() and pred.shape==stage.targets.shape
            assert np.isfinite(h['final_bce'])
            fixed = fixed_logits(stage,g)
            assert np.isfinite(fixed).all() and fixed.shape==tuple(pred.shape)
            if name=='F':
                zero,_ = compose(d,name,zero=True)
                assert torch.isfinite(g.forward_prepared(prepare(zero,heads,g,d.q,mode))[0]).all()
                # Use all roster members, independent of whether a person was
                # supervised at stage 1. No labels or metrics enter exchange.
                rows = torch.arange(n)
                rep = replace(stage,score_rows=rows,reliable=stage.roster_reliable,inverse=stage.roster_inverse)
                if any(len(set(stage.roster_inverse[stage.roster_reliable==b].tolist())) <
                       int((stage.roster_reliable==b).sum()) for b in (True,False)):
                    test = exchange(rep,heads,d.q,g,weights)
                    assert np.isfinite(test['swap']).all() and np.isfinite(test['swap_fixed']).all()
                    print('Swap pairs',len(test['pairs']))
        print('PASS',name,flush=True)
    print('TRAIN gate smoke passed',m,n,flush=True)


if __name__=='__main__':
    main()
