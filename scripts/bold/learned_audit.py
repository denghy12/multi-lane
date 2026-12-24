"""Reconstruct the selected gate predictions independently of the search readout."""
from dataclasses import replace

import numpy as np
import torch
from scripts.bold.learned import ROOT, STAGES, locked, load, teacher, prepare_pair, soften, write
from scripts.bold.learned_report import restored


@torch.no_grad()
def audit(t, ids, expected):
    stage, heads = load("formal",t,"full","val")
    m = restored(t,heads,True)
    np.testing.assert_array_equal(ids,stage.sample_ids)
    bank = teacher(t,"val")
    index = {name:i for i,name in enumerate(bank["ids"])}
    order = [index[n] for n in stage.roster_ids]
    step, temp = locked("text")
    roster = replace(stage, inverse=stage.roster_inverse, score_rows=torch.arange(len(order)))
    _, prepared = prepare_pair(roster, m, heads, soften(bank["q"][order],temp),"direct_soft",step)
    features = prepared.aligned[stage.score_rows]
    offsets = m.network(m._input(prepared)).reshape(-1,2,512)[stage.inverse]
    scores = torch.cat([torch.ones_like(offsets[:,:1]), offsets],dim=1)
    reliable = stage.reliable
    # Normalize the two reliable views alone when Face is absent. No fallback logits.
    weights = torch.zeros_like(scores)
    weights[reliable] = scores[reliable].softmax(1)
    weights[~reliable,:2] = scores[~reliable,:2].softmax(1)
    assert not torch.count_nonzero(weights[~reliable,2])
    torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:,0]),atol=1e-12,rtol=0)
    pooled = (weights*features).sum(1)
    reconstructed = ((pooled @ m.head_weights[0].T) + m.head_biases[0]).float().sigmoid().numpy()
    delta = float(np.max(np.abs(reconstructed-expected)))
    np.testing.assert_allclose(reconstructed,expected,atol=2e-7,rtol=0)
    # Measure learned variation across images with reliable faces, independent of the mask.
    sd = weights[reliable].std(dim=0,unbiased=False).mean(dim=1)
    assert (sd>0).all()
    return dict(task=t,checked=int(expected.size),max_abs=delta,
                suppressed_faces=int((~reliable).sum()), nonzero_suppressed_weights=0,
                mean_channel_sd_reliable=sd.tolist())


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with np.load(ROOT/"val_predictions.npz") as d:
        p = d["scores"][list(d["variants"]).index("selected")]
        ids = d["ids"]
    from multi_lane.track_a.runner import task_indices
    items = [audit(t,ids,p[:,list(task_indices(t))]) for t in STAGES]
    summary = dict(checked=sum(e["checked"] for e in items),max_abs=max(e["max_abs"] for e in items),
                   alpha=1.,nonzero_suppressed_weights=0)
    assert summary["checked"]==29978
    write(ROOT/"learned_audit.json", dict(summary=summary, stages=items))
    print(summary)
