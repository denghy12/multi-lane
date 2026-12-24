"""BoLD learned-only search. No fixed prediction enters the optimizer or readout."""
import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.bold.fusion import load, shared_pca, corrected, prepare_pair
from scripts.bold.tune import (
    FOLDS, STAGES, NAMES, source, eval_roster, teacher, join_fit, soften, evaluate,
    objective, read, write, save_npz, sha256_file, worker_init, OUT as PRIOR)
from scripts.emotic.d9_unrestricted_gate_model import UnrestrictedGate
from scripts.emotic.d9_cls_anchored_gate_model import Prepared

ROOT = Path("output/bold_learned/seed1")
BASE_PAIR = (.003, 1.)
PREVIOUS = (.006, .5)
BASE_GATE = (32, 16, .003, 100)
PAIRS = list(product((.0015,.003,.0045,.006,.009,.012,.015,.018,.024),
                     (.35,.5,.75,1.,1.25,1.5,2.)))
STOPS = (25,50,100,150)
GATES = list(product((16,32,64), (8,16,32), (.001,.003,.006), STOPS))
TASKS = (3,0,1,2,5,4,7,6)


def build(heads, width=32, hidden=16, *, alpha=1.):
    if alpha != 1.:
        raise ValueError("Only learned fusion is allowed")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        m = UnrestrictedGate(*(torch.from_numpy(h) for h in heads), variant="full_one")
        if (width,hidden) != (32,16):
            m.pca_basis = m.pca_basis.new_zeros((512,width))
            torch.manual_seed(1)
            m.network = nn.Sequential(
                nn.Linear(3*width+1, hidden, dtype=torch.float64), nn.GELU(),
                nn.Linear(hidden, 1024, dtype=torch.float64))
            nn.init.zeros_(m.network[-1].weight)
            nn.init.zeros_(m.network[-1].bias)
    return m


def pure(p, device="cpu"):
    # Prepared.reference is used by historical ablations. Explicitly discard it.
    return Prepared(p.aligned.to(device), p.score_reliable.to(device),
                    p.score_inverse.to(device), p.image_means.to(device),
                    p.face_fraction.to(device), None)


def readout(m, data, inputs):
    """Mask per person before the softmax to avoid dividing by vanishing mass."""
    if not getattr(m, "mask_first", False):
        gate, _ = m._gate(inputs, len(inputs))
        return m._readout(data, gate)
    relative = m.network(inputs).reshape(len(inputs),2,512)
    logits = torch.cat((torch.ones_like(relative[:,:1]), relative), dim=1)
    logits = logits[data.score_inverse]
    face = logits[:,2:].masked_fill(~data.score_reliable[:,None,None], -torch.inf)
    weights = torch.cat((logits[:,:2],face),dim=1).softmax(1)
    return F.linear((weights*data.aligned).sum(1), m.head_weights[0], m.head_biases[0])


def predict(model, data):
    assert type(model) is UnrestrictedGate and data.reference is None
    with torch.no_grad():
        z = readout(model, data, model._input(data))
        return z.float().sigmoid()


def trajectory(m, train, y, lr, stops):
    assert type(m) is UnrestrictedGate and train.reference is None
    inputs = m._input(train)
    images = len(inputs)
    counts = torch.bincount(train.score_inverse.cpu(), minlength=images).to(inputs.device)
    assert (counts>0).all() and len(y) == len(train.aligned)
    weights = (counts[train.score_inverse].double()*images).reciprocal()
    opt = torch.optim.AdamW(m.network.parameters(), lr=lr, weight_decay=.01, foreach=False)
    for step in range(1, max(stops)+1):
        opt.zero_grad(set_to_none=True)
        out = readout(m, train, inputs)
        loss = (F.binary_cross_entropy_with_logits(out, y, reduction="none").mean(1)*weights).sum()
        loss.backward()
        opt.step()
        if step in stops:
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            yield step, float(loss.detach())


def init(heads, pca, width=32, hidden=16):
    center, basis = pca
    model = build(heads, width, hidden)
    model.pca_center.copy_(center)
    model.pca_basis.copy_(basis[:, :width])
    return model


def fold_data(t, f):
    data = source("train")
    bank = teacher(t, "train")
    held, heads = load("formal", t, f"fold{f}", "train")
    model = build(heads)
    train, raw, y, ids = [], [], [], []
    for other in FOLDS:
        if other == f:
            continue
        part, native = load("formal", t, f"fold{other}", "train")
        train.append(corrected(part, model, native, bank, other))
        raw.append(model.prepare(part))
        y.append(part.targets)
        ids.extend(part.sample_ids)
    assert sorted(ids)==sorted(data.sample_ids[i] for i in data.people(t,f)[0])
    assert not set(ids).intersection(held.roster_ids)
    pca = shared_pca(join_fit(raw))[:2]
    rows, where = eval_roster(t, f, held)
    assert not set(ids).intersection(rows.sample_ids)
    assert np.all(bank["slot"][where] == f)
    return heads, pca, pure(join_fit(train)), torch.cat(y).double(), rows, bank["q"][where]


def adjust(stage, heads, model, q, pair):
    step, temp = pair
    assert np.array_equal(stage.roster_ids, stage.sample_ids)
    _, out = prepare_pair(stage, model, heads, soften(q,temp), "direct_soft", step)
    return pure(out)


def file(phase,t,f):
    return ROOT/("gate_masked" if phase=="gate" else phase)/f"fold{f}"/f"task{t}.npz"


def check_prior(scores, pairs, rows, t, f):
    # Compare only alpha=1 rows, with no historical rankings used for selection.
    with np.load(PRIOR/f"screen/fold{f}/task{t}.npz") as old:
        np.testing.assert_array_equal(old["ids"], rows.sample_ids)
        np.testing.assert_array_equal(old["targets"], rows.targets.numpy())
        grid = old["grid"].tolist()
        for p in (BASE_PAIR, PREVIOUS):
            i = grid.index([*p,1.])
            np.testing.assert_array_equal(scores[pairs.index(p)], old["scores"][i])


def correction_job(job):
    t, f, small = job
    tic = monotonic()
    dest = file("text",t,f)
    if not small and dest.exists():
        return "reusing", t, f
    heads, pca, data, y, rows, q = fold_data(t, f)
    model = init(heads, pca)
    for _, loss in trajectory(model, data, y, .003, [100]):
        pass
    pairs = [BASE_PAIR,PREVIOUS] if small else PAIRS
    scores = np.stack([predict(model,adjust(rows, heads, model, q, p)).numpy() for p in pairs])
    check_prior(scores, pairs, rows, t, f)
    if not small:
        save_npz(dest, ids=rows.sample_ids, scores=scores, grid=np.asarray(pairs),
                 targets=rows.targets.numpy(), alpha=np.array(1.))
    return "text",t,f,len(rows.sample_ids),round(loss,5),round(monotonic()-tic,2)


def fold_scores(job):
    phase, f = job
    data = source("train")
    assert len(set(data.movies)) == len(set(zip(data.movies,data.folds))) == 105
    idx = np.flatnonzero(data.folds == f)
    grid = PAIRS if phase=="text" else GATES
    blocks, ys = [], []
    for t in STAGES:
        with np.load(file(phase,t,f)) as z:
            assert float(z["alpha"]) == 1.
            if phase == "gate":
                assert bool(z["mask_first"]) and str(z["lock"])==sha256_file(lock_file("text"))
            np.testing.assert_array_equal(z["grid"], grid)
            np.testing.assert_array_equal(z["ids"],np.asarray(data.sample_ids)[idx])
            blocks.append(z["scores"])
            ys.append(z["targets"])
    truth = np.column_stack(ys)
    np.testing.assert_array_equal(truth, [[j in data.targets[i] for j in range(26)] for i in idx])
    values = np.concatenate(blocks, 2)
    assert np.isfinite(values).all() and values.min()>=0 and values.max()<=1
    return np.stack([evaluate(p,truth)[0] for p in values])


def lock_file(phase):
    return ROOT/f"{phase}_selection.json"


def locked(phase):
    info = read(lock_file(phase))
    assert info["alpha"]==1 and info["split"]=="train"
    assert info["csv_sha256"]==sha256_file(ROOT/f"{phase}.csv")
    if phase == "gate":
        assert info["correction_lock"] == sha256_file(lock_file("text"))
    return tuple(info["chosen"])


def select(phase):
    assert phase in ("text","gate") and not lock_file(phase).exists()
    grid, default, names = ((PAIRS,BASE_PAIR,["step","temperature_factor"]) if phase=="text" else
                            (GATES,BASE_GATE,["pca","hidden","lr","steps"]))
    with ProcessPoolExecutor(max_workers=7, mp_context=get_context("spawn"),
                             initializer=worker_init) as pool:
        folds = np.stack(list(pool.map(fold_scores, [(phase,f) for f in FOLDS])))
    means = folds.mean(0)
    values = objective(means)
    by_fold = objective(folds)
    base = grid.index(default)
    best = int(np.argmax(values))
    if values[best]<=values[base]+1e-9:
        best = base
    omission = [grid[int(np.argmax(np.delete(by_fold,f,axis=0).mean(0)))] for f in FOLDS]
    path = ROOT/f"{phase}.csv"
    with path.open("w") as stream:
        w = csv.writer(stream)
        w.writerow([*names,"alpha",*NAMES,"objective","fold_wins","selected",*[f"fold{f}" for f in FOLDS]])
        for i in np.argsort(-values):
            w.writerow([*grid[i],1.,*means[i],values[i],int((by_fold[:,i]>by_fold[:,base]).sum()),
                        int(i==best),*by_fold[:,i]])
    write(lock_file(phase),dict(phase=phase,alpha=1.,split="train",seed=1,default=default,
          chosen=grid[best], chosen_metrics=means[best].tolist(), default_metrics=means[base].tolist(),
          leave_one_fold_out=omission,csv_sha256=sha256_file(path),
          correction_lock=None if phase=="text" else sha256_file(lock_file("text"))))
    print("TRAIN locked",phase,locked(phase),means[best],"base",means[base],flush=True)


if __name__=="__main__":
    act = argparse.ArgumentParser()
    act.add_argument("action",choices=("smoke","text","select_gate"))
    action=act.parse_args().action
    worker_init()
    if action=="smoke":
        print(correction_job((0,0,True)))
    elif action=="text":
        assert not lock_file("text").exists()
        with ProcessPoolExecutor(max_workers=28, mp_context=get_context("spawn"),
                                 initializer=worker_init) as pool:
            for result in pool.map(correction_job,[(t,f,False) for t in TASKS for f in FOLDS]):
                print(result,flush=True)
        select("text")
    else:
        select("gate")
