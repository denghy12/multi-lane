"""Global inference calibration selected using TRAIN only. See run_tune.sh."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
import time

import numpy as np
from scipy.special import expit, logit
import torch
from multi_lane.track_a import runner as r
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.bold.capture import source, save_npz
from scripts.bold.data import VAL
from scripts.bold.fusion import Stage, gates, corrected, load, shared_pca, prepare_pair
from scripts.bold.report import replay
from scripts.bold.tune_capture import extra_file, ORIGINAL, OUT
from scripts.emotic.d9_cls_anchored_gate_model import Prepared

DEFAULT = (.003, 1., 1.)
PAIRS = [(0., 1.)] + [(s, temp) for s in (.0015, .003, .006, .012) for temp in (.5, 1., 2.)]
GRID = [(s, t, a) for s, t in PAIRS for a in (1., .5)]
BASE = GRID.index(DEFAULT)
FOLDS = tuple(range(7))
STAGES = tuple(range(8))
SIZES = np.cumsum(r.TASK_SIZES).tolist()
NAMES = ("last_mAP", "cF1", "oF1", "avg_mAP")
LOCK = OUT/"selection.json"


def teacher(t, split):
    with np.load(ORIGINAL/f"teachers/task{t}/{split}.npz") as f:
        bank = dict(f)
    data = source(split)
    np.testing.assert_array_equal(bank["ids"], data.sample_ids)
    np.testing.assert_array_equal(bank["slot"], data.folds)
    np.testing.assert_array_equal(bank["face"], data.face_reliable)
    assert bank["q"].shape == (len(data), len(r.task_indices(t)))
    assert np.isfinite(bank["q"]).all()
    return bank


def soften(q, multiplier):
    if multiplier == 1.:
        return q
    return expit(logit(np.clip(q, 1e-14, 1-1e-14))/multiplier)


def join_fit(parts):
    """Keep the per-image training weights and masks of the original gate."""
    shifts = np.cumsum([0] + [len(a.image_means) for a in parts[:-1]])
    fields = {key: torch.cat([getattr(a, key) for a in parts])
              for key in ("aligned", "reference", "image_means", "face_fraction", "score_reliable")}
    fields["score_inverse"] = torch.cat([a.score_inverse + int(i) for a, i in zip(parts, shifts)])
    return Prepared(**fields)


def eval_roster(t, f, stage):
    """Join complete rosters from the old positive-image capture and the new inference."""
    data = source("train")
    path = extra_file(t, f)
    record = read(path.with_suffix(".json"))
    assert record["checkpoint"] == stage.identity["checkpoint"]
    assert record["sha256"] == sha256_file(path)
    with np.load(path) as extra:
        names = np.r_[stage.roster_ids, extra["ids"]]
        features = torch.cat([stage.cls, torch.from_numpy(extra["cls"])])
    where = np.flatnonzero(data.folds == f)
    ids = np.array(data.sample_ids)[where]
    np.testing.assert_array_equal(np.sort(ids), np.sort(names))
    index = {key:i for i, key in enumerate(names)}
    order = torch.tensor([index[key] for key in ids])
    image_ids, owners, counts = np.unique(np.array(data.images)[where], return_inverse=True, return_counts=True)
    owners = torch.from_numpy(owners)
    reliable = torch.tensor(np.asarray(data.face_reliable)[where])
    y = torch.tensor([[j in data.targets[i] for j in r.task_indices(t)] for i in where])
    np.testing.assert_array_equal(ids[y.any(1).numpy()], stage.sample_ids)
    return Stage(features[order], reliable, owners, torch.arange(len(ids)), y, reliable, owners,
                 None, image_ids, ids, ids, counts, record), where


@torch.no_grad()
def predict(stage, heads, model, q, configs):
    """Recompute the input and the gate after correction. Alpha mixes masked readouts."""
    assert np.array_equal(stage.roster_ids, stage.sample_ids)
    assert len(q) == len(stage.sample_ids)
    probs = {}
    for step, temp in dict.fromkeys((s, t) for s, t, a in configs):
        _, prepared = prepare_pair(stage, model, heads, soften(q, temp), "direct_soft", step)
        model.alpha = 1.
        learned = model.forward_prepared(prepared)[0]
        for s, t, alpha in configs:
            if (s,t) != (step,temp):
                continue
            z = learned if alpha == 1. else prepared.reference + alpha*(learned-prepared.reference)
            assert torch.isfinite(z).all()
            probs[s,t,alpha] = z.float().sigmoid().numpy()
    return np.stack([probs[k] for k in configs])


def build(heads):
    return gates.build(*(torch.from_numpy(h) for h in heads), 1.)


def gate_proxy(t, f, bank, smoke, *, train_step=.003):
    # Each fold's head is frozen and excluded its movies during visual training.
    held, heads = load("formal", t, f"fold{f}", "train")
    model = build(heads)
    parts, targets, raw = [], [], []
    data = source("train")
    keep_ids = set()
    for other in FOLDS:
        if other == f:
            continue
        stage, native = load("formal", t, f"fold{other}", "train")
        assert not keep_ids.intersection(stage.sample_ids)
        keep_ids.update(stage.sample_ids)
        parts.append(corrected(stage, model, native, bank, other, train_step))
        targets.append(stage.targets)
        raw.append(model.prepare(stage))
    assert keep_ids == {data.sample_ids[i] for i in data.people(t, f)[0]}
    assert not keep_ids.intersection(held.roster_ids)
    center, basis, _ = shared_pca(join_fit(raw))
    model.pca_center.copy_(center)
    model.pca_basis.copy_(basis[:, :model.pca_basis.shape[1]])
    hist = gates.train_prepared(join_fit(parts), model, torch.cat(targets), 2 if smoke else 100)
    return held, heads, model.eval(), hist["final_bce"]


def worker_init():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def screen_one(job):
    t, f, smoke = job
    t0 = time.monotonic()
    bank = teacher(t, "train")
    held, heads, model, loss = gate_proxy(t, f, bank, smoke)
    all_rows, where = eval_roster(t, f, held)
    configs = [DEFAULT, (.006, .5, .5)] if smoke else GRID
    p = predict(all_rows, heads, model, bank["q"][where], configs)
    # Independently run the original inference at the default setting.
    base = corrected(all_rows, model, heads, bank, f)
    with torch.no_grad():
        old = model.forward_prepared(base)[0].float().sigmoid().numpy()
    np.testing.assert_array_equal(p[configs.index(DEFAULT)], old)
    if not smoke:
        save_npz(OUT/f"screen/fold{f}/task{t}.npz", ids=all_rows.sample_ids, scores=p,
                 targets=all_rows.targets.numpy(), grid=np.array(GRID))
    return t, f, len(where), round(loss, 6), round(time.monotonic()-t0, 2)


def evaluate(p, truth, all_people=False):
    assert p.shape == truth.shape and truth.shape[1] == 26 and truth.dtype == np.bool_
    stages = []
    for width in SIZES:
        y = truth[:, :width]
        mask = np.ones(len(y), bool) if all_people else y.any(1)
        score = replay(p[mask, :width], y[mask])
        stages.append([int(mask.sum()), *score])
    return np.array([*stages[-1][1:], float(np.mean([s[1] for s in stages]))]), stages


def objective(v):
    return (v[..., 0]+v[..., 3])*.5


def pick(means):
    # Favor the unmodified deployment on a tie.
    best = int(np.argmax(objective(means)))
    return best if objective(means[best]) > objective(means[BASE])+1e-9 else BASE


def screen_summary():
    folds = []
    data = source("train")
    assert len(set(data.movies)) == 105
    assert len(set(zip(data.movies, data.folds))) == 105
    for f in FOLDS:
        scores, targets = [], []
        idx = np.flatnonzero(data.folds == f)
        for task in STAGES:
            with np.load(OUT/f"screen/fold{f}/task{task}.npz") as z:
                np.testing.assert_array_equal(z["ids"], np.asarray(data.sample_ids)[idx])
                np.testing.assert_array_equal(z["grid"], GRID)
                scores.append(z["scores"])
                targets.append(z["targets"])
        y = np.column_stack(targets)
        np.testing.assert_array_equal(y, [[c in data.targets[i] for c in range(26)] for i in idx])
        folds.append([evaluate(p, y)[0] for p in np.concatenate(scores, 2)])
    return np.stack(folds)


def select():
    assert not LOCK.exists(), "Selection already frozen"
    scores = screen_summary()
    means = scores.mean(0)
    n = pick(means)
    stability = [pick(np.delete(scores, f, axis=0).mean(0)) for f in FOLDS]
    with (OUT/"candidates.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(["step", "temperature_factor", "alpha", *NAMES, "mean_last_avg", "wins_vs_default",
                    "chosen", *[f"fold{f}_objective" for f in FOLDS]])
        for i in np.argsort(-objective(means)):
            by_fold = objective(scores[:,i])
            w.writerow([*GRID[i], *means[i], objective(means[i]),
                        int((by_fold>objective(scores[:,BASE])).sum()), int(i == n), *by_fold])
    info = dict(split="train", selection="mean across movie folds of (last_mAP + avg_mAP)/2",
                grid=GRID, default=DEFAULT, selected=GRID[n], fold_scores=scores.tolist(),
                winner_without_each_fold=[GRID[i] for i in stability],
                candidate_sha256=sha256_file(OUT/"candidates.csv"))
    write(LOCK, info)
    print("TRAIN locked", GRID[n], means[n], "default", means[BASE], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "search", "confirm"))
    action = parser.parse_args().action
    worker_init()
    if action == "smoke":
        print(screen_one((0, 0, True)), flush=True)
    elif action == "search":
        if LOCK.exists():
            raise RuntimeError("Existing selection. Run confirm to replay it.")
        jobs = [(t, f, False) for t in (3,0,1,2,5,4,7,6) for f in FOLDS]
        with ProcessPoolExecutor(max_workers=28, mp_context=get_context("spawn"),
                                 initializer=worker_init) as pool:
            for result in pool.map(screen_one, jobs):
                print("TRAIN", result, flush=True)
        select()
    else:
        from scripts.bold.tune_report import confirm
        confirm()


if __name__ == "__main__":
    main()
