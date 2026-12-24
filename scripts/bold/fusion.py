"""Sevenfold visual-language repair G and paired BoLD Validation readout."""
import argparse
from dataclasses import asdict, replace

import numpy as np
import torch

from multi_lane.track_a import runner as r
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.bold.capture import capture_path, source
from scripts.bold.data import directory, VAL
from scripts.emotic import d9_oof_shrink_model as gates
from scripts.emotic.d9_cls_anchored_gate_eval import Stage
from scripts.emotic.d9_full_train_oof_fit import blank_capture, capture_rows
from scripts.emotic.d9_k7_consistent_fit import prepare_pair
from scripts.emotic.d9_pca_width_fit import shared_pca
from scripts.emotic.d9_summary_readout import save_npz
from scripts.emotic.run_d9_relation_training import save_atomic


def load(mode, t, arm, split):
    path = capture_path(mode, t, arm, split)
    meta = read(path.with_suffix(".json"))
    ckpt = directory(mode)/"branches"/arm/"compact_checkpoints"/f"task{t}.pth"
    if (meta["sha256"] != sha256_file(path) or meta["checkpoint"] != sha256_file(ckpt)
            or (meta["split"], meta["task"], meta["arm"]) != (split, t, arm)):
        raise ValueError(f"Stale feature capture {path}")
    with np.load(path) as archive:
        a = dict(archive)
    ids, roster = a["sample_ids"], a["roster_ids"]
    index = {p:i for i,p in enumerate(roster)}
    owners = torch.from_numpy(np.repeat(np.arange(len(a["image_ids"])), a["counts"]))
    rows = torch.tensor([index[p] for p in ids])
    face = torch.from_numpy(a["roster_reliable"])
    np.testing.assert_array_equal([s.rpartition("#person=")[0] for s in roster],
                                  a["image_ids"][owners.numpy()])
    data = source(split)
    if split == "train":
        expected, _ = data.people(t, smoke=mode == "smoke")
        if arm != "full":
            expected = [i for i in expected if data.folds[i] == int(arm[4:])]
    else:
        expected = range(len(data))
    np.testing.assert_array_equal(ids, [data.sample_ids[i] for i in expected])
    np.testing.assert_array_equal(a["targets"], [[int(c in data.targets[i]) for c in r.task_indices(t)]
                                                 for i in expected])
    stage = Stage(torch.from_numpy(a["cls"]), face, owners, rows, torch.from_numpy(a["targets"]),
                  face[rows], owners[rows], torch.from_numpy(a["branch_logits"]), a["image_ids"],
                  ids, roster, a["counts"], meta)
    return stage, (a["head_weight"], a["head_bias"])


def corrected(stage, model, heads, teacher, fold, step=.003):
    lookup = {name:i for i, name in enumerate(teacher["ids"])}
    take = np.array([lookup[p] for p in stage.roster_ids])
    assert (teacher["slot"][take] == fold).all()
    np.testing.assert_array_equal(teacher["face"][take], stage.roster_reliable.numpy())
    roster = replace(stage, inverse=stage.roster_inverse, score_rows=torch.arange(len(take)))
    _, updated = prepare_pair(roster, model, heads, teacher["q"][take], "direct_soft", step)
    rows = stage.score_rows
    return replace(updated, aligned=updated.aligned[rows], reference=updated.reference[rows],
                   score_reliable=stage.reliable, score_inverse=stage.inverse)


def fit(mode, t, *, train_step=.003, target_root=None):
    if train_step != .003 and (target_root is None or target_root.resolve() == directory(mode).resolve()):
        raise ValueError("Use an independent output directory for a new gate")
    root = directory(mode)
    full, heads = load(mode, t, "full", "train")
    model = gates.build(*(torch.from_numpy(h) for h in heads), 1.)
    ref = model.prepare(full)
    center, basis, _ = shared_pca(ref)
    model.pca_center.copy_(center)
    model.pca_basis.copy_(basis[:, :model.pca_basis.shape[1]])
    ready = blank_capture(ref)
    seen = np.zeros(len(full.image_ids), dtype=int)
    held = np.zeros(len(full.sample_ids), dtype=int)
    with np.load(root/"teachers"/f"task{t}/train.npz") as f:
        teacher = dict(f)
    for fold in range(7):
        stage, native = load(mode, t, f"fold{fold}", "train")
        part = corrected(stage, model, native, teacher, fold, train_step)
        images = np.flatnonzero(np.isin(full.image_ids, stage.image_ids))
        own, people, rows = capture_rows(full, stage, images)
        ready.image_means[images] = part.image_means[own]
        ready.aligned[people] = part.aligned[rows]
        ready.reference[people] = part.reference[rows]
        seen[images] += 1
        held[people] += 1
    if not (np.all(seen == 1) and np.all(held == 1)):
        raise ValueError("Incomplete or repeated TRAIN holdouts")
    hist = gates.train_prepared(ready, model, full.targets, 5 if mode == "smoke" else 100)
    dest = (target_root or root) / "fit" / f"task{t}.pt"
    save_atomic(dest, model.state_dict())
    write(dest.with_suffix(".json"), dict(task=t, history=hist, sha256=sha256_file(dest),
          supervised=len(held), images=len(seen), seed=1, correction_step=train_step, folds=7))
    print("fit", t, len(held), "loss", hist["final_bce"], flush=True)


@torch.no_grad()
def predict(mode, t, inference_step=.003):
    root = directory(mode)
    val, heads = load(mode, t, "full", "val")
    model = gates.build(*(torch.from_numpy(h) for h in heads), 1.)
    path = root / "fit" / f"task{t}.pt"
    assert sha256_file(path) == read(path.with_suffix(".json"))["sha256"]
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    with np.load(root/"teachers"/f"task{t}/val.npz") as f:
        prepared = corrected(val, model.eval(), heads, dict(f), -1, inference_step)
    logits = model.forward_prepared(prepared)[0]
    assert torch.isfinite(logits).all()
    p = logits.float().sigmoid()
    save_npz(root/"ours"/f"task{t}.npz", ids=val.sample_ids, scores=p.numpy(),
             logits=logits.numpy(), targets=val.targets.numpy())


def score(mode, last):
    root = directory(mode)
    scores, labels = [], []
    metrics = {group:{name:[] for name in ("MULTI-LANE", "Ours")} for group in ("cumulative", "all_val")}
    for t in range(last+1):
        with np.load(root/"ours"/f"task{t}.npz") as z:
            np.testing.assert_array_equal(z["ids"], source("val").sample_ids)
            scores.append(torch.from_numpy(z["scores"]))
            labels.append(torch.from_numpy(z["targets"]))
        y = torch.cat(labels, 1)
        with np.load(root/"branches/multilane/val"/f"task{t}.npz") as z:
            np.testing.assert_array_equal(z["ids"], source("val").sample_ids)
            np.testing.assert_array_equal(z["targets"], y.numpy())
            base = torch.from_numpy(z["scores"])
        mask = y.bool().any(1)
        assert int(mask.sum()) == VAL[t] and y.shape == (1153, len(r.seen_indices(t)))
        for name, p in [("MULTI-LANE", base), ("Ours", torch.cat(scores, 1))]:
            assert p.shape == y.shape and torch.isfinite(p).all()
            metrics["cumulative"][name].append(r.compute_metrics(t, p[mask], y[mask], .5))
            metrics["all_val"][name].append(r.compute_metrics(t, p, y, .5))
    result = {"split":"BoLD Val", "seed":1, "tasks":last+1, "protocol":"B5-C3", "mode":mode}
    for group, models in metrics.items():
        result[group] = {}
        for name, history in models.items():
            summary = r.summarize_tasks(history)
            result[group][name] = dict(summary=summary, stages=[asdict(v) for v in history])
            print(group, name, [round(summary[k], 3) for k in
                                ("final_mAP","final_cF1","final_oF1","average_mAP")], flush=True)
    write(root/"metrics.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke","formal"])
    parser.add_argument("t", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    fit(args.mode, args.t)
    predict(args.mode, args.t)
    score(args.mode, args.t)
