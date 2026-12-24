"""Apply exactly the locked TRAIN setting to the original deployment gates and Val."""
import csv
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch
from scripts.bold.tune import (
    OUT, ORIGINAL, LOCK, DEFAULT, GRID, BASE, STAGES, NAMES, SIZES,
    read, write, sha256_file, load, save_npz, build, teacher, prepare_pair, soften, evaluate,
    source, r, objective, pick, VAL, screen_summary)


def lock_info():
    info = read(LOCK)
    assert info["split"] == "train" and tuple(info["default"]) == DEFAULT
    assert sha256_file(OUT/"candidates.csv") == info["candidate_sha256"]
    np.testing.assert_array_equal(info["grid"], GRID)
    folds = screen_summary()
    np.testing.assert_array_equal(folds, info["fold_scores"])
    selected = tuple(info["selected"])
    assert GRID[pick(folds.mean(0))] == selected
    return selected, folds


def val_block(t, selected):
    stage, heads = load("formal", t, "full", "val")
    model = build(heads)
    gate_file = ORIGINAL/f"fit/task{t}.pt"
    record = read(gate_file.with_suffix(".json"))
    assert record["correction_step"] == .003 and sha256_file(gate_file) == record["sha256"]
    model.load_state_dict(torch.load(gate_file, map_location="cpu", weights_only=True))
    bank = teacher(t, "val")
    np.testing.assert_array_equal(bank["ids"], stage.sample_ids)
    np.testing.assert_array_equal(stage.roster_ids[stage.score_rows.numpy()], stage.sample_ids)
    index = {key:i for i,key in enumerate(stage.sample_ids)}
    take = np.asarray([index[name] for name in stage.roster_ids])
    np.testing.assert_array_equal(bank["face"][take], stage.roster_reliable.numpy())
    # Match fusion.corrected exactly, including the memory order of the
    # sigmoid input. Vectorized sigmoid and its scalar tail may differ by 1 ULP.
    roster = replace(stage, inverse=stage.roster_inverse, score_rows=torch.arange(len(take)))
    scores = []
    rows = stage.score_rows
    with torch.no_grad():
        for step, multiplier, alpha in [DEFAULT, selected]:
            _, updated = prepare_pair(roster, model, heads, soften(bank["q"][take], multiplier),
                                      "direct_soft", step)
            prepared = replace(updated, aligned=updated.aligned[rows], reference=updated.reference[rows],
                               score_reliable=stage.reliable, score_inverse=stage.inverse)
            model.alpha = alpha
            logits = model.eval().forward_prepared(prepared)[0]
            assert torch.isfinite(logits).all()
            scores.append(logits.float().sigmoid().numpy())
    z = np.stack(scores)
    with np.load(ORIGINAL/f"ours/task{t}.npz") as old:
        np.testing.assert_array_equal(stage.sample_ids, old["ids"])
        np.testing.assert_array_equal(stage.targets.numpy(), old["targets"])
        np.testing.assert_array_equal(z[0], old["scores"])
    return z, stage.targets.numpy().astype(bool)


def resample(job):
    x, y, groups, seed = job
    rng = np.random.default_rng(seed)
    outcomes = []
    for _ in range(100):
        indices = np.concatenate([groups[f] for f in rng.integers(len(groups), size=len(groups))])
        a, b = [evaluate(p[indices], y[indices])[0] for p in x]
        outcomes.append(b-a)
    return np.stack(outcomes)


def uncertainty(x, y, movies):
    groups = [np.flatnonzero(movies == k) for k in np.unique(movies)]
    assert len(groups) == 15
    loo = []
    for k in np.unique(movies):
        mask = movies != k
        a,b = [evaluate(p[mask], y[mask])[0] for p in x]
        loo.append(b-a)
    with ProcessPoolExecutor(max_workers=10, mp_context=get_context("spawn")) as pool:
        blocks = list(pool.map(resample, [(x, y, groups, 100+i) for i in range(10)]))
    draws = np.concatenate(blocks, axis=0)
    save_npz(OUT/"movie_sensitivity.npz", deltas=draws, leave_one_out=np.stack(loo),
             metrics=np.array(NAMES), movies=np.unique(movies))
    return np.percentile(draws,[2.5,97.5], axis=0).T, (np.stack(loo)>0).sum(0)


def check_scores(x, y, all_val, stages):
    for i, width in enumerate(SIZES):
        mask = np.ones(len(y),bool) if all_val else y[:,:width].any(1)
        assert int(mask.sum()) == (1153 if all_val else VAL[i])
        ref = r.compute_metrics(i, torch.from_numpy(x[mask,:width]), torch.from_numpy(y[mask,:width]), .5)
        np.testing.assert_allclose(stages[i], [ref.samples,ref.mAP,ref.cF1,ref.oF1], atol=1e-8, rtol=0)


def table(two):
    return ["| 方法 | Last mAP | cF1 | oF1 | Avg. mAP |",
            "|---|---:|---:|---:|---:|",
            *["| "+n+" | "+" | ".join(f"{v:.4f}" for v in s)+" |" for n,s in zip(
                ["原版 Ours","调参 Ours"], two)],
            "| 差值（百分点） | "+" | ".join(f"{v:+.4f}" for v in two[1]-two[0])+" |"]


def confirm():
    selected, folds = lock_info()
    print("Verified TRAIN lock before Val", selected, sha256_file(LOCK), flush=True)
    torch.set_num_threads(2)
    val = source("val")
    assert not set(source("train").movies).intersection(val.movies)
    pieces = [val_block(t,selected) for t in STAGES]
    x = np.concatenate([v[0] for v in pieces], axis=2)
    y = np.column_stack([v[1] for v in pieces])
    assert x.shape == (2,1153,26)
    np.testing.assert_array_equal(y, [[j in row for j in range(26)] for row in val.targets])
    print("Replayed baseline scores exactly", x[0].size, flush=True)
    save_npz(OUT/"val_predictions.npz", ids=np.asarray(val.sample_ids), baseline=x[0],
             selected=x[1], targets=y, classes=np.asarray(r.CLASS_ORDER), movies=np.asarray(val.movies))
    i = GRID.index(selected)
    win = int((objective(folds[:,i])>objective(folds[:,BASE])).sum())
    metrics = dict(selected=selected, default=DEFAULT, seed=1, split="Validation", test=False,
                   replayed_scores=int(x[0].size), improvement_folds=win,
                   selection_sha256=sha256_file(LOCK))
    lines = ["# BoLD 单帧 B5-C3 调参结果", "",
             f"通过 Train 七折选择的配置为图文修正步长 {selected[0]}、温度倍率 {selected[1]}、学习权重占比 {selected[2]:.0%}。"
             "原配置依次为 0.003、1 和 100%。两组共用原版三路视觉模型、图文教师与融合层。", "",
             "## 官方 Validation，已见类别至少一个正标签", ""]
    rows = []
    original = read(ORIGINAL/"metrics.json")
    for label, complete in (("cumulative",False), ("all_val",True)):
        groups = [evaluate(scores, y, complete) for scores in x]
        summaries = np.stack([a[0] for a in groups])
        old_summary = original[label]["Ours"]["summary"]
        np.testing.assert_allclose(summaries[0],[old_summary[k] for k in
             ("final_mAP","final_cF1","final_oF1","average_mAP")],rtol=0,atol=1e-8)
        for k, (_, stages) in enumerate(groups):
            check_scores(x[k], y, complete, stages)
            for t, stage in enumerate(stages):
                rows.append([label, ["original","tuned"][k], t+1, SIZES[t], *stage])
        metrics[label] = {"original":summaries[0].tolist(), "tuned":summaries[1].tolist(),
                          "delta":(summaries[1]-summaries[0]).tolist()}
        if complete:
            lines += ["## 完整 Validation，含 31 个全负人物", "", *table(summaries), ""]
        else:
            lines += [*table(summaries),"", "| 阶段 | 已见类 | 人数 | 原版 mAP | 调参 mAP | 差值 |",
                      "|---:|---:|---:|---:|---:|---:|"]
            for t, (a,b) in enumerate(zip(groups[0][1], groups[1][1])):
                lines.append(f"| {t+1} | {SIZES[t]} | {a[0]} | {a[1]:.4f} | {b[1]:.4f} | {b[1]-a[1]:+.4f} |")
            lines.append("")
    with (OUT/"validation.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["subset","method","stage","classes","people","mAP","cF1","oF1"])
        w.writerows(rows)
    with (OUT/"class_ap.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["class","positives","original","tuned","delta"])
        ix = y.any(1)
        for col, name in enumerate(r.CLASS_ORDER):
            a,b = [100*r.average_precision(p[ix,col], y[ix,col]) for p in x]
            w.writerow([name,int(y[:,col].sum()),a,b,b-a])
    ci, omit_positive = uncertainty(x, y, np.asarray(val.movies))
    metrics.update(metrics=NAMES, paired_ci95=ci.tolist(), leave_one_movie_out_positive=omit_positive.tolist())
    lines += ["## 主表的电影级敏感性", "",
              "按 15 部电影整组配对重采样 1,000 次，取差值的 2.5% 和 97.5% 分位数。最后一列为依次移除一部电影时，"
              "调参结果仍高于原版的次数。区间只反映该种子下电影抽样的不确定性。", "",
              "| 指标 | 差值的 95% 区间 | 移除一部后仍提高 |", "|---|---:|---:|"]
    for key, (lo,hi), count in zip(NAMES,ci,omit_positive):
        lines.append(f"| {key} | [{lo:+.3f}, {hi:+.3f}] | {count}/15 |")
    lines += ["", "## 选参和复核范围", "",
              "仅用训练集 105 部电影、9,222 个目标人物选参。每个阶段补推理缺失画面，训练融合层时仍只监督当期有正标签的人物。"
              "每次用其他六折的折外特征拟合临时融合层，使用保留折的分类头，按原图聚合，保留人脸可靠性掩码。"
              "不同折的视觉训练集相互重叠，训练折得分只作筛选依据，未进行完全嵌套的视觉重训。", "",
              f"26 套推理参数共用 8 × 7 个临时融合模型。评分为各折 Last mAP 和 Avg. mAP 的等权平均，再对七折等权平均。"
              f"选中配置在 {win}/7 折的综合分超过默认值。见 candidates.csv 和 selection.json。", "",
              "正式测量只比较默认值与预先锁定的一组值。使用原训练的 8 个融合层，按校准温度的倍率调整教师软目标，"
              "重新计算修正特征和每张图的融合权重。最后将学习到的读出与固定配比读出在线性分类分数上插值。"
              "逐人物核对 29,978 个原版概率，按概率严格大于 0.5 计算 F1。seed 1，零回放，Test 无本地真值，未提交。"]
    write(OUT/"results.json", metrics)
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(metrics,flush=True)
