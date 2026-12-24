"""Independently verify paired scores, training histories and export the BoLD table."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from scripts.bold.data import Data, directory, COUNTS, VAL
from multi_lane.track_a.runner import CLASS_ORDER, TASK_SIZES, task_indices
from multi_lane.track_a.r1_crossvit_experiment import read, write
from multi_lane.track_a.openai_clip_loader import sha256_file
from scripts.emotic.d9_sample_training import describe_cohort

ROOT = directory("formal")
LOG = Path("logs/bold_b5c3/seed1")
ARMS = ("MULTI-LANE", "Ours")
STATS = ("final_mAP", "final_cF1", "final_oF1", "average_mAP")


def replay(p, y):
    pred = p > .5
    correct = (pred & y).sum(0)
    denom = pred.sum(0) + y.sum(0)
    f1 = 200. * correct / np.maximum(denom, 1)
    ap = []
    for scores, labels in zip(p.T, y.T):
        positives = labels[np.argsort(scores)[::-1]]
        ranks = np.flatnonzero(positives) + 1
        ap.append(100. * (np.arange(1,len(ranks)+1) / ranks).sum() / (len(ranks)+1e-8))
    return float(np.mean(ap)), float(f1.mean()), float(200.*correct.sum()/max(1,denom.sum()))


def verify_scores(val, metrics):
    ours = []
    last = metrics["tasks"]
    for t in range(last):
        width = sum(TASK_SIZES[:t+1])
        truth = np.array([[i in y for i in range(width)] for y in val.targets])
        mask = truth.any(1)
        assert int(mask.sum()) == VAL[t]
        with np.load(ROOT/"ours"/f"task{t}.npz") as data:
            np.testing.assert_array_equal(val.sample_ids, data["ids"])
            np.testing.assert_array_equal(truth[:,list(task_indices(t))], data["targets"])
            ours.append(data["scores"])
        with np.load(ROOT/"branches/multilane/val"/f"task{t}.npz") as data:
            np.testing.assert_array_equal(val.sample_ids, data["ids"])
            np.testing.assert_array_equal(truth, data["targets"])
            baseline = data["scores"]
        for name, p in zip(ARMS, (baseline, np.column_stack(ours))):
            assert p.shape == truth.shape and np.isfinite(p).all() and 0 <= p.min() <= p.max() <= 1
            for group, active in [("cumulative",mask), ("all_val", np.ones(len(mask),bool))]:
                row = metrics[group][name]["stages"][t]
                assert row["samples"] == int(active.sum()) and row["seen_classes"] == width
                np.testing.assert_allclose(replay(p[active], truth[active]),
                                           [row[k] for k in ("mAP", "cF1", "oF1")],
                                           rtol=0, atol=1e-8)
    for group in ("cumulative","all_val"):
        for name in ARMS:
            item = metrics[group][name]
            assert abs(np.mean([r["mAP"] for r in item["stages"]])-item["summary"]["average_mAP"]) < 1e-8


def verify_train(train, tasks):
    results = {}
    for arm in ["multilane","full"]+[f"fold{n}" for n in range(7)]:
        root = ROOT / "branches" / arm
        config = read(root/"config.json")
        assert config["seed"] == 1 and config["epochs"] == 30 and config["batch_size"] == 64
        fold = int(arm[4:]) if arm.startswith("fold") else None
        total, skips, retries = 0, 0, 0
        for t in range(tasks):
            roster, size = train.people(t, fold)
            assert size == COUNTS[t] and read(root/f"cohort{t}.json") == describe_cohort(train, roster, task_indices(t))
            history = read(root/f"history{t}.json")
            assert len(history) == 30
            for epoch,row in enumerate(history,1):
                assert row["task"] == t and row["epoch"] == epoch and row["examples"] == size
                assert row["updates"] + row["skipped"] == math.ceil(size/64)
                if arm != "multilane":
                    assert row["sampling"]["unique_people"] == len(roster)
                    assert not row["sampling"]["duplicate_within_batches"]
                    assert np.isfinite(list(row["mean_batch_losses"].values())).all()
                else:
                    assert np.isfinite(row["loss"])
                total += row["updates"]
                skips += row["skipped"]
                retries += row.get("fp32_retries",0)
            if arm != "multilane":
                capture = read(ROOT/f"capture/{arm}/train/task{t}.json")
                assert capture["checkpoint"] == sha256_file(root/f"compact_checkpoints/task{t}.pth")
                assert capture["scored"] == (size if fold is None else size-len(roster))
            assert read(ROOT/f"fit/task{t}.json")["supervised"] == size
        results[arm] = dict(updates=total, skipped=skips, fp32_retries=retries)
    return results


def export(metrics, audit):
    n = metrics["tasks"]
    lines = [f"# BoLD 单帧 B5-C3 对比　{n}/8 阶段", "",
             "官方 Validation，seed 1。各阶段先按已见类别中至少一个正标签筛选人物，阈值为预测概率严格大于 0.5。"
             "最后一列对各阶段 mAP 等权平均。差值为 Ours 减 MULTI-LANE，单位为百分点。", ""]
    for group, title in [("cumulative","累计正例人群"), ("all_val","完整 Validation，含全负样本")]:
        obj = metrics[group]
        lines += [f"## {title}", "", "| 方法 | 旧样本回放数 | Last mAP | cF1 | oF1 | Avg. mAP |",
                  "|---|---:|---:|---:|---:|---:|"]
        values = np.array([[obj[a]["summary"][k] for k in STATS] for a in ARMS])
        for a,v in zip(ARMS,values):
            lines.append(f"| {a} | 0 | " + " | ".join(f"{x:.4f}" for x in v) + " |")
        lines += ["| 差值 | — | " + " | ".join(f"{x:+.4f}" for x in values[1]-values[0]) + " |", "",
                  "| 阶段 | 已见类别 | 验证人数 | MULTI-LANE mAP | Ours mAP | 差值 |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for i,(a,b) in enumerate(zip(obj[ARMS[0]]["stages"], obj[ARMS[1]]["stages"]),1):
            lines.append(f'| {i} | {a["seen_classes"]} | {a["samples"]} | {a["mAP"]:.4f} | {b["mAP"]:.4f} | {b["mAP"]-a["mAP"]:+.4f} |')
        lines.append("")
    lines += ["## 复核", "",
              "两组逐阶段对齐官方人物 ID 并从预测独立复算。完整 Val 共 1,153 人，全部 26 类中无正例的 31 人保留在完整 Val。"
              "未使用 Test 隐藏标签，未提交官方评测。", "",
              "历史单路复现使用原图、无 Adapter、FP16 和未标准化的像素。Ours 使用三路 BF16、CLIP 标准化、按源电影分配的七折、图文修正与逐图逐维融合。"
              "两组均从冻结 CLIP ViT-B/16 出发。比较反映整套配置的差异，无法单独归因于某一个模块。", "",
              "| 训练路径 | 优化器更新 | 跳步 | FP32 重算 |", "|---|---:|---:|---:|"]
    for name, counts in audit.items():
        lines.append(f'| {name} | {counts["updates"]} | {counts["skipped"]} | {counts["fp32_retries"]} |')
    (ROOT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    with (ROOT/"validation.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["subset","method","stage","seen_classes","samples","mAP","cF1","oF1"])
        for group in ("cumulative","all_val"):
            for model in ARMS:
                for s in metrics[group][model]["stages"]:
                    w.writerow([group, model, s["task_id"]+1, s["seen_classes"],s["samples"],s["mAP"],s["cF1"],s["oF1"]])
    with (ROOT/"class_ap.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["subset","class","MULTI-LANE","Ours","delta"])
        for group in ("cumulative","all_val"):
            a,b = [metrics[group][arm]["stages"][-1]["per_class_ap"] for arm in ARMS]
            for label, x, y in zip(CLASS_ORDER, a, b):
                w.writerow([group,label,x,y,y-x])


if __name__ == "__main__":
    results = read(ROOT/"metrics.json")
    validation, train = Data("val"), Data("train")
    verify_scores(validation, results)
    checks = verify_train(train, results["tasks"])
    export(results, checks)
    write(ROOT/"checks.json", dict(tasks=results["tasks"], train=checks, predictions_verified=True))
    print((ROOT/"report.md").read_text())
