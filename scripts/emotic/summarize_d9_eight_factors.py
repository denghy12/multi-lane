"""Audit matched streams, populations and archived endpoints before reporting."""
import argparse
import itertools

import numpy as np
from scripts.emotic.d9_eight_factors import ARMS, ROOT, SPLITS, f, read, write
from scripts.emotic.d9_task0_effects import contrasts, FACTORS


def summarize(phase):
    root = ROOT/phase
    n = 8 if phase == "formal" else 2
    rows = {a:[] for a in ARMS}
    errors = []
    check_path = root/"readout_check.json"
    readout = read(check_path) if check_path.exists() and n==8 else {}
    archive_path = root/"archive_check.json"
    archive = read(archive_path) if archive_path.exists() and n==8 else []
    differences = []
    for t in range(n):
        paths = {a:root/a/f"task{t}" for a in ARMS}
        for a, p in paths.items():
            row = read(p/"done.json")
            assert row["task"] == t
            rows[a].append(row)
            for k, v in row["checks"].items():
                if abs(v) > 1e-8:
                    # The original Task 0 saved GPU sigmoid. The original 72-thread archive
                    # also used GPU sigmoid. Current D9 uses CPU sigmoid.
                    if k == "task0_delta" and all(
                        readout.get(a+"_"+s,{}).get("cpu_reproduces_eight") and
                        readout[a+"_"+s]["gpu_reproduces_task0"] for s in SPLITS):
                        differences.append([a,t,k,v])
                    elif (a == "archive" and k == "test_delta" and len(archive)==8
                          and archive[t]["cpu_mAP"] == row["scores"]["test"]
                          and abs(archive[t]["cpu_mAP"]-archive[t]["gpu_mAP"]-v)<1e-9):
                        differences.append([a,t,k,v])
                    else:
                        errors.append([a, t, k, v])
        for split in SPLITS:
            with np.load(paths["000"]/(split+".npz")) as z:
                ids, y = z["ids"], z["targets"]
            for a, p in paths.items():
                with np.load(p/(split+".npz")) as z:
                    np.testing.assert_array_equal(ids, z["ids"])
                    np.testing.assert_array_equal(y, z["targets"])
                    assert z["scores"].shape == y.shape
        for stream in "01":
            histories = [read(paths[a]/"history.json") for a in f.ARMS if a[1]==stream]
            assert all(len(h)==(30 if t==0 or n==8 else 1) for h in histories)
            for epoch in zip(*histories):
                assert len({(e["order"],e["pixel_probe"]) for e in epoch}) == 1
    report = dict(phase=phase, archive_differences=errors, sigmoid_differences=differences, stages=rows)
    lines = ["# EMOTIC Full 单视图八任务消融" if n==8 else "# 仅流程短跑，不作正式结果",
             "", "三位编号依次为 CLIP 标准化、当前组批与增强、BF16。1 表示开。archive 为历史原权重重评。各阶段在全部已学类别上计算 mAP。", ""]
    if differences:
        lines.extend(["历史复现和上一轮 Task 0 在 GPU 上计算 sigmoid。本轮统一和当前八任务流程一样在 CPU 上计算。双读出核验见 readout_check.json 和 archive_check.json。",""])
    if errors:
        lines.extend(["**存在归档差异。须先复核 summary.json。**", ""])
    for s in SPLITS:
        values = np.array([[row["scores"][s] for row in rows[a]] for a in ARMS])
        table = np.column_stack([values,values.mean(axis=1)])
        scores = {a:dict(final=float(v[-2]), average=float(v[-1])) for a,v in zip(ARMS,table)}
        delta = contrasts(table[:-1])
        paths = []
        for order in itertools.permutations([4,2,1]):
            i, contrib = 0, {}
            for bit in order:
                contrib[bit] = table[i+bit] - table[i]
                i += bit
            paths.append([contrib[b] for b in (4,2,1)])
        effects = dict(zip(FACTORS,np.mean(paths,axis=0)))
        effects["initialization_first"] = table[0]-table[-1]
        np.testing.assert_allclose(sum(effects.values()),table[7]-table[-1],atol=1e-10)
        report[s] = dict(scores=scores, columns=[f"T{i}" for i in range(n)]+["average"],
                         paired={k:v.tolist() for k,v in delta.items()},
                         ordered_contributions={k:v.tolist() for k,v in effects.items()})
        lines += ["## "+s, "", "|组别|"+"|".join(report[s]["columns"])+"|",
                  "|---|"+"---:|"*(n+1)]
        for a,v in zip(ARMS,table):
            lines.append("|"+a+"|"+"|".join(f"{x:.4f}" for x in v)+"|")
        lines += ["","|单因素变化|最终 mAP 差|平均 mAP 差|","|---|---:|---:|"]
        for key,v in delta.items():
            lines.append(f"|{key}|{v[-2]:+.4f}|{v[-1]:+.4f}|")
        lines += ["", "三个因素分别取四对配置的等权差，不能直接求和。111-110 为当前流程下单改训练精度。仅一个随机种子。",""]
    write(root/"summary.json",report)
    (root/"report.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
    assert not errors, errors


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["smoke","formal"])
    summarize(p.parse_args().phase)
