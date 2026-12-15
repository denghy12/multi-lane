"""Audit matched streams, populations and archived endpoints before reporting."""
import argparse
import itertools

import numpy as np
from scripts.emotic.d9_eight_factors import ARMS, ROOT, SPLITS, f, read, write
from scripts.emotic.d9_task0_effects import contrasts, FACTORS


def overview(report):
    rows = report["stages"]
    val, test = report["val"], report["test"]
    dv, dt = val["paired"]["111-110"], test["paired"]["111-110"]
    labels = ("输入改成 CLIP 标准化", "改用当前组批和随机增强", "FP16 加动态缩放改成 BF16")
    lines = [
        "## 八任务主要结果", "",
        "只看 Full，无 Adapter 和融合。EMOTIC B5-C3，seed 1。每任务 30 轮，batch 64，Adam 学习率 0.0125，余弦退火。每组从各自的 Task 0 继续训练，依次评估 5、8、11、14、17、20、23、26 类。最终列为第八阶段的 mAP，平均列为八个阶段的算术平均。", "",
        "|编号|CLIP 标准化|组批与增强|训练精度|Val 最终|Val 平均|Test 最终|Test 平均|跳步数|",
        "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for arm in ["archive",*f.ARMS]:
        bits = "000" if arm=="archive" else arm
        knobs = ["开" if bits[0]=="1" else "关","当前" if bits[1]=="1" else "历史",
                 "BF16" if bits[2]=="1" else "FP16"]
        values = [d["scores"][arm][k] for d in (val,test) for k in ("final","average")]
        skipped = "重评" if arm=="archive" else str(sum(x["skipped"] for x in rows[arm]))
        lines.append("|"+"|".join([arm,*knobs,*[f"{x:.4f}" for x in values],skipped])+"|")
    old = [x["mAP"] for x in read(f.OLD/"task_metrics.json")]
    lines += ["",f"历史原记录的 Test 最终为 {old[-1]:.4f}，平均为 {np.mean(old):.4f}。archive 是用这八份检查点统一重评，000 保留历史训练设置并采用八组共同的初始化。", "",
              "## 只换一个因素会怎样", "",
              f"固定当前输入和数据流程，仅将训练从 FP16 加动态梯度缩放改为 BF16（110 → 111），Validation 最终变化 {dv[-2]:+.4f}、平均变化 {dv[-1]:+.4f}。Test 最终变化 {dt[-2]:+.4f}、平均变化 {dt[-1]:+.4f}。八个阶段中有 {sum(x>0 for x in dt[:-1])} 个阶段 Test 更高。各阶段沿用之前学到的参数，不能当作八次独立重复。", "",
              "|单因素四对等权平均|Val 最终差|Val 平均差|Test 最终差|Test 平均差|Test 最终改善的对数|",
              "|---|---:|---:|---:|---:|---:|"]
    for i,(key,label) in enumerate(zip(FACTORS,labels)):
        pairs = [test["paired"][arm[:i]+"1"+arm[i+1:]+"-"+arm][-2] for arm in f.ARMS if arm[i]=="0"]
        v = [s["paired"][key][j] for s in (val,test) for j in (-2,-1)]
        lines.append("|"+label+"|"+"|".join(f"{x:+.4f}" for x in v)+f"|{sum(x>0 for x in pairs)}/4|")
    lines += ["","## 历史与当前的总差距", "",
              "先将历史初始化切换为各组共同的初始化，再对其余三个开关的六种切换顺序取平均。下表按此约定分摊差值。初始化只在历史设置下有直接对照。交互作用会影响各项分摊，不能把分摊结果当成固定增益。", "",
              "|变化|Val 最终差|Val 平均差|Test 最终差|Test 平均差|","|---|---:|---:|---:|---:|"]
    for k,label in zip(("initialization_first",*FACTORS),("初始化 72 → 2 线程",*labels)):
        v = [s["ordered_contributions"][k][j] for s in (val,test) for j in (-2,-1)]
        lines.append("|"+label+"|"+"|".join(f"{x:+.4f}" for x in v)+"|")
    total = [s["scores"]["111"][j]-s["scores"]["archive"][j] for s in (val,test) for j in ("final","average")]
    lines += ["|合计|"+"|".join(f"{x:+.4f}" for x in total)+"|","",
              "八组只含一个 seed。验证集与测试集需一起看，不能据测试集最高分重新选训练配置。",""]
    return lines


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
    overview_index = len(lines)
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
    if n == 8:
        lines[overview_index:overview_index] = overview(report)
    write(root/"summary.json",report)
    (root/"report.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))
    assert not errors, errors


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["smoke","formal"])
    summarize(p.parse_args().phase)
