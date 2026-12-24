"""Frozen TRAIN selection -> full-TRAIN refit -> one paired Validation run."""
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import numpy as np
import torch

from scripts.bold.learned import (
    BASE_GATE, BASE_PAIR, FOLDS, GATES, NAMES, PAIRS, PREVIOUS, ROOT, STAGES,
    build, corrected, evaluate, file, fold_scores, init, load, lock_file, locked,
    objective, predict, prepare_pair, pure, read, save_npz, sha256_file, shared_pca,
    soften, source, teacher, trajectory, worker_init, write)
from scripts.bold.tune import SIZES, ORIGINAL, r
from scripts.bold.tune_report import check_scores
from scripts.emotic.d9_full_train_oof_fit import blank_capture, capture_rows
from scripts.emotic.run_d9_relation_training import save_atomic

LABELS = ["baseline","prior_pure","correction","selected"]
TITLES = ["原版", "上轮纯学习候选", "只调图文修正", "图文修正与门控调参"]


def verify_locks():
    pair, gate = locked("text"), locked("gate")
    with ProcessPoolExecutor(max_workers=14, mp_context=get_context("spawn"),
                             initializer=worker_init) as pool:
        values = list(pool.map(fold_scores, [(p,f) for p in ("text","gate") for f in FOLDS]))
    for phase, grid, default, choice, scores in (
            ("text", PAIRS, BASE_PAIR, pair, values[:7]),
            ("gate", GATES, BASE_GATE, gate, values[7:])):
        means = np.mean(scores,axis=0)
        k = grid.index(choice)
        seal = read(lock_file(phase))
        np.testing.assert_allclose(means[k], seal["chosen_metrics"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(means[grid.index(default)],seal["default_metrics"], atol=1e-10, rtol=0)
        assert objective(means[k]) >= objective(means).max()-1e-9
    errors = []
    for t in STAGES:
        for f in FOLDS:
            with np.load(file("gate",t,f)) as z:
                assert str(z["lock"]) == sha256_file(lock_file("text"))
                errors.append(float(z["cpu_max_abs"]))
    assert max(errors)<=2e-6
    print("Frozen TRAIN configuration",pair,gate,"max CPU/GPU error",max(errors),flush=True)
    return pair, gate, max(errors)


def refit(t):
    """Fit only the learned network. Use all seven folds exactly once per person."""
    torch.set_num_threads(2)
    width, hidden, lr, steps = locked("gate")
    full, heads = load("formal",t,"full","train")
    raw = build(heads).prepare(full)
    m = init(heads,shared_pca(raw)[:2],width,hidden)
    m.mask_first = True
    result = blank_capture(raw)
    covered = np.zeros(len(full.sample_ids),int)
    images = np.zeros(len(full.image_ids),int)
    bank = teacher(t,"train")
    for f in FOLDS:
        part, native = load("formal",t,f"fold{f}","train")
        corrected_part = corrected(part,m,native,bank,f)
        idx = np.flatnonzero(np.isin(full.image_ids,part.image_ids))
        own, people, rows = capture_rows(full,part,idx)
        result.image_means[idx] = corrected_part.image_means[own]
        result.aligned[people] = corrected_part.aligned[rows]
        images[idx] += 1
        covered[people] += 1
    assert (covered==1).all() and (images==1).all()
    for n,loss in trajectory(m,pure(result),full.targets.double(),lr,[steps]):
        pass
    path = ROOT/f"fit/task{t}.pt"
    save_atomic(path,m.state_dict())
    info = dict(task=t, lr=lr, steps=n, pca=width, hidden=hidden, alpha=1., seed=1, mask_first=True,
                loss_before_last_step=loss, supervised=len(covered), images=len(images),
                gate_lock=sha256_file(lock_file("gate")), sha256=sha256_file(path))
    write(path.with_suffix(".json"),info)
    return t,len(covered),n,round(loss,6)


def restored(t, heads, new):
    config = locked("gate") if new else BASE_GATE
    m = build(heads, *config[:2])
    path = (ROOT if new else ORIGINAL)/f"fit/task{t}.pt"
    meta = read(path.with_suffix(".json"))
    assert sha256_file(path)==meta["sha256"]
    if new:
        m.mask_first = True
        assert meta["mask_first"] and meta["alpha"]==1 and meta["gate_lock"]==sha256_file(lock_file("gate"))
        assert tuple(meta[k] for k in ("pca","hidden","lr","steps"))==config
    else:
        assert meta["correction_step"]==.003
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    for tensor, h in zip((m.head_weights, m.head_biases),heads):
        np.testing.assert_array_equal(tensor.numpy(),h)
    return m.eval()


@torch.no_grad()
def validation_block(t, pair):
    stage, heads = load("formal",t,"full","val")
    old, final = restored(t,heads,False), restored(t,heads,True)
    bank = teacher(t,"val")
    np.testing.assert_array_equal(stage.sample_ids,bank["ids"])
    rows = stage.score_rows
    np.testing.assert_array_equal(stage.roster_ids[rows.numpy()],stage.sample_ids)
    lookup = {key:i for i,key in enumerate(stage.sample_ids)}
    order = np.array([lookup[key] for key in stage.roster_ids])
    np.testing.assert_array_equal(stage.roster_reliable.numpy(),bank["face"][order])
    roster = replace(stage, inverse=stage.roster_inverse, score_rows=torch.arange(len(order)))
    preds=[]
    for s,temp in (BASE_PAIR,PREVIOUS,pair):
        _,prepped = prepare_pair(roster,old,heads,soften(bank["q"][order],temp),"direct_soft",s)
        scored = pure(replace(prepped, aligned=prepped.aligned[rows],
                              score_inverse=stage.inverse,score_reliable=stage.reliable))
        preds.append(predict(old,scored).numpy())
    # Identical corrected tensors, only the learned gate changes here.
    preds.append(predict(final,scored).numpy())
    with np.load(ORIGINAL/f"ours/task{t}.npz") as prev:
        np.testing.assert_array_equal(prev["ids"],stage.sample_ids)
        np.testing.assert_array_equal(prev["targets"],stage.targets.numpy())
        np.testing.assert_array_equal(prev["scores"],preds[0])
    return np.stack(preds),stage.targets.numpy().astype(bool)


def sampling(job):
    x, y, groups, seed = job
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(100):
        idx = np.concatenate([groups[g] for g in rng.integers(len(groups),size=len(groups))])
        out.append(np.stack([evaluate(p[idx], y[idx])[0] for p in x]))
    return np.stack(out)


def paired(x, y, movies):
    groups = [np.flatnonzero(movies==k) for k in np.unique(movies)]
    assert len(groups)==15
    loo = []
    for movie in np.unique(movies):
        mask = movies!=movie
        loo.append(np.stack([evaluate(p[mask],y[mask])[0] for p in x]))
    loo = np.stack(loo)
    with ProcessPoolExecutor(max_workers=10, mp_context=get_context("spawn"),
                             initializer=worker_init) as pool:
        draws = np.concatenate(list(pool.map(sampling, [(x,y,groups,100+i) for i in range(10)])))
    save_npz(ROOT/"movie_sensitivity.npz", bootstrap=draws,leave_one_out=loo,
             variants=np.array(LABELS), metrics=np.array(NAMES), movies=np.unique(movies))
    checks = {}
    for a,b in [(3,0),(3,2),(2,0),(1,0)]:
        check = dict(ci95=np.percentile(draws[:,a]-draws[:,b],[2.5,97.5],axis=0).T.tolist(),
                     leave_one_out_wins=(loo[:,a]>loo[:,b]).sum(0).tolist())
        checks[LABELS[a]+"_minus_"+LABELS[b]]=check
    return checks


def describe(x,y,pair,gate,max_error):
    metrics = dict(split="BoLD Validation",seed=1,alpha=1.,threshold=.5,pair=pair,gate=gate,
                   replayed=x[0].size, max_cpu_gpu_delta=max_error,metrics=NAMES,
                   text_lock=sha256_file(lock_file("text")), gate_lock=sha256_file(lock_file("gate")))
    rows = []
    original = read(ORIGINAL/"metrics.json")
    for key, whole in (("cumulative",False), ("all_val",True)):
        groups = {}
        for model,p in zip(LABELS,x):
            summary, stages = evaluate(p,y,whole)
            check_scores(p,y,whole,stages)
            groups[model] = summary.tolist()
            for t,stage in enumerate(stages):
                rows.append([key,model,t+1,SIZES[t],*stage])
        expect=original[key]["Ours"]["summary"]
        np.testing.assert_allclose(groups["baseline"],
             [expect[k] for k in ("final_mAP","final_cF1","final_oF1","average_mAP")],
             rtol=0,atol=1e-8)
        metrics[key] = groups
        print(key,groups,flush=True)
    with (ROOT/"validation.csv").open("w") as stream:
        w=csv.writer(stream)
        w.writerow(["subset","method","stage","classes","people","mAP","cF1","oF1"])
        w.writerows(rows)
    with (ROOT/"class_ap.csv").open("w") as stream:
        w=csv.writer(stream)
        w.writerow(["class","positives",*LABELS,"selected_minus_baseline"])
        mask=y.any(1)
        for col, name in enumerate(r.CLASS_ORDER):
            scores = [100*r.average_precision(p[mask,col],y[mask,col]) for p in x]
            w.writerow([name,int(y[:,col].sum()),*scores,scores[-1]-scores[0]])
    return metrics


def markdown(metrics):
    step, temp = metrics["pair"]
    width, hidden, lr, steps = metrics["gate"]
    lines = ["# BoLD 单帧 B5-C3 纯学习融合", "",
             "所有配置只用逐图逐维学习门控，alpha 恒为 1。保留原有 Full 基准分、Person 和 Face 两路学习分数及人脸可靠性掩码。"
             "三路视觉模型与教师不变。分类概率严格大于 0.5 判正，seed 1，零回放。", "",
             f"仅用训练集选出的推理修正步长为 {step}，温度倍率为 {temp}。门控采用 PCA {width} 维、隐藏层 {hidden} 维、"
             f"AdamW 学习率 {lr}、权重衰减 0.01 和 {steps} 个全批次更新。训练门控所用的折外特征沿用原修正步长 0.003、温度倍率 1。", "",
             "原版推理步长 0.003、温度倍率 1。上轮纯学习候选用 0.006 和 0.5。前三行共用原门控（32 维 PCA、16 维隐藏层、"
             "学习率 0.003、100 步），最后两行共用本轮锁定的图文参数。", ""]
    for key, title in (("cumulative","主表，已见类别中至少有一个正标签"),
                       ("all_val","补充表，Validation 全部 1,153 人")):
        values = np.array([metrics[key][k] for k in LABELS])
        lines += ["## "+title,"","| 方法 | Last mAP | cF1 | oF1 | Avg. mAP |","|---|---:|---:|---:|---:|"]
        for title, group in zip(TITLES,values):
            lines.append("| "+title+" | "+" | ".join(f"{v:.4f}" for v in group)+" |")
        for name,i in [("相对原版",0),("门控带来的额外变化",2)]:
            lines.append("| "+name+"（百分点） | "+" | ".join(f"{v:+.4f}" for v in values[3]-values[i])+" |")
        lines.append("")
    with (ROOT/"validation.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["subset"]=="cumulative"]
    lines += ["## 主表各阶段 mAP", "", "| 阶段 | 已见类 | 人数 | 原版 | 只调图文 | 再调门控 | 相对原版 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for t in STAGES:
        a,b,c=[float(rows[t+k*8]["mAP"]) for k in (0,2,3)]
        lines.append(f'| {t+1} | {SIZES[t]} | {rows[t]["people"]} | {a:.4f} | {b:.4f} | {c:.4f} | {c-a:+.4f} |')
    lines += ["","## 按电影配对复核", "",
              "按 15 部验证电影整组配对重采样 1,000 次，报告调参版减原版的 95% 分位数区间。最后一列逐次移除一部电影，"
              "统计仍有提升的次数。这些区间只反映该种子下的电影抽样波动。", "",
              "| 指标 | 差值区间（百分点） | 移除一部后仍提升 |","|---|---:|---:|"]
    stats = metrics["sensitivity"]["selected_minus_baseline"]
    for name,(a,b),count in zip(NAMES,stats["ci95"],stats["leave_one_out_wins"]):
        lines.append(f"| {name} | [{a:+.3f}, {b:+.3f}] | {count}/15 |")
    lines += ["","## 复核范围", "",
              "两轮选参只使用 Train 的 105 部电影、9,222 个人物。每次用其余六折的折外特征拟合临时门控，"
              "在留出的电影折评价，等权平均各折的 Last 和 Avg. mAP。各折视觉训练集有重叠，内部成绩只用于选参。"
              "第一轮 63 组修正步长与温度，第二轮 108 组门控设置。两个选择文件先后锁定后，才用全部七折重拟合最终门控并复核 Val。", "",
              "已核对 56 组筛选预测的人物 ID 和标签、原版 29,978 个概率，以及两套人群下全部阶段指标。"
              "Validation 曾用于此前实验，Test 无本地标签，未提交。"]
    (ROOT/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    worker_init()
    pair,gate,error=verify_locks()
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn"),initializer=worker_init) as pool:
        for row in pool.map(refit,STAGES):
            print("Full TRAIN",row,flush=True)
    torch.set_num_threads(2)
    val = source("val")
    assert not set(source("train").movies).intersection(val.movies)
    pieces=[validation_block(t,pair) for t in STAGES]
    x=np.concatenate([p for p,y in pieces],axis=2)
    y=np.column_stack([y for p,y in pieces])
    assert x.shape==(4,1153,26) and np.isfinite(x).all()
    np.testing.assert_array_equal(y,[[i in row for i in range(26)] for row in val.targets])
    save_npz(ROOT/"val_predictions.npz",ids=np.array(val.sample_ids),scores=x,variants=np.array(LABELS),
             targets=y,movies=np.array(val.movies),classes=np.array(r.CLASS_ORDER))
    metrics=describe(x,y,pair,gate,error)
    metrics["sensitivity"]=paired(x,y,np.array(val.movies))
    write(ROOT/"results.json",metrics)
    markdown(metrics)


if __name__=="__main__":
    main()
