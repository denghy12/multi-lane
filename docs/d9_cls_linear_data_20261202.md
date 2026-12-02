# Task 0 低容量 CLS 读出的九组数据对照

EMOTIC B5-C3，seed 1。复用两个 Task 0 的独立 Frozen9 三分支检查点。A 和 B 使用相同的等更新 90% 模型，C 使用受保护全 TRAIN 模型。两个检查点均冻结，保留原有跨视图路径，提取进入三路原分类头的原生 512 维 Task CLS。三路阶段一无需重跑。

| 数据设置 | 分支 checkpoint | 第二阶段人群 |
| --- | --- | --- |
| A | 等更新 90% | 分支未见的 496 张原图、558 人 |
| B | 与 A 同一个 | 当期所有 4,817 张 TRAIN 原图、5,353 人 |
| C | 受保护全 TRAIN | 与 B 完全相同的当期原图与人物 |

A 是 B 的同一份 CLS 归档按分支暴露标记得到的子集。B/C 核对人物、标签、可靠脸、原图组和分折一一对齐。A 比 B 同时改变第二阶段规模和已见图比例。本轮直接比较全量训练方案在未见图片上的表现。

每种设置各学习三个五输出的线性头。Full 头直接读 Full CLS。固定特征头按 0.64／0.16／0.20 加权原生三路特征，无可靠脸时为 0.80／0.20／0。拼接头读 1,536 维，遇到无可靠脸时将该路输入置零。所有头用原图等权的当前五类 BCE 加 L2 正则，截距无需惩罚。CPU 确定性全批 L-BFGS 最多 250 次迭代，使用线搜索。固定网格 10⁻⁵、10⁻⁴、10⁻³、10⁻²，TRAIN 按原图分三折，优先按汇总折外 mAP 选，平分时依次比较 BCE 和更强正则，然后在该组全部 TRAIN 上重拟合。预检使用较少正则档和迭代。新头直接读取原始 CLS。

Validation 和 Test 沿用两个检查点共同的官方 Task 0 评价人物及相同的五类和 Face 规则。两个来源都保留旧 Full 和固定 logit，另报告各新头相对于同底座的差值。CPU 拟合后先评并封存两套 Validation，再读取 Test。B/C 在 TRAIN 的折外成绩反映的是新头在该折的泛化，正式判断基于 Validation 和 Test。Task 0 和单个 seed 用于决定后续投入。

## 入口与产物

```bash
bash scripts/emotic/run_d9_cls_linear_data.sh smoke
bash scripts/emotic/run_d9_cls_linear_data.sh formal
```

默认 GPU 0 和 1 并行提取两个来源，批量 64、两个数据加载进程，使用确定性评价裁剪和原 autocast。检查点及原评分来自 `../multi-lane-main-d9-holdout-equal-updates/output/d9_equal_updates/seed1_20261119/formal` 与 `../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full`。结果、参数、原图分折、各类 AP 和封存记录在 `./output/d9_cls_linear_data/seed1/`，日志在 `./logs/d9_cls_linear_data/seed1/`。
