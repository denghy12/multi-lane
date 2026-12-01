# Task 0 逐图逐维 CLS 特征融合首版

使用 EMOTIC B5-C3、seed 1 的等更新 90% Frozen9 三分支。本轮复用已训练好的第一阶段，保留 Full、Person、Face 原有各自监督与跨视图信息路径。三路权重、原分支分类头以及 CLIP 固定。提取三个旧分类头实际读取的最终 512 维 Task 0 CLS。一次只处理同一任务路径上的三路。

## 数据和配比粒度

沿用 `../multi-lane-main-d9-holdout-equal-updates/output/d9_equal_updates/seed1_20261119/formal` 的冻结 checkpoint、TRAIN 角色、评分标签及 Val/Test 档案。留出 TRAIN 496 张图、558 名评分人物，Validation 1,642 张图、2,285 名评分人物，Test 2,446 张图、3,142 名评分人物。门控输入和预测来自完整人物名单。训练和评价中的 BCE 仅针对当前五类的归档评分人物。训练先在人物和类别内取平均，再让原图等权；mAP 使用原协议的评分人群和类别。

每张原图一套基础权重。各视图有独立的 512→64 线性投影及 LayerNorm。将同图全部 Full、Person 分别平均，可靠 Face 单独平均，无可靠 Face 时给零向量。逐图门控读三个均值和可靠 Face 占比。门控输出沿三路做 softmax，再广播给同图人物。每个人用自己的三路投影 CLS 融合，无可靠 Face 的人物屏蔽其 Face 特征与权重，剩余两路重新归一化。共享的是基础权重；缺脸和有脸人物的有效权重可以不同。

## 对照

| 版本 | 输入新头的特征 | 基础权重形状 |
| --- | --- | --- |
| 固定 logit | 三路原头分数加权 | 归档基线 |
| CLS 拼接 | 拼接三个投影 | 无 |
| 固定特征比例 | 加权求和，初始先验 0.64／0.16／0.20 | 全图全维相同 |
| 逐图三个权重 | 加权求和 | 每图 [3,1]，沿维度广播 |
| 全局逐维权重 | 加权求和 | 任务共享 [3,64] |
| 逐图逐维权重 | 加权求和 | 每张图 [3,64] |

新分类头隐藏层 32，GELU、dropout 0.2、输出 Task 0 的五个 logits。门控隐藏层 16，并从固定先验起步。拼接组同样使用三路投影和隐藏宽度 32，进入分类头的输入更宽。各组在 CPU 上使用 AdamW 全批 150 步（smoke 12 步）、学习率 0.002、权重衰减 0.01、seed 1，固定预算，无调度。特征提取在 GPU0 按最多 64 人分批、2 个数据加载进程，继承确定性评价裁剪。阶段二只有投影、适用的权重模块与新 MLP 更新。

各组使用同一 TRAIN／Validation／Test，先拟合并封存 Validation，再读取 Test。报告五类 mAP、图平均 BCE、参数量和逐维权重统计。动态组另在相同人数、相同可靠 Face 名单模式的组内交换整图基础权重，保留各人原特征和缺脸屏蔽，20 次。置换验证逐图权重与图的对应关系。此首版覆盖同一个 Task 0、同一 seed。

## 入口

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_cls_channel_fusion.sh smoke
CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_cls_channel_fusion.sh formal
```

日志在 `./logs/d9_cls_channel_fusion/seed1/`，数据和结果在 `./output/d9_cls_channel_fusion/seed1/`，包含三路 CLS 及来源、参数、两套指标、逐样本预测和封存记录。
