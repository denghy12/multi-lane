# Task 0 全 TRAIN 折外 CLS 与逐图逐维融合

## 要回答的问题

第二阶段保留全部合法 TRAIN 样本。如果三个分支拿从未训练过的原图生成 CLS，能否让门控比同一套数据的已见 CLS 更会给新图选逐维比例？先验证 Task 0 的五类。全量三路和旧头提供共同正式评分端，另在五个折模型上分开评估迁移方向。

### 三个训练来源

| 门控训练输入 | 每张 TRAIN 原图由谁提取 | 和折外组比较的用途 |
|---|---|---|
| 全量已见 | 原有用全 TRAIN 训练的三路 | 当前逐图逐维 BCE 复现基准 |
| 等训练量已见 | 训练过该图的循环相邻折模型 | 与折外组使用同样五个模型和更新预算 |
| 折外 | 只训练了另外四折的三路 | 把新图上的分支特征作为全 TRAIN 监督输入 |

按原图平衡各类正负、评分人物数和原图数，同一原图的所有人物进同一折。每组每张原图恰有一个样本来源，每张图的评分名单、真实标注和完整人物名单一致。以原全量三路的固定比例作为主要效果基准。在任一训练来源内，按原图的完整目标人物摘要选择同一套逐维权重，逐人屏蔽缺可靠脸。训练标签与原图的身份只参与训练和评分。

## 运行配置

- EMOTIC 字母序 B5-C3，Task 0、seed 1，正式 TRAIN 4,817 张图、5,353 名评分人物，Validation 1,642 图、2,285 人，Test 2,446 图、3,142 人。用同一份已签名的 Task 0 旧捕获建立名单与对照。训练分支只读取其四折合法图和人物。
- 五折均从 `../CODE_DDP/pretrained/clip/ViT-B-16.pt` 启动，冻结 CLIP，沿用 Full／Person／Face 三路的第 9 层跨视图注意力与各自分类头。保护三路梯度，主参数走 BCE、Image Token Adapter 走项目 ASL（`gamma_neg=9.8, gamma_pos=0, clip=0.05`）。分支主学习率 0.0125、Adapter 0.0004，Adam 无权重衰减，epoch 级余弦调度。正式 BF16、batch 和 microbatch 64、workers 2、30 个 epoch，每轮从四折合法人物配比补采到 5,353 人次，84 步，共 2,520 步。发现非有限值沿用该 batch FP32 重放。GPU 0–4 各一折，开跑前核对可用性。
- 预检同样覆盖五折，使用封存的少量真实 Task 0 TRAIN／Validation／Test 原图。分支一轮、batch 和 microbatch 4，按预检完整 TRAIN 人数匹配更新预算。门控预检 5 步。正式折模型只拟合 Task 0，生成训练和 Validation CLS，在 Validation 封存后提取 Test。
- 第二阶段 CPU float64，每组从同一个初始门控起步。AdamW 全批、100 步，学习率 0.003、权重衰减 0.01、无调度。固定全量 Full 旧头和起点 64%／16%／20%，缺脸回退 80%／20%／0%。以全量 TRAIN 的原图摘要拟合同一套每路 32 维 PCA，隐藏层 16，Person／Face 各 4 个逐维方向，在完整 512 维上加权。偏移上限 0.25，原图等权 BCE 加 0.001 偏移正则。对不同 checkpoint 的 CLS 使用同一全量 Full 旧头，沿全量头的可读方向做保分修正，使每个分支的原分类分数保持；汇报同图的原生 CLS 和原图摘要变化。保分核对不检验每一轴的语义对应。
- 数据根目录为 `../multi-lane-main/datasets/EMOTIC`。全量分支 checkpoint 根为 `../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full`。其签名 Task 0 CLS 输入为 `../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/{smoke,formal}`。历史 BCE 归档用于复现。
- 入口为 `bash scripts/emotic/run_d9_full_train_oof_stage1.sh {smoke,formal}` 及 `bash scripts/emotic/run_d9_full_train_oof_stage2.sh {smoke,formal}`。输出 `output/d9_full_train_oof_cls/seed1/`，日志 `logs/d9_full_train_oof_cls/seed1/`。包含五折原图名单、checkpoint、训练核验、CLS 捕获、门控模型、Val/Test 逐人预测、逐类 AP、图均 BCE、换图与原图配对区间。

## 预先锁定的解释

在同一全量三路上比较原固定、三组本图、各组同条件 TRAIN 平均权重和 20 次同条件换图。另在五套折模型上逐套比较固定和同一组三组门控，验证结论是否受折模型与全量模型分布差异影响。五折模型的平均趋势只用作迁移诊断。同图完整人数和可靠脸位置一致才交换，推理基于原图重新计算比例。正式使用 400 次按原图的配对重采样。Validation 封存后按同一协议运行 Test。

折外改善 mAP 还要超过同套门控的稳定共用比例与换图，才支持按图调权收益。只降 BCE 时，继续报告情绪排序变化与概率误差的区别。已有 496 对结果支持暴露会影响误差，且当前未见图也没有稳定的本图 mAP 优势。折外方法借鉴两阶段 stacking 的训练数据构造。[已见与未见原图对照](../../d9_cls_exposure_gate/docs/d9_cls_exposure_gate_only_20261203.md) · [Wolpert，Stacked Generalization](https://www.sciencedirect.com/science/article/pii/S0893608005800231)
