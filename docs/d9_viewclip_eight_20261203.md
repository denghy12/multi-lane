# 用三个视图各自的图文相似度判断增权收益

对同一名 EMOTIC 人物、同一种情绪，分别考察多信 Full、Person 或 Face 会不会降低误差。Task 0–7 采用 B5-C3 字母序，seed 1。每阶段拟合新任务头的配比，评价截至当期的全部类别。旧任务门控在后续阶段冻结。

## 对照与来源

使用全 TRAIN 分支及原任务人物队列。固定旧 Full 头与保真投影。复用八任务缓存 `../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1`；Task 0 TRAIN 的原始特征来自 `../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1`。原三路和分类头来自 `../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full`。

原始 CLIP ViT-B/16 检查点在 `../CODE_DDP/pretrained/clip/ViT-B-16.pt`。编码原图、目标人物的裁图及可靠人脸裁图。三路分别与固定英文提示 `This photo shows {emotion} emotion.` 计算归一化余弦。一个阶段只用截至该头引入时的对应类别。分支的 sigmoid 分数和原版 CLIP 余弦作为两种输入记录。

从每名人物的有效固定比例出发，某一路增加 5 个百分点，另外两路按原占比让出份额。每个视图、每个情绪的训练目标是该动作带来的 BCE 降低量，负值表示有害。不可用的人脸不参与动作。两款低容量回归分别读取三个任务分数，或在相同基础上加三个 CLIP 余弦；按原图三折生成门控训练用的折外收益，再以该任务全部 TRAIN 拟合用于推理的收益模型。折分隔离第二阶段，三路在第一阶段已见过 TRAIN。

同图人物的预计收益汇总后供整图门控使用，每名人物用自己的 CLS 和可靠脸掩码计算最终分类结果。两个门控的基础架构相同。每路 32 维 CLS 摘要、宽 16 的隐藏层、rank 4、偏移上限 0.25，初始权重 0.64/0.16/0.20，缺脸重归一化为 0.80/0.20/0。回归 L2 系数 1。门控的损失为原图等权多标签 BCE 加原有偏移正则 0.001。固定 CPU 全批 AdamW，学习率 0.003，权重衰减 0.01，无调度，正式 100 步。无反馈的验证与测试用于报告。

比较同 CLS 固定、三路任务分数预测收益并接入门控、再加各视图 CLIP 的完整版本。每个阶段输出累计 mAP、逐类 AP 与图均 BCE。并以相同名额比较两个模型挑出的增权动作是否确实降低误差，单查 Face ≥ 0.5 且另两路 < 0.5 的人×类组合。正式结果保存于 `output/d9_viewclip_eight/seed1/formal`，日志在 `logs/d9_viewclip_eight/seed1`。入口为 `bash scripts/emotic/run_d9_viewclip_eight.sh smoke` 与 `bash scripts/emotic/run_d9_viewclip_eight.sh formal`。
