# EMOTIC 全量训练中的少数情绪组批对照

比较两种 Full 单分支训练方式。随机组使用历史随机排列。配对组从相同排列开始，交换人物，为缺少某类正例的批次补入正例。每轮各人只出现一次，类别总数、批数、末批大小和训练步数一致。使用相同的人物与轮次确定图像增强，使两组对每个人看到的图像一致。这个增强调度和历史 seed 1 的顺序取随机数不同，实验基准为当轮配对的随机组。

B5-C3，26 类按字母顺序。每任务 30 轮，batch 64，seed 0、1、2，BF16。原始 CLIP ViT-B/16、原图、Full 自己的 BCE 和 Image-token Adapter-ASL，Adam 每任务重置，主学习率 0.0125，Adapter 学习率 0.0004，余弦衰减，无权重衰减。两个组从预训练骨干和同 seed 的任务参数开始。数据为服务器项目共同使用的 EMOTIC 原图和合法当期训练人物。

主比较为各 seed 配对的 Full 最终 26 类与八阶段平均 mAP，先看 Validation；正式配置运行前锁定，所有 Validation 都完成后统一评估 Test。额外把同一人的 Full 分数代入已归档的 seed 1 Person/Face 固定权重融合，测试 Full 的差异能否传到融合。三个 seed 共用这组辅助分支，seed 0/2 的该数值表示仅替换 Full 的控制实验。可靠脸使用 0.64／0.16／0.20，其他人使用 0.80／0.20／0。旧 Full 单路 seed 1 为 32.6217。

按历史 seed 1 每轮人物顺序复算，Task 0 共 2,520 个批次，其中 388 批没有 Anger，424 批没有 Aversion，73 批没有 Annoyance；Task 4 共 2,040 批，362 批没有 Fear。Task 2／6／7 的随机批次已覆盖当期每个标签。所有计数包含每轮较小的末批。

入口为 `bash scripts/emotic/run_d9_balanced_full.sh smoke` 与 `bash scripts/emotic/run_d9_balanced_full.sh formal`。输出在 `output/d9_full_balanced_batches/{smoke,formal}/seed*/{random,balanced}`，日志在 `logs/d9_full_balanced_batches/`。
