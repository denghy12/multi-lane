# 遮住目标人物后 Full 还给高分，这条线索能教会门控调权吗？

## 两个需要分别验证的问题

1. 对 Full 原图分数至少为 0.5 的人物和情绪，按遮住目标人物后分数仍至少为 0.5，还是降到 0.5 以下分两组。看哪组里未标注这个情绪的人更多。对照在同一张图上遮住一块与人物框形状和面积完全相同的背景，把正负先后与 BCE 结合起来检查。
2. 在此前的原图级门控里，加入由遮挡产生的 Full 分数变化，比较原 BCE 门控、目标遮挡组和等大小背景遮挡组。效果比较以固定比例、自己的门控权重、同条件换来的权重为基准。另只交换目标遮挡的输入，原图 CLS 仍由门控自己读取，用于核对是否必须把线索配给正确的图片。

CLEF 用额外训练的背景分支估计有害的背景影响。本轮参考它遮住目标人物的设计，用同一个冻结 Full 读原图、目标遮挡和等大小背景遮挡。遮挡结果只用作门控输入及诊断。真正被融合的是原来的三路 512 维 CLS。 [CLEF 原论文](https://openaccess.thecvf.com/content/CVPR2024/html/Yang_Robust_Emotion_Recognition_in_Context_Debiasing_CVPR_2024_paper.html)

## 训练与评价

- EMOTIC 字母序 Task 0，seed 1。阶段一使用原全 TRAIN 的三路检查点，从 CLIP ViT-B/16 冻结骨干训练而来。阶段二用 4,817 张 TRAIN 原图、5,353 名评分人物，输入评分采用整张原图对应的完整人物名单。Validation 有 1,642 张原图、2,285 名评分人物。Test 有 2,446 张原图、3,142 名评分人物。
- 在 Full 的 224 输入里用固定中性色覆盖目标人物框。对照矩形在同一输入里与目标矩形同宽同高，不与该图任何可见标注人物框相交。对照不可用的人在两种遮挡门控的额外输入中同时排除。两组按合格人物平均每类的原图减遮挡 logit，只用 TRAIN 统计量标准化。某图无人合格时额外输入为零。人物框与其他人的重叠情况单列检查。
- 三组共用每路 32 维图级摘要、Person 和 Face 各四个逐维方向的门控、原 projection 和旧 Full 分类头。门控按原图输出每个特征维度的三路比例，实际融合完整 512 维。没有可靠脸的人屏蔽 Face，再归一化。同图人物共享基础比例。
- Full 三种输入前向用 GPU 0、batch 32、FP16 autocast，分类头分数按 FP32 计算。门控 CPU float64、全批 AdamW、正式 100 步，学习率 0.003、权重衰减 0.01、无调度。三组均为图等权 BCE 加门控原有 0.001 偏移正则，新输入的连接权重从零开始。预检仅用于检查流程。
- 用相同完整人数、可靠脸排列及额外特征可用性做 20 次换图。用原图作为整体做 400 次配对重采样。Validation 完成后封存拟合参数、捕获和结果，再打开 Test。评价分别报告 mAP、图均 BCE 和分组人数。旧阶段一模型、原始 CLS、人物名单与评分由签名归档复核。

入口为 `bash scripts/emotic/run_d9_clef_context_gate.sh smoke` 和 `bash scripts/emotic/run_d9_clef_context_gate.sh formal`。TRAIN 归档位于 `../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/`。Validation、Test 的旧冻结 CLS 位于 `../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/`。正式产物位于 `output/d9_clef_context_gate/seed1/formal/`，日志位于 `logs/d9_clef_context_gate/seed1/`。
