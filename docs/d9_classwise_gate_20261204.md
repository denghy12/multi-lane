# Task 0–7 给逐图逐维融合加入类别内排序监督

## 要回答的问题

在 EMOTIC 全 TRAIN 的三路基础上，从相同初值训练两组可微门控。上一轮按预计误差选择的门控略降了图均 BCE，mAP 基本不变。本轮用同一情绪下不同原图的人物形成比较，让类别内正例和负例的排序影响配比。看这种监督能否在 Validation 和 Test 上改善同类人物排序，并使本图配比比换图配比更有效。

固定比例是 Full／Person／Face 64%／16%／20%。同图人物在每个任务头共享逐维比例，某个目标人物缺可靠脸时屏蔽 Face，另两路归一化成 80%／20%（固定组）或相应的逐维比例（门控组）。所有方法按完整原图的目标人物名单现场算门控。评价沿用原封存的每阶段官方评分人物。

## 配置

- EMOTIC B5-C3 字母序 Task 0–7，seed 1。使用原全 TRAIN 的受保护三路和旧头，其任务特征来自原 CLIP ViT-B/16 预训练骨干。冻结分支、保真映射及旧 Full 头。两组使用每个任务相同的 TRAIN 名单、同一批完整人物 CLS 和每路 32 维 PCA 原图摘要。门控隐藏层宽 16，Person、Face 各四个逐维方向，偏移上限 0.25。融合保留完整 512 维，缺脸掩蔽规则一致。原阶段的门控参数在完成本阶段训练后冻结。
- 原图等权 BCE、门控偏移正则 0.001；新组多加 0.10 × 类别内排序损失。取 Kobayashi《Two-Way Multi-Label Loss》（CVPR 2023）式 (16)，固定一个类别，在整批评分人物中比较正例与负例，再按有正负例的类别等权平均。正例温度 2。写成 `softplus(logsumexp(负例 logits) + 2 * logsumexp(-正例 logits/2))`；类别内按论文用求和，向另一个类别转移不会直接影响当前类别的比较。
- CPU float64 全批 AdamW，正式每头 100 步，学习率 0.003，权重衰减 0.01，无调度。对照组从相同初值重训，用旧归档检验参数与结果复现。真实小规模预检运行 Task 0。训练和推理存档输入是封存的 CLS 等特征，推理比例每次用模型和本图特征现场生成。最终产物只保存训练后的参数和预测，推理不使用已存的按图权重。
- 在相同人数和可靠脸排列的小组内互换新旧门控产生的权重，保留接收图的 CLS。每轮交换同一个供体原图的全部任务头。20 次交换及按原图配对重采样 400 次；重点比较类别内排序组对固定、BCE 和自身换图的最终 mAP。Validation 完成封存后才评价 Test。两批都报告八阶段 mAP、图均 BCE、逐类 AP，以及八阶段平均。

## 输入和入口

- 各阶段 TRAIN、完整人物名单、冻结分支的评估特征来自 `../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/`。Task 0 TRAIN 特征取自 `../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/`。
- 过去的全 TRAIN 分支权重来源为 `../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full/`。当前 PCA 宽度对照的封存参数可用于核对 32 维对照。
- 在本实验工作树执行 `bash scripts/emotic/run_d9_classwise_gate.sh smoke` 后执行 `bash scripts/emotic/run_d9_classwise_gate.sh formal`。产物在 `output/d9_classwise_gate/seed1/`，日志在 `logs/d9_classwise_gate/seed1/`。
