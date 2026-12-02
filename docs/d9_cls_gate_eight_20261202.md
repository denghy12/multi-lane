# B5-C3 八阶段逐图逐维 CLS 融合

复用上一轮 Task 0 的全 TRAIN C 来源、冻结三个分支、保真映射及旧 Full 头。Task 0 直接复用封存的逐图逐维参数。Task 1–7 各自在新增类别的当期 TRAIN 原图上拟合自己的门控。旧任务门控沿用该任务首次拟合的版本。八阶段每次评价截至当期已见的全部类别，从 5 类逐步增加到 26 类。

配权输入沿用完整人物名单上的每路 CLS 平均池化。Face 只使用可靠的脸。拟合折内共享 PCA 将每路 512 维摘要压到 32 维，拼接三路摘要和可靠脸比例。宽 16 的门控网络输出 Person、Face 各四个系数，各乘一套可训练方向，得到两个逐维偏移。偏移使用 `0.25 × tanh` 限幅，Full 参考偏移为零。固定起点为 Full／Person／Face 0.64／0.16／0.20。每位人物按人脸掩码重新归一化。三路旧仿射头在 Full 坐标内作保真映射，零调整逐值复现原有固定配比。

CPU 全批 AdamW，seed 1、学习率 0.003、权重衰减 0.01、原图等权 BCE，另加 `0.001 × mean((偏移 / 0.25)²)`。以原图为单位三折，用汇总折外 mAP 选 20／50／100 步，平分时看 BCE 再看更少的步数。小样本预检用 5／10／20 步。选择后在任务当前全部 TRAIN 上重拟合。GPU0 提取冻结的 Task CLS，每批最多 64 人，沿用原确定性裁剪和 autocast。在同一套 CLS 上重算固定配比，与签名旧分数作对照。

以最终冻结 checkpoint 提取八条 Task CLS 路径，对每阶段按原有官方评分人物和累计标签评价。核对旧头参数以及同一阶段旧分数与新提取 CLS 重算后的一致性。用统一 Validation 封存文件绑定八个门控、代码和中间产物，完成后读取 Test。报告八阶段累计 mAP、末阶段 26 类 mAP 和八阶段平均 mAP，保留逐类 AP、图均 BCE 和逐人物预测。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_cls_gate_eight.sh smoke
CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_cls_gate_eight.sh formal
```

源 checkpoint 在 `../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full`。Task 0 参数来自 `../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/`，按运行模式复用对应封存。日志在 `./logs/d9_cls_gate_eight/seed1/`。原生 CLS、门控、分折、预测、指标和封存在 `./output/d9_cls_gate_eight/seed1/`。
