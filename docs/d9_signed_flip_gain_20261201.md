# 逐类分歧和翻转稳定性是否能预测整图调权收益

使用 EMOTIC B5-C3 Task 0、seed 1 的等更新 90% 三路。冻结 CLIP、三路主体、跨视图交流和分类头。沿用先前三路未见的 496 张 TRAIN 原图、1,642 张 Validation 原图、2,446 张 Test 原图及相同原预测档案。每张原图只选择一次动作。使用完整人物名单的分数和 Face 可用性来汇总预测收益，标签只用于拟合和评分。

## 训练与比较

- 从固定 Full／Person／Face 配比 0.64／0.16／0.20 出发。Person 增权从 Full 转移 0.05，Face 增权从 Full 和 Person 按原相对比例转移 0.05。无可靠脸人物屏蔽 Face 后重新归一化。
- 对每个当前情绪，读取固定融合 logit、Person 和 Face 增权分别造成的带方向 logit 偏移及 Face 可用性，估计这一情绪的标注概率。两组使用同样的全批逻辑回归。一组只用原图，另一组增加该人物该情绪的各路概率在同步水平翻转前后的绝对变化。每个标准化斜率的平方惩罚系数同为 0.05／4，截距无惩罚，标准化仅从拟合图取得。按 TRAIN 原图分三折、seed 1，折外预测后在全部留出 TRAIN 重拟合。拟合不使用 Adam、学习率和调度。
- 用估计出的标注概率计算对固定融合的期望 BCE 降幅。同图所有人物和五类平均后，在保持、增权 Person、增权 Face 中选择正向收益最大的动作，否则保持。最终打分使用原图预测。翻转同步施加到三个标准裁剪张量及一切对应的证据副本，以采集这套系统对同一变化的整体反应。
- 验证固定配比、逐类分数、逐类分数加翻转变化，以及同组交换翻转特征与同组交换已选动作的两种对照，各 50 次。匹配组按完整人物名单中的顺序化 Face 可用性和人数划分，交换动作保留各动作总次数。报告各动作的收益预测和真实收益、建议增权图中实际 BCE 的变化、按图 BCE、当前五类 mAP、各动作次数。先封存 Validation 和拟合产物，再读取 Test。单一任务、单个 seed，用于检验线索是否值得扩大验证。

## 入口与产物

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_signed_flip_gain.sh smoke
CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_signed_flip_gain.sh formal
```

独立 worktree 复用 `../multi-lane-main-d9-holdout-equal-updates/output/d9_equal_updates/seed1_20261119/formal` 及下载好的 CLIP。原图、人脸名单、裁剪和 Task 0 来源校验沿用上一轮，GPU 推理每批最多 64 人、两个数据加载进程。日志写入 `./logs/d9_signed_flip_gain/seed1/`，完整人物每类预测、拟合参数、逐图决策、指标和封存记录写入 `./output/d9_signed_flip_gain/seed1/`。
