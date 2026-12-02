# Task 0 逐图逐维配权与分类头四组对照

EMOTIC B5-C3、Task 0、seed 1。复用受保护全 TRAIN 三路，即此前逐图逐维实验的 C 来源。复用已校验的原生 Task CLS、保真映射、旧 Full 头以及正式锁定的逐图逐维门控。共用三路、评价人群、可靠 Face 掩码和每张原图的完整人物名单。TRAIN 为 4,817 张原图和 5,353 名评分人物，Validation 为 1,642 张和 2,285 人，Test 为 2,446 张和 3,142 人。

| 分类头 | 固定配比 | 逐图逐维配比 |
| --- | --- | --- |
| 冻结旧 Full 头 | 复算旧基准 | 复算已封存门控 |
| 从旧头小幅微调 | 只在固定配比后的 TRAIN CLS 上拟合分类头残差 | 只在同一门控融合后的 TRAIN CLS 上拟合另一份分类头残差 |

两组微调均以旧 Full 权重和偏置起步，增量零初始化。只有五类仿射头的权重和偏置增量可训练，三路、映射及两种配比规则均固定。每类增量权重行的 L2 范数上限为对应旧权重行的 10%，偏置增量的绝对值上限为 0.25。CPU 全批 AdamW，seed 1，学习率 0.003，权重衰减 0.01，无调度，正式 100 步、预检 10 步。目标为原图等权的五类 BCE，加 0.01 倍的归一化残差平方均值。步数及约束预先锁定。逐图逐维门控在前轮已经用过当期 TRAIN，本轮测试是在同一既有门控下微调读出能否补偿效果。

两个冻结组须重放上轮相同 CLS 的预测和指标。微调组零残差须复现同配比下的冻结组。比较各配比下微调的增益、各分类头下逐图逐维的增益，以及两种头之间逐图逐维增益的变化。只有微调分类头后，逐图逐维超过同微调条件下的固定配比，才支持旧头限制了这版门控。两组微调都有收益时，依照两种差值判断新增收益主要来自读出还是配比。

输入检查点和缓存继承自 `../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/` 的正式或预检封存。先校验该封存，再使用 TRAIN 拟合两个头，完成和封存四组 Validation 后读取旧 Test 缓存。日志保存在 `./logs/d9_cls_readout_factorial/seed1/`，拟合参数、逐类 AP、图均 BCE、逐人预测、对照差值和封存在 `./output/d9_cls_readout_factorial/seed1/`。

```bash
bash scripts/emotic/run_d9_cls_readout_factorial.sh smoke
bash scripts/emotic/run_d9_cls_readout_factorial.sh formal
```
