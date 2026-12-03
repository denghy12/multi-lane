# 门控看到更多 CLS 维度后，能否更可靠地调权？

在 EMOTIC B5-C3 字母序 Task 0–7 比较固定比例、每视图 PCA 32、128 和 512 维。三个学习版本只改变门控可以读取的原图特征维数。所有版本都用目标人物的完整 512 维表示融合，在相同 Validation 和 Test 人物上按阶段评价。

## 训练和评价

使用原全 TRAIN 的三路、保真投影与旧 Full 分类头。三者冻结。按旧评分名单分别拟合各任务的门控，至后续阶段冻结旧任务门控。每张原图在每个任务头上生成一套权重，多人共用基础权重。没有可靠脸的人物屏蔽 Face 并重新归一化。

每个任务合并其 TRAIN 中 Full、Person 和可用 Face 的原图摘要；共用中心及完整正交 PCA 基底，不白化。三组分别读取前 32、128、512 个主成分。512 维保留全部原图摘要信息。各组仍提供可靠脸占比，维持原输入的尺度与缺脸规则。扩维门控复用窄门控的共同输入连接、其他层及输出方向初值，新增输入列零初始化并参与训练。隐藏层宽 16，Person、Face 各学习四个逐维修正方向，输出偏移仍为 0.25 × tanh。基础权重为 Full 0.64、Person 0.16、Face 0.20。

seed 1，CPU 全批 AdamW，学习率 0.003、权重衰减 0.01，不使用调度。原图等权多标签 BCE，并加 0.001 倍已归一化偏移平方均值。正式学习组每任务拟合 100 步，与版本①在各任务选定的预算相同。预检沿用归档的各任务预检预算。每组都从共同起点拟合；扩大输入会增加门控第一层的可训练参数。

旧八任务源位于 `../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1`，Task 0 TRAIN 捕获在 `../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1`。原全量三路及任务头来自 `../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full`。实验入口为 `bash scripts/emotic/run_d9_pca_width_eight.sh smoke` 与 `bash scripts/emotic/run_d9_pca_width_eight.sh formal`。输出目录 `output/d9_pca_width_eight/seed1`，日志目录 `logs/d9_pca_width_eight/seed1`。

先封存 Validation，再评价 Test。与旧八任务归档核对人物、标签、固定融合和 32 维对照。按逐人预测独立重放各阶段的 mAP、逐类 AP 与原图等权 BCE。最终 26 类用原图为单位进行 400 次配对重采样，并对三个学习版本分别做 20 次同条件换图：同组原图的完整人数与可靠脸排列相同，只互换门控给出的比例，保留各自 CLS 与标签。
