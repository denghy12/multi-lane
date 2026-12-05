# EMOTIC 全 TRAIN 折外 CLS 八任务对照

## 实验问题

Task 0 的折外 CLS 门控超过固定比例和等训练量已见组，同条件 TRAIN 平均比例也有相近提高。本轮把同一设计扩到字母序 B5-C3 的 Task 0–7。主要比较最终 26 类和八个累计阶段的 mAP，同时判断改善是否依赖每张图自己的权重。[Task 0 折外结果](../../d9_full_train_oof_cls/docs/d9_full_train_oof_cls_20261205.md)

## 原图折、训练预算与来源

| 任务 | 全 TRAIN 原图 | 全 TRAIN 计分人物 | 每轮更新 | 每折正式更新 |
|---:|---:|---:|---:|---:|
| 0 | 4,817 | 5,353 | 84 | 2,520（复用） |
| 1 | 4,103 | 4,394 | 69 | 2,070 |
| 2 | 806 | 861 | 14 | 420 |
| 3 | 8,557 | 9,931 | 156 | 4,680 |
| 4 | 3,685 | 4,352 | 68 | 2,040 |
| 5 | 2,309 | 2,536 | 40 | 1,200 |
| 6 | 562 | 627 | 10 | 300 |
| 7 | 1,402 | 1,526 | 24 | 720 |

- 用这个项目已封存的官方 TRAIN 人物和标签。保留 Task 0 的五个原图折，从全部任务合并得到的合法原图中，为其它图片补分固定折。**一张图无论出现在哪个任务，都落在同一折，同图的所有人都跟随同一张原图。** 折模型在此前及当前各阶段始终跳过该折，排除以前任务看过同图导致的暴露。
- 复用五个 Task 0 折模型和门控的已封存参数、角色、训练记录、CLS 及配比诊断均值。每折从相同的分支 checkpoint 续跑 Task 1–7；不跳过任务或改变对应标签。每个训练 epoch 从合法四折人物中补采到该任务的历史全 TRAIN 人次，再逐轮核对原样本和更新预算。还有 11,430 次更新/折。历史同预算参考约 164 分钟，首次启动、跨 GPU 读图竞争、后续 CLS 与评分额外计时。
- GPU0–4 各一折，开跑前查空闲。seed 1，预训练 CLIP ViT-B/16，保留历史冻结骨干、第 9 层跨视图注意力和各分支原分类头及冻结规则。保护三路梯度，主体 BCE、Image Token Adapter ASL（`gamma_neg=9.8, gamma_pos=0, clip=0.05`）。正式用 BF16、batch 及 microbatch 64、workers 2、每任务 30 轮，Adam 主体 lr 0.0125、Adapter lr 0.0004、权重衰减 0、epoch 余弦调度。非有限值用同 batch FP32 重放。预检采用已封存的各任务小批原图，Task 1–7 一轮、batch 及 microbatch 4，分别走完整八任务路径。
- 全量已见组用原全 TRAIN 三路。等量循环已见组用见过该图的相邻折模型，折外组用始终没见过该图的本折模型。三个组都用当期全部 TRAIN 的同一批原图、完整可见人物、当期评分人物和真实标签。后两个组共享五套分支模型和相同阶段的训练预算。
- CPU float64 训练第二阶段门控，固定原有三路与保分 projection、冻结旧 Full 头。全量 TRAIN 原图摘要拟合同一套每路 32 维 PCA。融合完整 512 维。Person 和 Face 各 4 个逐维方向，门控隐藏层 16，偏移上限 0.25，原图等权 BCE 加 0.001 偏移正则。正式 100 步 AdamW 全批，lr 0.003、weight decay 0.01、无调度，预检 5 步。可靠脸的原固定 Full／Person／Face 为 64%／16%／20%，无可靠脸为 80%／20%／0%。离折激活使用共同 Full 头作保分对齐，额外报告五折端点评估的迁移差。

## 路径与验证

- 数据 `../multi-lane-main/datasets/EMOTIC`，骨干权重 `../CODE_DDP/pretrained/clip/ViT-B-16.pt`。历史全 TRAIN checkpoint、当期名单及更新数源于 `../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full`。
- 已封存完整人物的关键输入是第一轮折外 `../multi-lane-main-d9-full-train-oof-cls/output/d9_full_train_oof_cls/seed1/{smoke,formal}`、Task 0 单任务锚点 `../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/{smoke,formal}` 和八任务共同评分源 `../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/{smoke,formal}`。历史八任务 BCE 门控用于参数和同批预测回归检查。
- 入口 `bash scripts/emotic/run_d9_full_train_oof_eight.sh {smoke,formal}`。成果 `output/d9_full_train_oof_eight/seed1/`、日志 `logs/d9_full_train_oof_eight/seed1/`，包含原图折名单、逐阶段训练、冻结 checkpoint、原始 CLS、门控、Validation 封存、八阶段逐人预测、各类 AP、图均 BCE、换图和以原图为单位的配对区间。
- 先跑真实预检，随后使用同一全量三路对比固定、三个门控的本图、同条件 TRAIN 均值和同条件换图。八个阶段都报告 Validation 和 Test mAP，20 次换图和 400 次配对重采样放在最终 26 类，预检为 12 次重采样。两划分先后严格照此：八阶段 Validation 全部封存后，才读取或提取 Test。
- Test 主对照使用专用于八阶段的统一原图批次。首阶段的 gate 参数复用 Task 0 预先封存值，分数与原单任务报告可能有小幅组批差异。五折均按最终累计 checkpoint 读取冻住的各任务 lane，用于核对结论会否随评估三路的训练规模改变。
