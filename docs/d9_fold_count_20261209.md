# Task 0 原图折数比较

比较 K=2、3、5。五折归档只读复用。全量三路、projection、冻结旧 Full 头及 PCA 为各组共同参考。每张原图只使用对应未见过该图的折模型产生原生 CLS。既有公共 Full 头和 PCA 来自全 TRAIN，折外范围仅指原始三路 CLS。

## 数据与预算

EMOTIC B5-C3 Task 0、seed 1，TRAIN 4,817 原图、5,353 评分人物，Validation 1,642 图/2,285 人，Test 2,446 图/3,142 人。按原图平衡人数与五类正负标签。二折各模型看约 50% 的不同训练图，三折约 66.7%，五折约 80%。各折同为 30 轮、每轮采样 5,353 人次、batch/microbatch 64、每套 2,520 次更新，因此比较相同单套优化预算下的折数效果，K 大时总训练成本更高。

三路从 ../CODE_DDP/pretrained/clip/ViT-B-16.pt 初始化，历史预处理与冻结规则，BF16，Adam 主体学习率 0.0125、Adapter 0.0004，weight decay 0，epoch cosine。主损失 BCE，Adapter ASL gamma_neg=9.8、gamma_pos=0、clip=0.05。每套 workers=2。原图与可靠人脸名单源于 ../multi-lane-main/datasets/EMOTIC 和 ../emotic_benchmark_runs/multi_lane_face_test_manifest_v0.1/face_manifest_train_val_test_v1_20260909。

门控使用 B 组原图汇总输入，PCA 32 维、MLP 隐藏层 16、完整 512 维融合，Full softmax 前分数固定 1、Person/Face 每图每维可学习，缺可靠脸按人屏蔽。融合头与投影固定，按原图等权 BCE，CPU float64 AdamW 全批 100 步、lr 0.003、weight decay 0.01。三组从同一初始化出发，使用相同全 TRAIN 样本。

## 执行

入口 `bash scripts/emotic/run_d9_fold_count.sh smoke`，成功后运行 `bash scripts/emotic/run_d9_fold_count.sh formal`。GPU0 最多并发两个独立折，每任务预留 9GB，启动前核验显存。smoke 为真实小人群、一轮、batch4，门控5步。正式新训2+3共5套，五折原生CLS从 ../multi-lane-main-d9-full-train-oof-cls 读取原身份签名。阶段1保持原epoch恢复点。结果 output/d9_fold_count/seed1，日志 logs/d9_fold_count/seed1。

## 评估

三组的第二阶段各用完整TRAIN，只切换折数来源。使用同一全量三路缓存给Val/Test提供CLS。Validation mAP最大选择K（并列优先较小K），封存后才读取Test。报告各预先声明K的Test而不据此再选K。包括同条件TRAIN均值和20次匹配原图换图；按原图400次配对重采样比较mAP/BCE。性能结论限Task0、seed1；置信区间体现评估图抽样，未覆盖训练种子或分折随机性。

## 当前状态

完整真实 smoke 已通过。K5 重拟合 B 门控与历史参数最大绝对误差 1.99e-14。正式于 2026-12-09 启动，代码 18a2f4681ee169eceb69cf7d14c7eab743fe6997，GPU0 最多双折，tmux d9_fold_count_20261209。两端 HEAD/upstream 一致，代码树 clean。二折两套正在训练，三折三套排队。正式结果待完成。
