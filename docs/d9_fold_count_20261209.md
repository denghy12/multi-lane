# Task 0 原图折数比较

比较 K=3、5、7。用户于2026-12-09要求停掉二折并换七折，二折训练已中断，后按用户明确要求清理了二折专属产物。五折归档只读复用。全量三路、projection、冻结旧 Full 头及 PCA 为各组共同参考。每张原图只使用对应未见过该图的折模型产生原生 CLS。既有公共 Full 头和 PCA 来自全 TRAIN，折外范围仅指原始三路 CLS。

## 数据与预算

EMOTIC B5-C3 Task 0、seed 1，TRAIN 4,817 原图、5,353 评分人物，Validation 1,642 图/2,285 人，Test 2,446 图/3,142 人。按原图平衡人数与五类正负标签。三折各模型看约66.7%的不同训练图，五折约80%，七折约85.7%。各折同为 30 轮、每轮采样 5,353 人次、batch/microbatch 64、每套 2,520 次更新，因此比较相同单套优化预算下的折数效果，K 大时总训练成本更高。

三路从 ../CODE_DDP/pretrained/clip/ViT-B-16.pt 初始化，历史预处理与冻结规则，BF16，Adam 主体学习率 0.0125、Adapter 0.0004，weight decay 0，epoch cosine。主损失 BCE，Adapter ASL gamma_neg=9.8、gamma_pos=0、clip=0.05。每套 workers=2。原图与可靠人脸名单源于 ../multi-lane-main/datasets/EMOTIC 和 ../emotic_benchmark_runs/multi_lane_face_test_manifest_v0.1/face_manifest_train_val_test_v1_20260909。

门控使用 B 组原图汇总输入，PCA 32 维、MLP 隐藏层 16、完整 512 维融合，Full softmax 前分数固定 1、Person/Face 每图每维可学习，缺可靠脸按人屏蔽。融合头与投影固定，按原图等权 BCE，CPU float64 AdamW 全批 100 步、lr 0.003、weight decay 0.01。三组从同一初始化出发，使用相同全 TRAIN 样本。

## 执行

入口 `bash scripts/emotic/run_d9_fold_count.sh smoke`，成功后运行 `bash scripts/emotic/run_d9_fold_count.sh formal`。GPU0 训练最多3并发，按实时显存准入；每新折7168 MiB、全局余量1024 MiB，新epoch完成后额外预留512 MiB。特征提取沿用原队列，最多2并发。smoke 为真实小人群、一轮、batch4，门控5步。正式训练3+7共10套，五折原生CLS从 ../multi-lane-main-d9-full-train-oof-cls 读取原身份签名。阶段1保持原epoch恢复点。每K模型仍在output/d9_fold_count/seed1/kK；新比较结果在output/d9_fold_count/seed1/compare_3_5_7，日志logs/d9_fold_count/seed1。

## 评估

三组的第二阶段各用完整TRAIN，只切换折数来源。使用同一全量三路缓存给Val/Test提供CLS。Validation mAP最大选择K（并列优先较小K），封存后才读取Test。报告各预先声明K的Test而不据此再选K。包括同条件TRAIN均值和20次匹配原图换图；按原图400次配对重采样比较mAP/BCE。性能结论限Task0、seed1；置信区间体现评估图抽样，未覆盖训练种子或分折随机性。

## 当前状态

二折曾停在第12轮，随后按用户要求清理正式/smoke断点、CLS缓存和专属日志，释放服务器约233.29 MiB；已核验三折、七折清单和新比较预检文件未变。旧混合汇总仅作历史留痕，不用于本轮。新3/5/7完整真实smoke通过，K5重拟合B门控与历史参数最大绝对误差1.99e-14。正式训练已启动，会话d9_fold_count_357_20261209，代码d4a525b59920358e6c4897b419d79b7eac427b1c，两端HEAD/upstream一致。先K7再K3，GPU0按实时余量最多三个独立训练折并行。GPU0上同时出现其他计算进程，因此实际并发可能低于上限。正式评分尚未完成。

## GPU0 调度修正

2026-12-09用户要求提高显存利用。旧队列中宿主机与容器PID不一致，造成已占显存被重复预留。训练改为最多3并发，每新折7168 MiB、全局余量1024 MiB；本次启动完成新epoch后额外预留降至512 MiB。特征提取维持原队列、最多2并发。训练数据、batch、学习率、更新次数及数值流程未改。旧Full头、projection、门控与Validation/Test协议未改。中断未完成epoch后恢复并重放该epoch，已完成epoch不重复更新。GPU已100%计算利用率，显存增加本身不视为加速证据。

## 2026-12-09 GPU0 已提升为两折实际并行

显存调度修正通过本地/远程五项测试及复用smoke端到端校验。运行代码 `d6d03fd4e805fd4b7fa37c1e77a495434851e4e1`，新会话 `d9_fold_count_gpu0_fill_20261209`；仅停止本实验原进程组，从七折fold0的第22轮完整断点恢复。已核验fold0完成第23轮、fold1完成第1轮，两者均84次更新、skipped=0、fp32_retries=0，各轮约97.1/97.3秒。GPU0实测已用20558 MiB/总24564 MiB、空闲3524 MiB、计算利用率100%；其他三个训练主进程仍在。调度上限3，当前显存实际容纳2折，保留全局1024 MiB和每个已运行折512 MiB额外余量。每折实际约6 GiB，余量不足增加第三折。与此前本实验单折约72秒一轮相比，首轮观察本实验合计吞吐改善，未代表其他任务或整次运行加速结论。入口、训练和评估协议不变；新日志 `logs/d9_fold_count/seed1/formal_gpu0_fill_pipeline.log`，核验记录 `output/d9_fold_count/seed1/compare_3_5_7/formal/gpu0_fill_verified.json`。二折已清理，后续只比较3/5/7。
