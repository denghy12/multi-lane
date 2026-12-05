# EMOTIC 全 TRAIN 第二阶段损失八任务对照

## 实验问题

在三路特征和分类头一致时，换损失能否让逐图逐维的比例在新图上更有用？Task 0 中，ASL-4 和加权 BCE 相比原 BCE 减少了 mAP 损失，但本图调权低于固定比例和同条件换图。本轮把这几种方法都扩到八个增量任务，并加入两种来自论文的多标签损失。各组固定配置后统一评估，按原图估计差值和不确定性。[上一轮 Task 0 结果](d9_full_train_gate_loss_results_20261205.md)

## 对照与参数

| 组别 | 第二阶段目标 |
|---|---|
| 固定 | 可靠脸 Full／Person／Face 为 64%／16%／20%，不可用脸为 80%／20%／0% |
| BCE | 原图等权 BCE，重新拟合逐图逐维门控 |
| ASL-4 | `gamma_neg=4, gamma_pos=0, clip=0.05`，沿用项目对调节因子停止梯度的做法 |
| 加权 BCE | 用当期 TRAIN 原图等权估计每类正例率 `q_c`，正负因子为 `1 / sqrt(2 q_c)`、`1 / sqrt(2 (1 − q_c))`，截到 [0.5, 3] 后按类归一化 |
| BCE 加排序保护 | BCE 加权重为 0.1 的 hinge，保护固定比例已排对的跨图近邻，各类等权。每个正例最多 8 个配对，优化阈值为原分差的一半 |
| Distribution-Balanced Loss（DB Loss） | 人物的标签共同出现频次影响重采样权重，控制长尾和负例影响。用作者 COCO 代码参数，映射 `α=.1, β=10, γ=.2`，focal 指数 2、乘数 2，负 logit 缩放 2，初始化偏置系数 .05（发布实现的有效系数 .025），无额外归一化 |
| Hill | 给中等分数的未标注项更多惩罚，对高置信未标注项减重。作者实现默认 `λ=1.5`、正例 margin 1、正例 focal 指数 2 |

ASL、加权 BCE 和排序保护沿用 Task 0 选定的配置。DB Loss 的共现权重和标签频率只用当期 TRAIN 人物计算。Hill 研究缺标注的多标签学习，本轮检验这一训练假设是否有帮助，EMOTIC 中高分未标注项的真实含义待验证。两个新增损失按作者参数各跑一档。六个学习组统一以原图等权归约主损失，及权重为 0.001 的偏移正则。BCE 加排序保护另有上表的配对项。

- EMOTIC 字母序 B5-C3，Task 0–7，seed 1。每个任务使用原协议官方全部 TRAIN 计分原图和人物。同图的全部可见人物参与门控，计分沿用当期标注名单。逐个任务拟合自己的门控，后续累计评价复用前面已锁定的任务头。
- 固定第一阶段的三路 CLS、对齐 projection 和旧 Full 头。沿用 ViT 及三路权重所在的 `../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full`，复用由它们封存的 CLS。每路 PCA 保留 32 维供门控读取，16 维隐藏层，Person、Face 各 4 个逐维调整方向，融合计算用 512 维，偏移上限 0.25。所有学习组从固定比例的门控初值开始。
- CPU float64，AdamW 全批训练，batch 为当前任务全部合法 TRAIN 人物，正式 100 步，学习率 0.003、权重衰减 0.01、无 scheduler。真实预检只做 Task 0，每组 5 步。推理用原图的人物 CLS 现场生成一套逐维比例，并按每人的可靠脸掩码归一化。
- 输入为 `../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1/{smoke,formal}` 和 Task 0 全 TRAIN 输入 `../multi-lane-main-d9-cls-anchored-gate/output/d9_cls_anchored_gate/seed1/{smoke,formal}`。旧 BCE 和固定比例的逐人结果只用于回归核对。
- 入口为 `bash scripts/emotic/run_d9_full_train_loss_eight.sh smoke` 和 `bash scripts/emotic/run_d9_full_train_loss_eight.sh formal`，输出 `output/d9_full_train_loss_eight/seed1/`，日志 `logs/d9_full_train_loss_eight/seed1/`。
- 产物包括拟合记录、模型状态、Validation 封存、两个划分的八阶段逐人预测、逐类 AP、最终 mAP、八阶段平均 mAP、图均 BCE 和独立复算。最后阶段的比例做 20 次同人数和可靠脸结构换图。400 次成对重采样对比本图减固定、本图减原 BCE 和本图减同条件换图，重采样单位为原图。真实预检使用 12 次重采样。mAP 观察排序，图均 BCE 观察概率误差。

## 论文与实现

- Ridnik 等，Asymmetric Loss for Multi-Label Classification，ICCV 2021。[论文](https://openaccess.thecvf.com/content/ICCV2021/html/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.html)
- Wu 等，Distribution-Balanced Loss for Multi-Label Classification in Long-Tailed Datasets，ECCV 2020。本轮保留发布的 COCO 配置口径。[论文](https://arxiv.org/abs/2007.09654) · [作者的 COCO 配置](https://github.com/wutong16/DistributionBalancedLoss/blob/master/configs/coco/LT_resnet50_pfc_DB.py)
- Zhang 等，Simple and Robust Loss Design for Multi-Label Learning with Missing Labels。[论文](https://arxiv.org/abs/2112.07368) · [作者实现](https://github.com/xinyu1205/robust-loss-mlml/blob/master/src/loss_functions/losses.py)
