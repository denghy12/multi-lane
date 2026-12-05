# EMOTIC 全 TRAIN 逐图逐维融合的损失对照方案

**先在 Task 0 比较温和的 ASL、按正负例频率加权的 BCE，以及 BCE 加固定排序保护。** 固定比例和原 BCE 门控作为共同基准。本轮只改变第二阶段的训练损失，检验它能否减少新图上的错误调权，并让本图比例真正优于固定和换图。

## 已有结果和要解决的问题

- **历史 ASL 有小幅改善。** 旧全 TRAIN 实验用中间特征预测逐人的 logit 融合比例。将 BCE 换成 ASL（`gamma_neg=9.8, gamma_pos=0, clip=0.05`），最终 Validation mAP 从 41.0918 到 41.1665，Test 从 31.2295 到 31.2879，Test 八阶段平均从 38.4701 到 38.5071。同源固定比例的最终 Test 是 33.2019。它提供了相同数据下改损失可以影响表现的例子，当前逐图逐维 CLS 门控需要单独对照。[历史正式结果](../../../output/d9_sample_fusion/seed1_20261118/sample_full_asl/comparison_with_full_asl.json) · [历史训练协议](d9_sample_fusion_20261118.md)
- **当前结构能学着改排序，改法到了新图会失准。** 全 TRAIN 八任务中，BCE 加 Two-Way 类别内排序后，最终 Test mAP 从 33.0092 降到 32.9531。相比 BCE，它把 96,031 对同情绪正负人物改对，也把 110,532 对原先排对的人改错。固定比例为 33.1969，排序组同条件换图为 33.0050。[逐图逐维排序对照](../../d9_classwise_gate/docs/d9_classwise_gate_20261204.md)
- **Task 0 的正负比例因类而异。** 正式 TRAIN 有 5,353 名计分人物，五类正例依次为 Affection 761、Anger 154、Annoyance 300、Anticipation 4,249、Aversion 146。给容易识别的负例减重、平衡正负权重和保护原有排序分别对应不同问题。[Task 0 拟合记录](../../d9_classwise_gate/output/d9_classwise_gate/seed1/formal/fit/task0.json)

## 候选损失

| 损失 | 它会改变哪类梯度 | 本轮安排 |
|---|---|---|
| ASL | 给已经很容易判对的负例更小权重，将相对更多的学习量留给正例和难负例 | 主对照，轻／中强度两档 |
| 按正负频率加权的 BCE | 对每类按 TRAIN 中的正负比例重新加权，同一类、同一标签值的权重一致 | 一个对照，检验简单再平衡能否解释 ASL 的改善 |
| BCE ＋固定排序保护 | 对固定比例已排对的同类正负人物，惩罚融合后顺序被倒置或原有差距大幅收窄 | 主对照，两档保护强度 |
| Distribution-Balanced Loss | 同时处理标签经常一起出现、类别长尾和负标签过多 | 若前两种权重调整的收益集中在稀有类，再追加 |
| Smooth-AP／SOAP | 用可优化的方式逼近逐类 AP，更直接作用于排序 | 后续对照。旧的全 TRAIN Smooth-AP 用在另一版 logit 融合上，训练 AP 提高而 Validation、Test 都下降 |

ASL 来自 Ridnik 等，Distribution-Balanced Loss 来自 Wu 等。排序保护借鉴 Positive-Congruent Training 对「旧模型正确、新模型改错」的处理、Margin Preserving Training 保留分类分差，以及 RankDistil 保留排序的思路。这里提出的损失使用真实标签筛选正负人物对，是本项目的用法。Smooth-AP 原文研究检索，SOAP 原文研究不平衡分类的 AP 优化。 [ASL，ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.html) · [Distribution-Balanced Loss，ECCV 2020](https://arxiv.org/abs/2007.09654) · [Positive-Congruent Training，CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.html) · [Margin Preserving Training，AAAI 2026](https://arxiv.org/abs/2511.08322) · [RankDistil，AISTATS 2021](https://proceedings.mlr.press/v130/reddi21a.html) · [Smooth-AP，ECCV 2020](https://www.robots.ox.ac.uk/~vgg/research/smooth-ap/) · [SOAP，NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/0dd1bc593a91620daecf7723d2235624-Abstract.html) · [项目旧版 Smooth-AP 对照](r1_train_only_fusion_first_round_results_20261111.md)

## Task 0 对照与训练设置

| 组别 | 分类目标 | 首轮设置 |
|---|---|---|
| 固定比例 | 仅比较效果 | 可靠脸 Full／Person／Face 为 64%／16%／20%，其他人物屏蔽 Face 后为 80%／20%／0% |
| BCE | 原图等权的 BCE | 复现现有逐图逐维门控 |
| ASL-2、ASL-4 | 用 ASL 替换门控的 BCE | `gamma_pos=0`，`gamma_neg ∈ {2, 4}`，`clip=0.05`，`eps=1e-8`，沿用项目对调节因子停止梯度的做法 |
| 加权 BCE | 逐类给正负例设置固定权重 | 平方根反频率加权，限制单个因子并按 TRAIN 归一化 |
| BCE ＋排序保护 | 图等权 BCE 加排序保护项 | `λ ∈ {0.1, 0.3}`，两档都保留一半的固定排序分差作为开始惩罚的阈值 |

所有学习组从同一个 **固定比例对应的门控初值** 出发。只训练第二阶段的门控。冻结第一阶段的全 TRAIN 三路和各自分类头，沿用三路的封存 CLS、旧 Full 分类头、projection、每路 32 维 PCA 门控输入、16 维隐藏层，以及 Person 和 Face 各四个逐维方向。门控读取整张原图的完整人物名单，每张图输出一套逐维比例，按每人的可靠脸情况重归一化。计算融合时使用完整 512 维。推理时按本图的输入计算比例。

使用 EMOTIC 字母序 Task 0，seed 1。先沿用原协议的全部当期合法 TRAIN 人群，4,817 张原图、5,353 名评分人物。训练监督使用当前任务原名单，额外没有这五类正标注的可见人物仍可参与门控的原图摘要。Validation 有 1,642 张图、2,285 名评分人物，Test 有 2,446 张图、3,142 名。CPU float64 全批 AdamW，正式每组 100 步，学习率 0.003，权重衰减 0.01，无调度。沿用 0.25 的偏移上限和 0.001 的偏移正则。原图等权主损失先对每人的标签取平均，再对同图计分人物取平均。

## 损失的实现口径

**ASL 与加权 BCE。** ASL 降低低分负例对梯度的影响。复用项目 ASL 的逐元素计算和停止梯度约定，将聚合交给现有原图等权逻辑。历史 `gamma_neg=9.8` 留作敏感性参照。加权 BCE 中，用 TRAIN 原图等权计算每类正例率 \(q_c\)。正、负因子分别取 \((2q_c)^{-1/2}\) 和 \((2(1-q_c))^{-1/2}\)，截到 \([0.5,3]\)，再把每类在 TRAIN 上的平均因子归一到 1。这样既能看稀有正例是否得到更多监督，也能给 Anticipation 这类阳性占多数的类别保留负例的影响。验证实现时用 ASL 的 `gamma_pos=gamma_neg=clip=0` 对齐原图等权 BCE。 [ASL 作者实现](https://github.com/Alibaba-MIIL/ASL/blob/main/src/loss_functions/losses.py)

**排序保护。** 对同一种情绪，找固定比例已经排对的人物对。比如有「亲近」标注的甲在固定融合中比未标注的乙高 0.20 logit。逐图融合把这段差距压到 0.10 以下或把顺序反转时，才产生保护项损失。

$$
d_{ijc}^{0}=z^{\mathrm{fixed}}_{ic}-z^{\mathrm{fixed}}_{jc}>0,qquad
d_{ijc}=z^{\mathrm{gate}}_{ic}-z^{\mathrm{gate}}_{jc}
$$

$$
L=L_{\mathrm{BCE}}+\lambda\operatorname{mean}_{c}\operatorname{mean}_{(i,j)\in P_c}
\max\bigl(0,\tfrac12 d_{ijc}^{0}-d_{ijc}\bigr)
+0.001L_{\mathrm{offset}}.
$$

\(P_c\) 只用 TRAIN 的真实标签和固定分数构建。对每个有标注的人，在**不同原图**里找最多 8 个固定分数紧跟在他之后、该情绪未标注的人。同分按稳定的人物 ID 判定遍历顺序，固定分差为零的对不加入。先在每类内平均，再在有有效配对的类别间等权平均。固定比例已经排错的对由主 BCE 继续学习。报告拟合中保护项实际被触发的比例，并比较各组初步梯度、权重改动幅度及原图间的权重变化，帮助解释新增 loss 是否生效。

## 评价和推进条件

1. **先做数值预检。** 检查门控在初始偏移为零时能复现固定输出。复现 Task 0 BCE 的固定、动态分数和人数。检查 ASL 退化到 BCE，保护项在初始固定输出为零，在人为反转的有效正负对上为正。核对是否仅门控收到梯度。
2. **同批 Validation 评价后锁定。** ASL 两档和排序保护两档各按 Validation mAP 锁定一档。精确并列时看 Validation 原图等权 BCE，再选较温和设置。固定、原 BCE、加权 BCE 与这两档锁定的模型一并进入 Test。记录所有 Validation 候选及锁定规则。
3. **验证收益是不是来自本图。** 两个官方划分都报告逐类 AP、mAP 和用同一口径计算的图均 BCE。对每个学习组做 20 次同条件换图，匹配完整人数和可靠脸排列，只交换比例。用原图作为整体做 400 次配对重采样，重点比较本图减固定、本图减原 BCE、本图减自己换图。另报相对固定的「改对／改错／并列」人数对和比例。改错的分母是原固定排对的同类正负对，改对的分母是原固定排错的对。榜单前段可补报逐类精度，帮助解释 AP 和总反转率的差异。
4. **按结果判断是否扩到 Task 0–7。** 本图超过原 BCE，说明换损失对现有门控有帮助。本图还要同时超过固定和同条件换图，才能把排序收益归给逐图调权。优先要求 Validation 方向一致，且最终 Test 两项关键配对差值的 95% 区间均在零以上。区间跨零则记录估计收益和不确定性，先做重复种子或复核原图级推理。若两项差值均缺少支持，优先做已见 CLS 和第一阶段按原图折外生成的 CLS 对照。折外对照仍可让每张当期合法 TRAIN 图进入第二阶段。

拟执行入口会基于现有第二阶段训练与评估实现。实验代码放在独立分支，输入采用已封存的全 TRAIN CLS，输出拟放在 `output/d9_full_train_gate_loss/seed1/`，日志拟放在 `logs/d9_full_train_gate_loss/seed1/`。产物包括训练曲线、损失参数、锁定记录、逐人预测、分条件换图和配对区间。Task 0 对照已完成。报告 `docs/d9_full_train_gate_loss_results_20261205.md`。
