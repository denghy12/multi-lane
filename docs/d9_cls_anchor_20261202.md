# 固定配比下从旧分类头起步的 CLS 特征修正

EMOTIC B5-C3、Task 0、seed 1。复用上一轮九组读出的原生 512 维 Task CLS、人群、旧分数与两套受保护三路 checkpoint。A 为等更新 90% 后仅使用分支未见的 496 张 TRAIN 原图、558 人，B 为同一三路上使用全量 4,817 图、5,353 人，C 为全 TRAIN 三路上使用同一全量人群。正式主比较为 C。B 和 A 同时改变第二阶段样本量和分支暴露构成。整个过程 CPU 运行。

## 让特征融合的起点复现旧判断

三路旧头都是仿射线性分类器，记为 \(W_vh_v+b_v\)。取 Full 的五类头 \(W_F,b_F\) 为融合后的冻结分类器。把 Person 和 Face 的 CLS 映射到 Full 旧头可读的坐标，使用

\[
u_v = h_v + W_F^+\big((W_v-W_F)h_v+b_v-b_F\big),\qquad u_F=h_F.
\]

\(W_F^+\) 是伪逆。检查 Full 的五个类别方向满行秩后，\(W_Fu_v+b_F\) 等于原本该路的判断。逐人按 0.64／0.16／0.20 加权三个 \(u_v\)，缺可靠脸时按 0.80／0.20／0，并让旧 Full 分类器读取融合结果。三路权重和为 1，因此零修正时在同一份缓存 CLS 上重现旧头加权输出。保持 float64 计算。历史原分数来自另一种分批和 autocast，另外报告历史分数和缓存 CLS 重算的数值差；修正组和保真组的直接比较使用同一份 CLS。

## 唯一学习项

只学 Person 和 Face 两路各自的 `512→4→5` 无偏置线性修正，再通过 Full 分类头行空间的固定正交基回到 512 维。每路 2,068 参数。最后一层零初始化，保证初始特征与保真组一致；每个样本的修正 L2 范数最多 0.05，原始 CLS 为单位范数。可靠脸掩码仍逐人执行，缺脸时不使用 Face。Full 的 CLS、三套旧头、保真映射和融合比例均冻结。训练只用当前五类标签的原图等权 BCE，CPU 全批 AdamW、100 步、学习率 0.005、权重衰减 0.01、seed 1，无调度。小样本预检 12 步。

先分别核对未改特征的旧头加权和特征保真输出，再测 A／B／C 各自在对应来源上的修正，报告五类 mAP、图平均 BCE、逐类 AP、修正范数和旧分数复现误差。对照保持评估名单、固定配比和冻结分类头相同。本次检验的是固定配比的小幅特征适配，逐图门控留待后续。两套 Validation 封存后才读取缓存 Test。

## 入口与产物

```bash
bash scripts/emotic/run_d9_cls_anchor.sh smoke
bash scripts/emotic/run_d9_cls_anchor.sh formal
```

缓存从 `../multi-lane-main-d9-cls-linear-data/output/d9_cls_linear_data/seed1/` 校验读取，原头来自其绑定的两个 Task 0 compact checkpoint。日志写入 `./logs/d9_cls_anchor/seed1/`，拟合参数、验证封存、预测和结果写入 `./output/d9_cls_anchor/seed1/`。
