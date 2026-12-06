# 另外两种 EMOTIC 增量策略的折外门控与图文修正

2026-12-06 已在独立服务器工作树启动两条脱离会话的流水线。启动时已确认两边都在真实 GPU 上完成了预检训练的参数更新和阶段 checkpoint。以下是启动记录，正式成绩以各自的 Test 汇总为准。

| 协议 | 原生阶段 | GPU | 流水线 PID | 正式 TRAIN 各任务评分人数 |
|---|---:|---|---:|---|
| B10-C4 | 5 | 0–3 | 3530124 | 8853、10040、4433、2876、1680 |
| B4-C2 | 12 | 4–7 | 3530125 | 5270、3461、1123、766、8005、4188、597、3897、2412、537、477、1249 |

每种策略都使用 EMOTIC 相同的 26 个字母序标签，全 TRAIN 涉及 12,915 张不同原图。一张原图在所有阶段始终属于同一折。两组唯一的读出差别是使用本图 CLS 预测的三路逐维比例，还是根据人数和可靠脸情况从 TRAIN 取同条件平均比例。两组都使用同一份本人图文特征修正。

第一阶段从 CLIP ViT-B/16 分别训练全 TRAIN 三路和五套折模型。每折只看其余四折，补采到全 TRAIN 的更新预算。正式 seed 1，batch、microbatch 均 64，每阶段 30 轮，BF16，Adam，主体学习率 0.0125、Adapter 0.0004、权重衰减 0、按 epoch 余弦调度。每个 GPU 训练进程用 1 个数据加载 worker；捕获 CLS 的 batch 为 32。

第二阶段保持旧 Full 头与保分投影固定，折外门控以每路 32 个 PCA 分量为输入、融合 512 维。门控用 100 步全批 AdamW，lr 0.003、weight decay 0.01，逐图 BCE 加 0.001 配比偏移正则。按各协议当前允许的 TRAIN 人物和情绪，对既有冻结 CLIP 相似度重拟合各情绪的图文教师，使用原先用于校准的 TRAIN 留出原图角色。本人提示阈值 0.3，修正步长 0.001。测试真值只用于评分。

运行代码为 `2a14a6d`，分支 `exp/d9-oof-cocoer-protocols`，服务器目录 `/mnt/haoyuan/workspace/multi-lane-main-d9-oof-cocoer-protocols`。入口 `bash scripts/emotic/run_d9_oof_cocoer_protocol.sh b10c4` 或 `b4c2`。各自先走全阶段小规模预检，再自动执行正式训练、Validation 封存和 Test；大规模训练期间可由每个分支的 `progress.json` 和训练日志查看进度。

- 流水线日志：`logs/d9_oof_cocoer_protocols/<协议>/seed1/pipeline.log`
- 当前状态：`output/d9_oof_cocoer_protocols/<协议>/seed1/pipeline.status`
- 正式结果：`output/d9_oof_cocoer_protocols/<协议>/seed1/formal/{val,test}_summary.json`

两种协议的真实 TRAIN 划分已核对。服务器还使用合成捕获数据分别走通 5 个和 12 个门控拟合、两套读出、累计指标与 Validation 封存。正式指标包括最后 26 类 mAP、各累计阶段 mAP、阶段均值和两组差值的原图配对区间。
