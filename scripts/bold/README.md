# BoLD 单帧 B5-C3

## 实验口径

本次对齐 EMOTIC 上 seed 1 的两套完整配置。这里的参考值用于定位历史配置。BoLD 成绩单独保存在 `output/bold_b5c3/seed1/formal/report.md`。

| 方法 | EMOTIC Test 的 Last mAP / cF1 / oF1 / Avg. mAP | BoLD 运行方式 |
|---|---|---|
| MULTI-LANE | 31.4 / 31.8 / 49.2 / 38.2 | 历史 Track A 单路 Full，FP16，未标准化，关闭 Adapter |
| Ours | 33.9 / 33.7 / 50.5 / 41.3 | D9 图文修正 G，Full、Person、Face，BF16，CLIP 标准化，七折按电影分组 |

使用 `datasets/BoLD/processed/single_v2/`。保留官方 Train 和 Validation 的电影边界。每个目标人物保留一个确定性单帧和独立 ID。官方 Test 无本地真值，本流程不读取 Test 进行评分，也不提交线上评测。模型只预测 26 类情绪。

- 标签按官方分数 ≥ 0.5 二值化，预测按概率 > 0.5 判正。类别顺序与 `runner.CLASS_ORDER` 一致。
- 零回放。以 5 类开始，之后每阶段加入 3 类，共 8 阶段。每阶段训练当期新类别中至少有一个正标签的人物。多标签人物可以自然出现在多个任务中。
- 主表 `cumulative` 在已有类别中至少有一个正标签的人物上评价，每阶段人数为 540、798、918、1055、1087、1106、1115、1122。补充表 `all_val` 每次保留全体 1153 人。Avg. mAP 是各阶段 mAP 的算术平均。两种模型使用相同的评价名单。
- 两组均用冻结的 CLIP ViT-B/16，每阶段 30 轮，batch 64，Adam，主学习率 0.0125，权重衰减 0，余弦退火。Ours 的 Adapter 学习率 0.0004，分支用 BCE，Adapter 用 ASL。训练人脸须匹配且无歧义，融合使用更严格的可靠性掩码。
- Ours 有一条全量轨迹和七条折外训练轨迹。按训练电影划分折，同一电影的所有人物和帧在同一折。折内补采样对齐优化步数。每阶段用固定的 CLIP 特征训练图文教师，外折预测的温度在训练电影内另留一折校准。使用 `direct_soft`，步长 0.003，训练集 PCA 及每阶段 100 步的融合训练。Ours 的旧类预测保留引入该类时的读出。
- 以上比较包含视图、输入标准化、精度和训练策略差异。单个种子的两套配置比较不能分离每个模块的贡献。

## 在服务器复现

从项目根目录运行。使用服务器 ddp 环境，CLIP 权重位于 `../CODE_DDP/pretrained/clip/ViT-B-16.pt`。三路预处理配置通过 `multi_lane.track_a.r1_crossvit_experiment.source_runs` 从 `../emotic_benchmark_runs/` 读取三个历史 `config.json`，不加载历史 EMOTIC 任务权重。需要八张 GPU 和足够的缓存空间。独立复现请使用空的实验输出目录。相同目录会从现有检查点续跑。

```bash
set -euo pipefail
d=logs/bold_b5c3/seed1
mkdir -p "$d"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
"$py" -m scripts.bold.cache > "$d/pixels.log" 2>&1
BOLD_CACHE=1 BOLD_GRAPH=1 bash scripts/bold/run_b5c3.sh >> "$d/visual.log" 2>&1 &
visual=$!
bash scripts/bold/run_teacher.sh >> "$d/teacher.log" 2>&1 &
teacher=$!
bash scripts/bold/run_pipeline.sh >> "$d/pipeline.log" 2>&1 &
pipeline=$!
wait "$visual"
wait "$teacher"
wait "$pipeline"
"$py" -m scripts.bold.report | tee "$d/report.log"
```

`run_b5c3.sh` 执行单测和两阶段小样本验证后训练全部阶段。GPU 0 同时运行单路基线和三路全量，GPU 1 至 7 各负责一折。教师使用八卡提取特征，在 CPU 上拟合。流水线等待检查点，选择有空闲显存的卡提取特征，随后在 CPU 上融合、评分。若有上游任务异常，先查看对应日志，流水线会等待缺失的检查点。

## 结果核查

`report.py` 读取两组逐人物预测，校验 ID、标签、训练名单、更新次数、检查点与教师文件哈希，独立计算两套验证指标。报告包含 `validation.csv`、`class_ap.csv`、`gpu.csv`、`metrics.json` 和 `checks.json`。GPU 利用率来自定时采样，包含装载和阶段切换。

2026-12-24 首次运行在第 1 阶段第 5 轮后启用图像缓存，又在第 3 阶段全量第 5 轮、分折第 20 轮后启用 CUDA Graph。两次均恢复模型、优化器、调度器和 RNG。因这两次切换，旧调度器的 `visual.status` 和 `resume.status` 记录了中断。最终以九个 `training_complete.json`、`graph.status`、`teacher.status`、`pipeline.status` 以及 `checks.json` 为准。日志中重跑轮次仅计一次。默认路径也支持不启用上述两个加速开关。

## 复用 BoLD 缓存做推理参数校准

在独立实验工作树内让 `output/bold_b5c3` 指向先前输出，并按上文准备 `datasets`，在空的 `output/bold_tune/seed1` 下运行以下命令。已保存的模型和旧指标均只读。

```bash
set -e
mkdir -p logs/bold_tune/seed1
for phase in capture screen confirm; do
    bash scripts/bold/run_tune.sh "$phase" > "logs/bold_tune/seed1/$phase.log" 2>&1
done
```

- capture 在 GPU 0–6 上分别用对应折的检查点补齐训练集中无当期正标签的画面。旧缓存已覆盖的画面直接复用。补齐的人物只供评估。
- screen 使用 28 个 CPU 进程。只在 Train 内为各折各阶段拟合临时融合层，保留折的分类头固定，其他六折的折外训练特征用于学习 PCA 和融合权重。临时融合层沿用原训练参数和图文修正步长 0.003。各折的视觉训练数据有重叠，这一步用于筛选推理参数，不能作为独立测试成绩。
- 关闭修正或采用 0.0015、0.003、0.006、0.012 中的一个步长。修正开启时，温度倍率为 0.5、1 或 2。对原教师软目标 q 使用 sigmoid(logit(q) / 倍率)。将学习到的分数与同一修正下的固定权重分数按 100% 或 50% 学习权重占比混合。共 26 种组合，所有阶段共用一套参数。
- 按各折 Last mAP 和 Avg. mAP 等权后对七折等权平均选参。训练集候选分数保存于 candidates.csv，选择结果记录在 selection.json。有封存记录时禁止重新筛选。
- confirm 先使用七折筛选预测复算选择结果，再加载原融合权重，仅复核默认参数和选中的参数在官方 Val 上的表现。逐人逐类复现默认概率，报告主表、完整 Val 和按电影配对的敏感性分析。Test 不参与。

查看 `output/bold_tune/seed1/report.md`。若已完成筛选，可单独执行 confirm 复核。批次日志保存在 `logs/bold_tune/seed1/`。

## 纯学习融合搜索（BoLD 主方法）

主方法的门控为 UnrestrictedGate 的 full_one 形式。Full 提供归一化前的基准分 1，Person 与 Face 分数由网络输出，Softmax 后三路权重都随输入和通道变化。人脸不可靠时屏蔽 Face 再归一化。新入口只允许 alpha=1，进入损失和预测前清空参考分数。旧的 run_tune.sh 同时包含额外的固定配比对照，不能直接用于这一轮选参。

在独立工作树提供原始数据和两个只读目录 `output/bold_b5c3`、`output/bold_tune`。后者需包含 extra 和 screen 的训练电影折归档。screen 只用于检查原版与上轮纯学习候选的预测是否一致。本次搜索在 `output/bold_learned/seed1` 中保存独立结果。

```bash
set -e
mkdir -p logs/bold_learned/seed1
for phase in text gate final; do
  bash scripts/bold/run_learned.sh "$phase" >> "logs/bold_learned/seed1/$phase.log" 2>&1
done
```

1. text 在 CPU 上进行单测和小规模重放。在 8 个阶段、7 个按电影划分的训练折内比较 9 个推理步长与 7 个温度倍率。每折使用其他六折的折外特征训练临时门控，校验默认配置和纯学习候选的预测。以 Last 和 Avg. mAP 等权值的七折均值选全局参数，写入 text_selection.json。
2. gate 在八张 GPU 上比较 3 种 PCA 维度、3 种隐藏层宽度、3 个学习率和 4 个停止步数。每条轨迹保存 25、50、100、150 步的读出。训练输入始终使用原修正步长 0.003 和原温度，推理参数使用第一轮封存值。逐任务逐折核查原门控结构的 CPU 和 GPU 预测，按同一指标选出 gate_selection.json。
3. final 重算两轮排名并检查封存哈希，用全部七折的训练特征重拟合八个阶段门控，写入 fit/task*.pt。仅在锁定后复核官方 Validation 的四组预定输出。以两个 selection 文件为准，不能按 Val 重选。查看 report.md、validation.csv、class_ap.csv 和 results.json。Test 未参与。

选参只使用 Train。各折视觉模型的训练集相互重叠，折内指标只用于比较配置。Val 之前也用于实验，结果需标注 seed 1 和验证集口径。日志中的 GPU 预检若在确定性模式下触发 bincount 限制，已在 d913920 将每张图的人物计数移至 CPU。

门控搜索使用 0fc13f1 的稳定实现，在 Softmax 前屏蔽不可靠的 Face。保留早期失败记录，最终排名仅从 gate_masked 读取。若需要核对最终输出，完成 final 后运行以下命令。核对会从保存的门控网络直接生成逐人逐通道权重，对缺失人脸单独计算两路 Softmax，再用 Full 头独立重建全部分类概率。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /opt/conda/envs/ddp/bin/python -m scripts.bold.learned_audit > logs/bold_learned/seed1/audit.log 2>&1
```

复核结果在 learned_audit.json。已确认原版和纯学习版均不混入固定分数。执行版本和数值结果见项目根目录 WORK_LOG.md。
