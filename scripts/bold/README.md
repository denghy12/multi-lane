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
