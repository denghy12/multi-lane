# EMOTIC 类别顺序复核

只对完整方法重新排列 26 个类别。R1 和 R2 由独立的 PCG64 随机数生成器产生，顺序种子分别为 101 和 102。四个协议共享同一对排列。训练种子保持 1，A 为原字母序对照。每个协议沿用原训练图像在七折中的归属，新的监督样本和文本索引由当前类名单计算。

## CPU 核查

在 Linux 服务器的独立工作树中使用 ddp 环境。下列命令不拟合模型。清单写入 output/emotic_order，单次核查约需 102 MiB 磁盘空间。若重复运行发现已有文件与预期清单不一致，先核对输入和代码版本，保留原目录。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log=logs/emotic_order
mkdir -p "$log"
python -m unittest discover -s tests -p 'test_d9_class_order.py' -v 2>&1 | tee "$log/unit.log"
python -m unittest discover -s tests -p 'test_d9_full_train_oof_eight_stage1.py' -v 2>&1 | tee "$log/regression.log"
python -u -m scripts.emotic.d9_order_audit 2>&1 | tee "$log/audit-$(git rev-parse --short HEAD).log"
for protocol in b10c4 b5c3 b6c5 b8c6; do
  for tag in R1 R2; do
    python -m scripts.emotic.d9_order_worker "$protocol" "$tag" check 2>&1 | tee "$log/reader_${protocol}_$tag.log"
    python scripts/emotic/d9_order_reference.py "$protocol" "$tag" probe 2>&1 | tee "$log/text_${protocol}_$tag.log"
    python -m scripts.emotic.d9_order_worker "$protocol" "$tag" pixels 2>&1 | tee "$log/pixels_${protocol}_$tag.log"
  done
done
```

## 小样本单卡验证

在上面的环境中另行运行。指定一张已空闲的卡。脚本检查两次，忙时直接退出。只跑 B10-C4 R1 外层折 0，三路视觉训练每阶段一轮，批大小 4。重新读取末阶段模型及训练状态，逐行核对历史分类头。输出在 output/emotic_order/smoke/R1/b10c4，保留独立检查点。此命令不运行正式训练或评估。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u -m scripts.emotic.d9_order_smoke 2>&1 | tee "$log/smoke-$(git rev-parse --short HEAD).log"
```

2026-12-28，提交 eb7f971 的五个阶段共 99 次更新，无跳步与重试。批大小 4 的 PyTorch 分配峰值为 1,289.8 MiB，不能作为批大小 64 的正式显存预算。

## 输入和保护措施

- 原图、标注、人物裁剪参数和人脸清单按 run_r1_frozen_cross_view.input_paths 读取。训练图的映射摘要与归档结果逐协议核对。B5-C3 来自 d9_fold_count_eight，其余三个来自 d9_seven_benchmark。原始 folds.json 的路径和校验值记录在 d9_class_order.py。
- 视觉头按连续位置输出，训练标签从原始类别 ID 映射到这些位置。捕获时另从原始标注按名称取标签，独立比对。当前任务训练需要至少一个当前类正标签，累计评估需要至少一个已见类正标签。无标签的人物框只参与同图汇总。
- 冻结的全图、文字和局部视图缓存分别来自 d9_cocoer_vi 和 d9_vi_repair。参考通路使用同级 Git 工作树 ../multi-lane-main-d9-vi-schedules 的 6453638 版本，直接运行脚本以隔离两套依赖。文本向量使用原始类别 ID 取行，预测沿用任务顺序。probe 只核对特征、掩码、文本顺序和形状。参考脚本默认只用 CPU。
- 每次从独立解释器启动一个协议和一个顺序。入口检查类别顺序、清单哈希、训练图归属和核查记录。每张图的七折分配覆盖所有阶段及同图人物。给定外层折 f，温度校准折为 (f + 1) mod 7，校准器的拟合样本排除这两折。

## 产物及下一阶段

stages.csv 的 task 从 1 计数。folds.csv 的 outer 和 inner 从 0 计数。每组 formal/folds.json 是留给原生训练入口的分组文件，目录名不表示已经训练。audit.json 包括折次统计、标签摘要及评估人员核对结果。清单中有原始数据集样本标识，只在实验机器和本地输出目录保存。

pending.json 是未提交的任务清单。第二阶段按 B10-C4、B5-C3、B6-C5、B8-C6 的顺序分别安排 R1 和 R2。每组需全量训练和七个补集训练，冻结新顺序自己的验证结果后再进行 Test 评估。末阶段按类别名核对 AP，阶段平均包括第一阶段。
