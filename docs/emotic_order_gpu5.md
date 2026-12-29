# GPU 5 训练接续记录

2026-12-29。原始训练目录位于 multi-lane-main-emotic-random-class-order，固定 cfa4567。B6-C5 R1 fold4 始终由原始主队列训练。独立工作树 multi-lane-main-emotic-order-yield 从同一版本分出，只在前置任务启用轮次间让卡。两个临时进程不修改主队列、预测文件和其他训练进程。

| 组别 | tmux | 开始时间 | 原生配置 |
|---|---|---|---|
| B6-C5 R2 fold4 | emotic_order_advance5 | 15:37:28 | R2，seed 1，每阶段 30 轮 |
| B8-C6 R2 fold4 | emotic_order_advance5b | 15:41:05 | R2，seed 1，每阶段 30 轮 |

命令的工作目录、数据、训练配置、输出根目录、分支锁、随机数与恢复逻辑都与原训练相同。前置命令使用独立工作树的入口程序，运行环境设置 CUDA_VISIBLE_DEVICES=5、CUDA_DEVICE_ORDER=PCI_BUS_ID、CUBLAS_WORKSPACE_CONFIG=:4096:8、PYTHONHASHSEED=1，OpenMP、MKL、OpenBLAS 均为 2 线程。原任务继续持有自己的分支锁。两条前置命令的参数如下，仅供复核，切勿重复下发。

```text
scripts.emotic.d9_order_worker b6c5 R2 train --arm fold4 --workers 2 --prefetch 3 --yield-to-branch output/emotic_order/R1/b6c5/formal/branches/fold4
scripts.emotic.d9_order_worker b8c6 R2 train --arm fold4 --workers 2 --prefetch 3 --yield-to-branch output/emotic_order/R1/b6c5/formal/branches/fold4
```

## 让卡与恢复

前置任务在每轮开始前读取优先任务状态。若 R1 已结束、锁已释放，或第 5 阶段已完成至少 22 轮，则在当前完整轮次之后退出。预留 8 轮旨在覆盖前置任务较长的一轮，实际交接时间取决于每轮耗时。临时日志保存在 logs/emotic_order/advance5，其 .log.exit 为 85 表示主动让卡，75 表示 CUDA 显存不足。让卡时不写 training_complete.json。

当原任务提取训练特征结束且 GPU 可用后，接续调度器或主队列按原先的分支锁和 epoch_recovery/latest.pth 恢复。原版入口检查配置、训练人群和历史，加载参数、优化器、调度器和随机数状态。每个阶段仍须完整训练 30 轮才可进入后续评估。以各分支进度、原生完成标记和主队列指标为准。
