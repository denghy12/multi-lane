# EMOTIC 动态调度

2026-12-29 晚，训练工作树仍是 multi-lane-main-emotic-random-class-order、cfa4567。所有相对路径从该目录解析。调度脚本位于另一个工作树 multi-lane-main-emotic-order-flexible。原等待进程已结束，当前 tmux 会话为 emotic_order_flexible。

## 快速核查

```bash
cat output/emotic_order/phase2/status.json
cat output/emotic_order/phase2/metrics.csv
tail -n 30 logs/emotic_order/phase2/flexible.log
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
python ../multi-lane-main-emotic-order-flexible/scripts/emotic/d9_order_flexible.py check
```

check 只核查原实验清单、Git 版本、显卡和已完成指标。resume 已经在运行，只在调度器退出后且确认无遗留评估进程时用于恢复，沿用 queue.lock。请勿启动原始队列的第二份实例。

## 工作方式

- 复核已完成五组的验证封存、逐阶段预测校验和、样本人群和指标。对原有训练分支等待 stage1.lock 释放，再检查 training_complete.json、历史和更新预算。
- 三组各自通过原有 Queue.one 执行，各自完成验证封存后才允许测试。CPU 同时最多运行八个子任务。metrics.csv 按原实验清单顺序更新。
- 对待运行的训练、训练集特征提取、验证和测试，统一按显卡 UUID、计算进程数和可用显存判断。空闲卡优先，同等占用依次尝试 4、5、6、7、0、1、2、3。有其他任务时不强制占用。通过原生分支锁、进程目录、可见卡和进程数确认可共享的训练任务，最多每卡三路。显存不足返回码 75 时，下一次尝试等待独占空卡。
- status.json 的 current 为正在处理的组，active 使用“组名/阶段或分支”。existing_or_pending 等待已在运行的训练，waiting_for_any_gpu 等待容量。可结合各分支 progress.json 和 logs/emotic_order/parallel/ 下的历史日志核对。已有训练不会仅为均衡负载被中断迁移。
