# 随机顺序实验的训练并行安排

2026-12-29，既有八卡任务已于凌晨 02:02:08 满足 900 秒空闲条件后正式启动。主队列工作树 multi-lane-main-emotic-random-class-order 维持 cfa4567。调度器代码在另一个工作树 multi-lane-main-emotic-order-parallel。所有命令从主队列目录执行，使用 ddp 环境。不要在正在训练的工作树内切换分支。

| 批次 | 原队列当时训练的组 | 提前运行的训练组 |
|---|---|---|
| 第一批 | B5-C3 R1 | B5-C3 R2、B6-C5 R1 |
| 第二批 | B6-C5 R2 | B8-C6 R1、B8-C6 R2 |

每个任务均使用 GPU 0 训练 full，GPU 1 至 7 训练 fold0 至 fold6。每卡最多三个独立训练进程。数据、更新数、种子、训练超参数、模型与既有流程一致。提前启动的进程按 GPU 与 NUMA 拓扑限制 CPU 亲和性，两个数据加载进程及预取 3 批保持不变。

新增调度器只调用原始训练程序。每个分支的原生 stage1.lock 和 training_complete.json 使主队列可以安全接手。单卡已有的任务先结束时，主队列可能短暂显示 checking，等同卡其他训练结束后继续。后续捕获、对齐、融合、验证及测试均只由原队列负责。CPU 拟合、评估以及两批过渡时并发和显存占用会下降。

## 已经启动的任务

- B5-C3 R2 的 8 路与 B6-C5 R1 的 full、fold3 先经 tmux 逐步投入。会话名称为 order_<协议>_<顺序>_<分支>。
- 其余提前训练由 tmux 会话 emotic_order_parallel 协调。每次启动前检查主进程与分支锁、原清单校验值、显存余量、GPU 计算进程数、共享内存。已存在的并行日志表示该分支已尝试启动，跳过重复下发。遇到内存不足或进程失败时，主队列可从该分支最近的完整训练轮次恢复。
- 原 tmux 会话 emotic_order_phase2 在整个过程中继续运行。主表 status.json 中的 pending 只表示主队列尚未处理，单独查看此表会漏掉提前训练的任务。

## 只读核查命令

```bash
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
tmux list-sessions -F '#S' | grep order
tail -n 15 logs/emotic_order/parallel/controller.log
cat output/emotic_order/phase2/status.json
cat output/emotic_order/phase2/metrics.csv
find output/emotic_order/R{1,2} -name progress.json -path '*/formal/branches/*' -print
```

原生训练日志保存在 logs/emotic_order/phase2/<协议>_<顺序>，提前运行的训练日志和退出码位于 logs/emotic_order/parallel/<协议>_<顺序>。全部真实训练进度以 output/emotic_order/<顺序>/<协议>/formal/branches/<分支>/progress.json 为准。正式结果读取 reference 目录下的 corrected 指标，汇总文件在每组验证及测试完成后才更新。

## 服务器检查

```bash
/opt/conda/envs/ddp/bin/python ../multi-lane-main-emotic-order-parallel/scripts/emotic/d9_order_parallel.py check
```

check 只做检查。start 模式由服务器上已运行的会话负责，使用独占锁。预先启动训练的脚本不改变原实验分支代码，不预分配无用显存。
