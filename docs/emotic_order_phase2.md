# EMOTIC 随机顺序 · 第二阶段训练记录

## 运行约定

服务器使用独立工作树 multi-lane-main-emotic-random-class-order，分支 exp/emotic-random-class-order，Python 环境 ddp。观察器与队列均在 tmux 会话 emotic_order_phase2 下运行。脚本只在上述工作树中生成日志和结果。第一阶段的 pending.json 保留为静态输入，实时状态以 phase2/status.json 为准。

1. d9_order_idle 每秒采样 8 张 GPU 的 UUID、运行进程、利用率和已用显存。空闲需同时满足无计算进程、利用率为 0、每卡占用小于 256 MiB。该服务器空闲基线为 15 至 41 MiB。读数出错、设备改变、任一卡忙或采样间隔超过 4 秒时重置计时。满 900 秒且完成预检后再即时复核一次，观察器仅触发一轮完整队列。
2. d9_order_phase2 的 check 只读检查 Git 版本、训练数据、CLIP 权重和冻结特征、各任务类别和七折清单。arm 再执行一次预检并锁定当前提交，不会直接调用训练。run 由观察器触发，校验启动进程和队列身份。新进程分配到指定 GPU 前检查该卡可用性，不干预其他人的任务。
3. 依次运行 B10-C4、B5-C3、B6-C5、B8-C6，每种协议先 R1（101），再 R2（102），训练种子为 1。每组 GPU 0 负责全量训练，GPU 1 至 7 分别负责留出折 0 至 6。每卡一个视觉进程，批大小 64，BF16，每阶段 30 轮。主学习率 0.0125，适配器与 CVC 学习率 0.0004，Adam 和余弦调度。每折的更新次数与本组完整训练集相同。沿用原训练入口的每轮断点和预取 3 批设置，如遇返回码 75 的 CUDA 内存不足则关闭预取，从已保存断点最多再试两次。
4. 全部八路完成后核对训练步数和输入来源。冻结图像和文字特征来自 d9_cocoer_vi 与 d9_vi_repair，按类别原始 ID 读取文本行。视觉门控和参考通路在 CPU 上拟合。每个参考任务独立进程，投影和 FFN 分别用 AdamW 训练 20 轮，批大小 64，学习率 0.00006 和 0.001。按原七折内层划分校准温度，特征精炼步长 0.003，门控 AdamW 学习率 0.003，100 步。每组用自己的 Validation 封存文件验证视觉及最终参考两条通路，在二者都通过后才提取 Test 特征和评估。
5. 每组使用 corrected 指标，核对逐阶段的类别、人数、预测文件摘要、最终 mAP 和包括最初阶段的平均 mAP。相同协议的三个顺序具有相同的末阶段评估人群，早期阶段的计分对象随类别改变。

## 只读查看进度

在实验工作树根目录按当前阶段查看。启动前查 idle.json，启动后查 status.json。observer.log 包含触发时间及各组的开始和结束时间。

```bash
tail -n 5 logs/emotic_order/phase2/observer.log
cat logs/emotic_order/phase2/idle.json
cat output/emotic_order/phase2/status.json
cat output/emotic_order/phase2/metrics.csv
```

每个 GPU 进程的日志位于 logs/emotic_order/phase2/<协议>_<顺序>/，包括 full.log、fold0.log 至 fold6.log。第一轮结束后会有 output/emotic_order/<顺序>/<协议>/formal/branches/<分支>/progress.json。两套评估结果位于 output/emotic_order/<顺序>/reference/<协议>/ 的 val_metrics.json 和 test_metrics.json。完整检查点、人物标识、特征和临时状态均不进入 Git。
