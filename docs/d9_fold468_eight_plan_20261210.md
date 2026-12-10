## 2026-12-10 21:32 四/六/八折正式8卡并行已核验

正式tmux d9_fold468_formal_20261210于北京时间21:30:28启动；运行代码40efa7d8eb2e728b453378c168e05c3abd8f5f27，启动时两端HEAD/upstream一致，服务器独立worktree multi-lane-main-d9-fold468-eight。GPU0/1各3折、GPU2–7各2折，共18套同时训练。各折已完成Task0 epoch1、84更新，无skipped/FP32重试；首轮75.41–82.33秒。每卡显存22120–22353MiB/24564MiB=90.05%–91.00%，包含用户要求的可复用allocator缓存预留，不等同计算利用率，无额外占位计算；阶段切换和CPU拟合时可能释放。

K4/6/8完整smoke于21:29:45完成，用时251秒：18套×8任务、144份任务级CLS、24个门控以及三组Val先封存后Test均通过。正式4320轮/251100更新的采样模拟通过，方法包装与十折仅改变K/输出位置，训练/投影/门控公式和输入读取不变。入口python -u -m scripts.emotic.d9_fold468_run formal --gpus 0,1,2,3,4,5,6,7，自动完成剩余任务、特征、拟合、三组Val封存和Test；用户无需手动命令。

基于首轮实测估计整轮约4–5小时，预计北京时间2026-12-11 01:30–02:30完成，取决于显卡/CPU/I/O资源稳定。结果output/d9_fold468_eight/seed1/k{4,6,8}/formal/eight，状态queue/formal/run_status.json，主日志logs/d9_fold468_eight/seed1/formal_pipeline.log，显存队列记录queue/formal/gpu_usage.jsonl；formal_start_verified.json记录启动核验。尚无正式新效果结果，不按smoke分数选K。

用户授权的十折三路checkpoint清理完成：220个compact/epoch恢复文件，共6.07765GiB；959个其余产物SHA校验未变，保留CLS/融合权重/预测/指标/日志；清理证明output/d9_tenfold_eight/seed1/checkpoint_cleanup_20261210.json已同步本地。本地主项目与实验工作树三个上下文文档均已更新。预检、smoke和启动记录归档；停止等待整轮完成，不创建自动提醒。下次用户要求分析时先检查完整状态并回传正式结果。

# 四折、六折、八折完整对照

## 2026-12-10 四/六/八折八任务准备与十折checkpoint清理

用户明确授权删除十折checkpoint并新增K6/K8/K4完整实验，8卡并行与显存缓存预留。远程十折已complete后精确删除output/d9_tenfold_eight/seed1下branches内compact_checkpoints和epoch_recovery共220个pth/pt，6.07765GiB；其余959个结果/CLS/融合权重/配置/历史文件SHA一致，日志保留。清理记录checkpoint_cleanup_20261210.json；本地没有对应三路checkpoint。清理后十折不能直接从已有三路断点续训或重新提CLS，存盘指标与已提CLS仍可复算；不触碰共同全TRAIN部署权重或其他K。

新分支exp/d9-fold468-eight，新增d9_fold468_eight.py（方法包装）、d9_fold468_run.py（调度）、d9_fold468_verify.py（数据/步数检查）。K4/6/8共18套从原CLIP ViT-B/16开始，各8任务30轮batch64 BF16 seed1；Adam主lr.0125/adapter.0004 wd0 cosine，等更新预算总251100次，原BCE/adapter ASL保持。B full_one门控PCA32 hidden16，512维融合、100步AdamW lr.003 wd.01，冻结projection/旧Full头/全TRAIN部署三路。每K先按原图切Task0并固定归属扩到八任务，第二阶段汇总全TRAIN折外CLS。所有K先Val并封存，再Test，报告固定/本图/条件TRAIN均值/20次换图。

输出output/d9_fold468_eight/seed1/{task0/kK,kK,queue}/{smoke,formal}；日志logs/d9_fold468_eight/seed1。数据../multi-lane-main/datasets/EMOTIC；预训练../CODE_DDP/pretrained/clip/ViT-B-16.pt，共同源../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1。入口 /opt/conda/envs/ddp/bin/python -u -m scripts.emotic.d9_fold468_run smoke|formal --gpus 0,1,2,3,4,5,6,7。8卡均空闲，计划GPU0/1各3折、其余各2折；原DataLoader不加预取，3并发卡每进程6800MiB、2并发卡10600MiB可复用allocator缓存，留1536MiB余量。显存预留不等同计算利用率，无额外占位计算，任务切换/CPU拟合期间可释放。先预检与完整smoke通过，再正式启动；预计耗时待实际首轮核对。上一轮训练数值不变检查已通过，缓存辅助代码不改。

本次是既定单种子折数探索，不用Test选择超参数或改训练步数。不依赖已清理的十折三路checkpoint。
