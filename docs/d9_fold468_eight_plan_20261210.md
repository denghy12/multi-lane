# 四折、六折、八折完整对照

## 2026-12-10 四/六/八折八任务准备与十折checkpoint清理

用户明确授权删除十折checkpoint并新增K6/K8/K4完整实验，8卡并行与显存缓存预留。远程十折已complete后精确删除output/d9_tenfold_eight/seed1下branches内compact_checkpoints和epoch_recovery共220个pth/pt，6.07765GiB；其余959个结果/CLS/融合权重/配置/历史文件SHA一致，日志保留。清理记录checkpoint_cleanup_20261210.json；本地没有对应三路checkpoint。清理后十折不能直接从已有三路断点续训或重新提CLS，存盘指标与已提CLS仍可复算；不触碰共同全TRAIN部署权重或其他K。

新分支exp/d9-fold468-eight，新增d9_fold468_eight.py（方法包装）、d9_fold468_run.py（调度）、d9_fold468_verify.py（数据/步数检查）。K4/6/8共18套从原CLIP ViT-B/16开始，各8任务30轮batch64 BF16 seed1；Adam主lr.0125/adapter.0004 wd0 cosine，等更新预算总251100次，原BCE/adapter ASL保持。B full_one门控PCA32 hidden16，512维融合、100步AdamW lr.003 wd.01，冻结projection/旧Full头/全TRAIN部署三路。每K先按原图切Task0并固定归属扩到八任务，第二阶段汇总全TRAIN折外CLS。所有K先Val并封存，再Test，报告固定/本图/条件TRAIN均值/20次换图。

输出output/d9_fold468_eight/seed1/{task0/kK,kK,queue}/{smoke,formal}；日志logs/d9_fold468_eight/seed1。数据../multi-lane-main/datasets/EMOTIC；预训练../CODE_DDP/pretrained/clip/ViT-B-16.pt，共同源../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1。入口 /opt/conda/envs/ddp/bin/python -u -m scripts.emotic.d9_fold468_run smoke|formal --gpus 0,1,2,3,4,5,6,7。8卡均空闲，计划GPU0/1各3折、其余各2折；原DataLoader不加预取，3并发卡每进程6800MiB、2并发卡10600MiB可复用allocator缓存，留1536MiB余量。显存预留不等同计算利用率，无额外占位计算，任务切换/CPU拟合期间可释放。先预检与完整smoke通过，再正式启动；预计耗时待实际首轮核对。上一轮训练数值不变检查已通过，缓存辅助代码不改。

本次是既定单种子折数探索，不用Test选择超参数或改训练步数。不依赖已清理的十折三路checkpoint。
