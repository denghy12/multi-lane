## 2026-12-10 12:04 十折八任务正式训练已启动并核验显存

正式会话d9_tenfold_formal_20261210于北京时间12:02:32启动，运行代码cb2ba162827431f0451a3871781b20d997449f22，两端启动时HEAD/upstream一致。服务器独立工作树../multi-lane-main-d9-tenfold-eight；GPU0/1各2折，GPU2–7各1折，共10套同时训练。12:04实测每卡22353–22485MiB/24564MiB，即91.00%–91.54%。其中包括用户明确要求的PyTorch可复用allocator缓存预留，不等同计算利用率，未加占位计算；任务切换/提特征/CPU融合拟合期间可能释放。10折均已完成Task0第一轮84次更新，skipped=0，fp32_retries=0，首轮59.14–70.55秒。每轮检查后保留allocator缓存，用户不需手动执行。

预检：正式K10全任务2400轮采样无同batch重复；10项单测通过；真实10折完整八任务smoke（80个分支任务、80次CLS、8个门控、先Val后Test）203秒通过。两轮各8个batch64的原读取/预留对照：最终权重、Adam状态和两轮损失逐值一致，总训练循环18.175秒/18.239秒（短测差0.35%，不承诺长期绝对零开销）。之前20-batch预取无提速，正式depth=0，原采样/增强/batch/优化器不变。

预计正式启动后约4–5小时，即北京时间12月10日16:00–17:00完成，依赖当前8卡资源与I/O稳定，不是完成承诺。自动执行Task0→Task1–7→折外CLS→每任务B门控→Validation封存→Test；最终输出output/d9_tenfold_eight/seed1/k10/formal/eight/。状态output/d9_tenfold_eight/seed1/queue/formal/run_status.json，主日志logs/d9_tenfold_eight/seed1/formal_pipeline.log，显存采样queue/formal/gpu_usage.jsonl。预检preflight.json与启动证据formal_start_verified.json回传本地。正式效果未完成，不宣称十折优于七折。下次用户要求分析时先检查完整状态，再同步正式结果复算。当前结束前只确认启动，无持续监控或定时提醒承诺。

## 2026-12-10 显存预留要求与加速核验

用户要求即便计算用不满也占用显存，但不影响实验速度。实测提前加载20个真实batch虽逐值复现权重、Adam状态和损失，8步计时10.36→11.28秒，未见提速，因此正式保留原DataLoader（depth=0）。按用户要求在每轮完成后预留PyTorch可复用allocator缓存，单折卡目标21900MiB/进程、双折卡10600MiB/进程（加CUDA上下文预计90%上下），每次按256MiB分块并保留1536MiB可用余量，不做额外数学运算；如外部显存减少则停止补充。准确区分allocated/reserved和计算利用率，缓存预留不作为算力利用的证据。开头暖机、任务/进程切换、CPU门控阶段不保证占用维持。十折全任务2400轮采样模拟已验证无同batch重复、各任务每折非空；新显存预留数值一致性与完整smoke待验证。

# 十折八任务对照

## 2026-12-10 十折八任务并行实验准备

用户授权新增十折完整八任务并尽快完成，可使用多张GPU，训练期目标显存>=80%。新分支exp/d9-tenfold-eight；新入口scripts/emotic/d9_tenfold_run.py，方法包装d9_tenfold_eight.py，实际输入预取d9_tenfold_prefetch.py。K10按原图划分，Task0归属固定并扩展到八任务；新训10套三路，自原CLIP ViT-B/16开始，每任务30轮batch64 BF16 seed1、Adam主lr0.0125/adapter0.0004 wd0、cosine，保持等更新预算，10套全八任务139500次更新。每任务B full_one PCA32 hidden16，512维融合，100步AdamW lr0.003 wd0.01；全量部署三路/projection/旧Full头不变。所有原始TRAIN样本按折外来源汇总；Validation后封存，再Test，固定/本图/条件TRAIN均值/20次换图完整报告。

服务器8张4090均空闲，计划GPU0/1各两折，GPU2–7各一折并行。新增真实即将消费的增强输入GPU预取，双折卡每进程20个batch、单折卡64个batch，batch大小/采样/增强/更新不变；PyTorch可保留使用过的缓存，收尾和CPU门控拟合不承诺持续80%，不添加占位张量。启动前验证输入与模型结果逐值一致、K10全折全任务采样、真实smoke。输出output/d9_tenfold_eight/seed1/{task0/k10,k10,queue}，日志logs/d9_tenfold_eight/seed1；预训练../CODE_DDP/pretrained/clip/ViT-B-16.pt，数据../multi-lane-main/datasets/EMOTIC；共同源../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1。入口 /opt/conda/envs/ddp/bin/python -u -m scripts.emotic.d9_tenfold_run smoke|formal --gpus 0,1,2,3,4,5,6,7。当前仅准备，尚未宣称预检通过或正式启动。


比较对象：已封存K3/K5/K7，同一全TRAIN部署模型，同一B固定起点。不能将折数的收益直接认作逐图权重的收益；保留TRAIN条件均值和20次换图。只跑seed1，本轮Test已被多轮查看，应标记探索性比较。显存与时间将以实际日志测量，不以占用比例代替吞吐。
