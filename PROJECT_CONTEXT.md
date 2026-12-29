## 2026-12-29 动态 GPU 调度

训练及评估固定在 exp/emotic-random-class-order 的 cfa4567，动态调度器来自 exp/emotic-order-flexible 的 cb3c27c。19:07 起由 tmux 会话 emotic_order_flexible 持有 queue.lock。按可用容量调度全部训练和特征提取，包括 Test。先选无其他计算进程的卡，同等条件优先 4–7。0–3 释放后自动参与。各组沿用原 Queue.one 的验证封存与 Test 校验顺序。

## 2026-12-29 EMOTIC 下午空卡调度

主队列 exp/emotic-random-class-order 固定 cfa4567，原三路调度器继续运行。15:13–15:14 通过现有 start 在 GPU 4、6、7 各提前启动 B6-C5 R2、B8-C6 R1 和 B8-C6 R2 的对应分支。会话 emotic_order_backfill_467 管理这九个进程。独立分支 exp/emotic-order-backfill 的调度代码 18aafe0 自 15:22 起由 emotic_order_backfill 会话执行。保持原始模型、数据、超参数和全部评估流程。

## 2026-12-29 EMOTIC 并行加速

EMOTIC 第二阶段主队列于 02:02:08 达到八卡持续空闲 900 秒条件后启动。原训练分支 exp/emotic-random-class-order 保持 cfa4567，主会话 emotic_order_phase2 负责所有评估。独立分支 exp/emotic-order-parallel 的调度代码 43c897d 在 emotic_order_parallel 会话中运行。每卡最多并行三个不同协议或顺序的原生训练分支，保留原数据、七折划分、训练种子 1、每阶段 30 轮、batch 64 和 BF16。

## 2026-12-28 EMOTIC 第二阶段 · 八卡条件启动

EMOTIC 随机顺序完整实验沿用 exp/emotic-random-class-order，入口 scripts.emotic.d9_order_idle 和 d9_order_phase2。启动前要求八卡持续同时空闲 900 秒。每组全量与七个留折各用一卡，B10-C4、B5-C3、B6-C5、B8-C6 分别按 R1 再 R2 运行。

## 2026-12-28 EMOTIC 随机类别顺序第一阶段完成

实验分支 exp/emotic-random-class-order 从 b6506a4 延续原视觉通路，参考通路只读使用 6453638。仅 EMOTIC 完整方法。四协议共享 PCG64 生成的两套全排列 R1（101）、R2（102），训练 seed 固定为 1。各协议保留自身原 12,915 张训练图的七折分配。Test 5,369 个人物框中 5,368 人有标签，多出的同图框只参与上下文汇总。原论文和旧实验不改。

## 2026-12-12 七折跨任务划分验证准备

实验分支 exp/d9-seven-benchmark。EMOTIC B10-C4、B6-C5、B8-C6 逐一核对 benchmark 的类别顺序和任务边界。每组七折另加一套全量三路，seed 1，每任务30轮，原图跨任务锁折，每任务一个折外 B 门控。入口 python -m scripts.emotic.d9_seven_queue，先 smoke 后 formal，GPU0–3 每卡最多两路。日志和结果分别在 logs、output 下的 d9_seven_benchmark/seed1。待检查分折覆盖、训练历史、Validation 封存和 Test 最终及阶段平均 mAP。

## 2026-12-10 21:32 四/六/八折正式8卡并行已核验

正式tmux d9_fold468_formal_20261210于北京时间21:30:28启动；运行代码40efa7d8eb2e728b453378c168e05c3abd8f5f27，启动时两端HEAD/upstream一致，服务器独立worktree multi-lane-main-d9-fold468-eight。GPU0/1各3折、GPU2–7各2折，共18套同时训练。各折已完成Task0 epoch1、84更新，无skipped/FP32重试；首轮75.41–82.33秒。每卡显存22120–22353MiB/24564MiB=90.05%–91.00%，包含用户要求的可复用allocator缓存预留，不等同计算利用率，无额外占位计算；阶段切换和CPU拟合时可能释放。

K4/6/8完整smoke于21:29:45完成，用时251秒：18套×8任务、144份任务级CLS、24个门控以及三组Val先封存后Test均通过。正式4320轮/251100更新的采样模拟通过，方法包装与十折仅改变K/输出位置，训练/投影/门控公式和输入读取不变。入口python -u -m scripts.emotic.d9_fold468_run formal --gpus 0,1,2,3,4,5,6,7，自动完成剩余任务、特征、拟合、三组Val封存和Test；用户无需手动命令。

基于首轮实测估计整轮约4–5小时，预计北京时间2026-12-11 01:30–02:30完成，取决于显卡/CPU/I/O资源稳定。结果output/d9_fold468_eight/seed1/k{4,6,8}/formal/eight，状态queue/formal/run_status.json，主日志logs/d9_fold468_eight/seed1/formal_pipeline.log，显存队列记录queue/formal/gpu_usage.jsonl；formal_start_verified.json记录启动核验。尚无正式新效果结果，不按smoke分数选K。

用户授权的十折三路checkpoint清理完成：220个compact/epoch恢复文件，共6.07765GiB；959个其余产物SHA校验未变，保留CLS/融合权重/预测/指标/日志；清理证明output/d9_tenfold_eight/seed1/checkpoint_cleanup_20261210.json已同步本地。本地主项目与实验工作树三个上下文文档均已更新。预检、smoke和启动记录归档；停止等待整轮完成，不创建自动提醒。下次用户要求分析时先检查完整状态并回传正式结果。

## 2026-12-10 四/六/八折八任务准备与十折checkpoint清理

用户明确授权删除十折checkpoint并新增K6/K8/K4完整实验，8卡并行与显存缓存预留。远程十折已complete后精确删除output/d9_tenfold_eight/seed1下branches内compact_checkpoints和epoch_recovery共220个pth/pt，6.07765GiB；其余959个结果/CLS/融合权重/配置/历史文件SHA一致，日志保留。清理记录checkpoint_cleanup_20261210.json；本地没有对应三路checkpoint。清理后十折不能直接从已有三路断点续训或重新提CLS，存盘指标与已提CLS仍可复算；不触碰共同全TRAIN部署权重或其他K。

新分支exp/d9-fold468-eight，新增d9_fold468_eight.py（方法包装）、d9_fold468_run.py（调度）、d9_fold468_verify.py（数据/步数检查）。K4/6/8共18套从原CLIP ViT-B/16开始，各8任务30轮batch64 BF16 seed1；Adam主lr.0125/adapter.0004 wd0 cosine，等更新预算总251100次，原BCE/adapter ASL保持。B full_one门控PCA32 hidden16，512维融合、100步AdamW lr.003 wd.01，冻结projection/旧Full头/全TRAIN部署三路。每K先按原图切Task0并固定归属扩到八任务，第二阶段汇总全TRAIN折外CLS。所有K先Val并封存，再Test，报告固定/本图/条件TRAIN均值/20次换图。

输出output/d9_fold468_eight/seed1/{task0/kK,kK,queue}/{smoke,formal}；日志logs/d9_fold468_eight/seed1。数据../multi-lane-main/datasets/EMOTIC；预训练../CODE_DDP/pretrained/clip/ViT-B-16.pt，共同源../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1。入口 /opt/conda/envs/ddp/bin/python -u -m scripts.emotic.d9_fold468_run smoke|formal --gpus 0,1,2,3,4,5,6,7。8卡均空闲，计划GPU0/1各3折、其余各2折；原DataLoader不加预取，3并发卡每进程6800MiB、2并发卡10600MiB可复用allocator缓存，留1536MiB余量。显存预留不等同计算利用率，无额外占位计算，任务切换/CPU拟合期间可释放。先预检与完整smoke通过，再正式启动；预计耗时待实际首轮核对。上一轮训练数值不变检查已通过，缓存辅助代码不改。

## 2026-12-10 十折八任务完成与结果分析

K10于北京时间15:05:54完成，12:02:32启动，耗时3小时3分22秒；10套三路2400轮139500更新，无跳步/FP32重试，80份CLS、8门控和先Val封存后Test完整，GPU已释放。与同版本B起点比较，固定/三/五/七/十最终Test为32.9942/33.3323/33.1769/33.4259/33.1932，最终Val为43.3302/43.6193/43.6268/43.6619/43.5493；十折Test八阶段均值40.3070，低于七折40.5064。十折对七折最终Test -0.2327，400次原图配对95%区间[-0.3703,-0.0985]；对五折+0.0163且区间跨零。

十折本图/TRAIN条件均值/20次换图Test=33.1932/33.1768/33.1961。本图减均值+0.0164[-0.0641,+0.0868]、减换图-0.0029[-0.0651,+0.0605]，未证明本图排序增益。但本图BCE比换图好0.001062，不能说完全没学到图相关线索；均值BCE0.512678又优于本图0.518101。七折改均值33.3948仍高于十折均值33.1768，折数差异大部分并非逐图自适应收益。十折8任务门控初始OOF TRAIN BCE均低于七折，7/8拟合后更低，但较低BCE未带来较高mAP；不能归咎于未训完或据此认定projection/旧头/PCA出错。

建议暂停增加折数，保留七折及条件均值参照；后续需要独立分折/种子或针对门控线索与学习目标的单因素对照。单种子、多轮Test探索，不能断言七折普遍最优。本次只分析，无新增训练。完整结果与日志已回传、SHA和封存验证通过；368组十折预测复算、64组跨K阶段人群/固定分数一致。大体积checkpoint仍在服务器。报告位于实验工作树docs/d9_tenfold_eight_results_20261210.md，机器可读output/d9_tenfold_eight/seed1/tenfold_results_analysis.json。此条取代之前“正式未完成”的当前状态；文档暂未提交。

## 2026-12-10 12:04 十折八任务正式训练已启动并核验显存

正式会话d9_tenfold_formal_20261210于北京时间12:02:32启动，运行代码cb2ba162827431f0451a3871781b20d997449f22，两端启动时HEAD/upstream一致。服务器独立工作树../multi-lane-main-d9-tenfold-eight；GPU0/1各2折，GPU2–7各1折，共10套同时训练。12:04实测每卡22353–22485MiB/24564MiB，即91.00%–91.54%。其中包括用户明确要求的PyTorch可复用allocator缓存预留，不等同计算利用率，未加占位计算；任务切换/提特征/CPU融合拟合期间可能释放。10折均已完成Task0第一轮84次更新，skipped=0，fp32_retries=0，首轮59.14–70.55秒。每轮检查后保留allocator缓存，用户不需手动执行。

预检：正式K10全任务2400轮采样无同batch重复；10项单测通过；真实10折完整八任务smoke（80个分支任务、80次CLS、8个门控、先Val后Test）203秒通过。两轮各8个batch64的原读取/预留对照：最终权重、Adam状态和两轮损失逐值一致，总训练循环18.175秒/18.239秒（短测差0.35%，不承诺长期绝对零开销）。之前20-batch预取无提速，正式depth=0，原采样/增强/batch/优化器不变。

预计正式启动后约4–5小时，即北京时间12月10日16:00–17:00完成，依赖当前8卡资源与I/O稳定，不是完成承诺。自动执行Task0→Task1–7→折外CLS→每任务B门控→Validation封存→Test；最终输出output/d9_tenfold_eight/seed1/k10/formal/eight/。状态output/d9_tenfold_eight/seed1/queue/formal/run_status.json，主日志logs/d9_tenfold_eight/seed1/formal_pipeline.log，显存采样queue/formal/gpu_usage.jsonl。预检preflight.json与启动证据formal_start_verified.json回传本地。正式效果未完成，不宣称十折优于七折。下次用户要求分析时先检查完整状态，再同步正式结果复算。当前结束前只确认启动，无持续监控或定时提醒承诺。

## 2026-12-10 显存预留要求与加速核验

用户要求即便计算用不满也占用显存，但不影响实验速度。实测提前加载20个真实batch虽逐值复现权重、Adam状态和损失，8步计时10.36→11.28秒，未见提速，因此正式保留原DataLoader（depth=0）。按用户要求在每轮完成后预留PyTorch可复用allocator缓存，单折卡目标21900MiB/进程、双折卡10600MiB/进程（加CUDA上下文预计90%上下），每次按256MiB分块并保留1536MiB可用余量，不做额外数学运算；如外部显存减少则停止补充。准确区分allocated/reserved和计算利用率，缓存预留不作为算力利用的证据。开头暖机、任务/进程切换、CPU门控阶段不保证占用维持。十折全任务2400轮采样模拟已验证无同batch重复、各任务每折非空；新显存预留数值一致性与完整smoke待验证。

## 2026-12-10 十折八任务并行实验准备

用户授权新增十折完整八任务并尽快完成，可使用多张GPU，训练期目标显存>=80%。新分支exp/d9-tenfold-eight；新入口scripts/emotic/d9_tenfold_run.py，方法包装d9_tenfold_eight.py，实际输入预取d9_tenfold_prefetch.py。K10按原图划分，Task0归属固定并扩展到八任务；新训10套三路，自原CLIP ViT-B/16开始，每任务30轮batch64 BF16 seed1、Adam主lr0.0125/adapter0.0004 wd0、cosine，保持等更新预算，10套全八任务139500次更新。每任务B full_one PCA32 hidden16，512维融合，100步AdamW lr0.003 wd0.01；全量部署三路/projection/旧Full头不变。所有原始TRAIN样本按折外来源汇总；Validation后封存，再Test，固定/本图/条件TRAIN均值/20次换图完整报告。

服务器8张4090均空闲，计划GPU0/1各两折，GPU2–7各一折并行。新增真实即将消费的增强输入GPU预取，双折卡每进程20个batch、单折卡64个batch，batch大小/采样/增强/更新不变；PyTorch可保留使用过的缓存，收尾和CPU门控拟合不承诺持续80%，不添加占位张量。启动前验证输入与模型结果逐值一致、K10全折全任务采样、真实smoke。输出output/d9_tenfold_eight/seed1/{task0/k10,k10,queue}，日志logs/d9_tenfold_eight/seed1；预训练../CODE_DDP/pretrained/clip/ViT-B-16.pt，数据../multi-lane-main/datasets/EMOTIC；共同源../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1。入口 /opt/conda/envs/ddp/bin/python -u -m scripts.emotic.d9_tenfold_run smoke|formal --gpus 0,1,2,3,4,5,6,7。当前仅准备，尚未宣称预检通过或正式启动。

## 2026-12-10 三折/七折八任务完成并与五折归档复核

三折、七折共10套Task1–7续训114300步无跳步/FP32重试，70份CLS提取、16个门控和两组Validation封存、Test均完成。用同B版五折归档比较，固定/三/五/七最终Val为43.3302/43.6193/43.6268/43.6619，Test为32.9942/33.3323/33.1769/33.4259，Test八阶段平均40.1111/40.3420/40.3402/40.5064。七折最终Test相对五折+0.2490，原图配对95%区间[+0.0995,+0.3688]，相对三折+0.0936且跨零；Val八阶段平均五折最高。七折本图/同条件TRAIN均值/换图Test为33.4259/33.3948/33.3845，本图减均值区间跨零。三组每个K单种子，逐图额外收益仍待复验，保留七折作为本次Test最佳结果及同条件均值对照。三组1104组预测独立复算通过，完整输出已回传。详见实验工作树docs/d9_fold_count_eight_results_20261210.md。

## 2026-12-10 按用户要求迁回GPU0

迁移已验证：GPU0已完成Task7 epoch26，skipped=0；进程CUDA_VISIBLE_DEVICES=0，GPU0显存6177MiB/利用率96%，GPU1显存15MiB且无本实验负载。会话d9_fold_eight_back_gpu0_20261210，日志formal_return_gpu0.log；剩余训练、CLS提取、融合及Val/Test自动继续。

用户要求GPU1上本实验迁回GPU0。已精确停止自身尾段调度进程组184942，七折fold6保存到Task7 epoch25（尚余5轮）；其他九套模型和CLS已完成。调度新增D9_TRAIN_GPU参数，设置为0继续全部后续工作，原数值训练与融合代码不变。原断点与缓存保留；准备Git同步后从GPU0恢复，GPU1不再承载本实验。

## 2026-12-10 双GPU尾段分工已生效

九套三路已完成（全部三折、七折fold0–5）。已只中断本实验原进程组159199，将七折fold6从Task1 epoch2完整断点迁到GPU1；已核验GPU1完成epoch3、69更新、skipped=0、FP32 retries=0。GPU0同时最多4进程提取已完成模型的CLS，先行推进后处理；两卡环境变量CUDA_VISIBLE_DEVICES分别核验为0/1。新增尾段调度cdf635b1b3f053dc38d0731834965eb1b152c2b9，tmux d9_fold_eight_dual_20261210，日志logs/d9_fold_count_eight/seed1/formal_dual_gpu.log，状态queue/formal/queue_dual_gpu.json；后续保持原两组8任务融合/先Val封存再Test自动流程。原wrapper及数值配置未改，Task0拟合身份有效。当前GPU0采样显存8763MiB、算力利用率100%，GPU1显存6123MiB；用户要求的两卡显存90%未实现，因为仅余一套约6GiB训练，剩余任务的有效工作不足，未通过占位分配或重复任务填充显存。训练、CLS缓存、数据、旧产物均保留。新GPU查询失败会延期准入，已有子任务继续；计划/迁移记录在output/d9_fold_count_eight/seed1/dual_gpu_*.json。

## 2026-12-10 GPU0/GPU1尾段分工准备

用户授权将一部分任务分摊GPU1，希望两卡显存90%以上。检查时三折已完成，七折fold0–3/5完成，fold4即将完成，fold6刚开始；GPU0约18463MiB、GPU1空闲。当前剩余训练不足以让两张卡同时以有效训练占满90%。新增独立尾段驱动scripts/emotic/d9_fold_eight_dual_gpu.py：只将未完成折从原epoch断点移至GPU1，GPU0立即提取已完成各折的CLS，最多4个提取进程按实际显存准入，留1024MiB全局余量。不分配占位显存，不改变batch/学习率/模型/特征提取batch64，也不改原wrapper以保持已拟合Task0身份校验。GPU任务完毕后自动沿用原8任务融合拟合、先两组Val再两组Test。准备同步、核验计划后仅重启本实验进程组。

## 2026-12-09 三折/七折八任务正式实验已启动

完整smoke已通过：十套模型Task1–7续训、70份CLS提取、16个门控、两组各8阶段Validation/Test成功；正式采样2100轮114300步全通过，原图跨任务归属锁定。正式Task0门控复现三折/七折，最大参数差1.42e-13/4.28e-13。正式代码5e8b99c65ae8db08b46939d6c6ec200dd491d38f，分支exp/d9-fold-count-eight，两端一致。北京时间12月9日23:41启动tmux d9_fold_3_7_eight_20261209，入口bash scripts/emotic/run_d9_fold_count_eight.sh formal，GPU0最多3并行。当前k3/fold0、k7/fold0、k3/fold1均完成Task1首轮69更新，耗时62.52/63.30/66.88秒，GPU占用18341MiB/24564MiB、利用率100%。保留完整断点自动续训；复用Task0，其余Task1–7每任务30轮，全部完成后自动提CLS、拟合各任务B门控、先Val封存再Test，报告固定/本图/TRAIN条件均值/20次换图。结果output/d9_fold_count_eight/seed1/k{3,7}/formal/eight；日志logs/d9_fold_count_eight/seed1/formal_pipeline.log，队列状态output/d9_fold_count_eight/seed1/queue/formal/run_status.json。预计启动后11–15小时，即北京时间12月10日约11:00–15:00；此估计依赖GPU0保持当前资源和I/O速度，尚未完成正式效果评估。按用户要求确认启动后结束会话，不等待整轮完成。

## 2026-12-09 八任务扩展预检修正

小样本预检发现七折少数batch补齐尾部时重复人物，已仅在smoke中通过交换样本位置消除重复、保留人物曝光次数；不改变正式EqualUpdateSampler。正式两组全部2100轮/114300更新采样已模拟核验无重复。新增可复现入口 bash scripts/emotic/run_d9_fold_count_eight.sh smoke|formal，固定GPU0、BF16相关CUBLAS和线程环境；并发默认3。预检正在完成CLS提取和16个任务门控拟合及两组八阶段Val/Test，全部通过后启动formal。Task0复用、其余任务训练和B门控配置不变。

## 2026-12-09 三折与七折八任务扩展启动准备

用户授权三折/七折完整8task Validation+Test，GPU0可并行，确认启动后结束会话。新分支exp/d9-fold-count-eight，新增scripts/emotic/d9_fold_count_eight.py；复用已完成的各折Task0分支与CLS，锁定原图归属后扩展到其余任务，续训Task1–7，每任务30轮batch64 BF16 workers2、原Adam学习率0.0125/adapter0.0004、cosine及原BCE/adapter ASL不变。每套后续11430次更新，共10套114300次更新。门控为B full_one、PCA32 hidden16、512维融合、每任务全TRAIN100步AdamW lr0.003 wd0.01；冻结全量三路、投影和头。两组均先Val封存再Test，报告固定、本图、TRAIN条件均值和20次换图。入口CUDA_VISIBLE_DEVICES=0 /opt/conda/envs/ddp/bin/python -u -m scripts.emotic.d9_fold_count_eight run --mode formal --concurrency 3。结果output/d9_fold_count_eight/seed1/k{3,7}/formal/eight；日志logs/d9_fold_count_eight/seed1。每折7168MiB预算，GPU0最多3并发；任务切换时进度按task+epoch比较。Task0兼容接口的validation_seal.json只作TRAIN续训输入哈希封存，不用于选择或宣称新的Validation结果。预检后启动并给出基于实际速度的ETA。

## 2026-12-09 三/五/七折Task 0对照完成

十套新增三路（3+7）均完成30轮2520更新、无跳步或FP32重试，十份CLS提取成功，第二阶段均用4817张TRAIN原图。当前B固定起点、三折、五折、七折的Val/Test mAP依次为61.3520/54.3852、61.8799/54.5977、61.9024/54.8133、61.4224/54.8494。Validation预先选中五折；七折Test只比五折高0.0361点，95%原图区间[-0.3282,+0.4132]，没有稳定优势证据。五折本图/同条件TRAIN平均/换图Test为54.8133/54.8073/54.8223，逐图额外排序收益仍未验证。折外TRAIN初始BCE随3/5/7从0.209184降到0.203938、0.199431，支持更大训练补集改善基础组合误差，但不是最终门控收益保证。固定起点使用softmax([1,0,0])，不可直接当作历史64/16/20的54.5688基准。建议保留五折并以同条件TRAIN平均为强对照，暂不因本轮Test微差增加折数。正式21份结果已回传且SHA一致，134组存盘预测独立复算最大误差2.84e-14，Validation封存与Test绑定均核验通过，详见 `docs/d9_fold_count_20261209.md` 和 `output/d9_fold_count/seed1/compare_3_5_7/formal/`。结果仅Task0 seed1，未扩八任务。

## 2026-12-09 GPU0 已提升为两折实际并行

显存调度修正通过本地/远程五项测试及复用smoke端到端校验。运行代码 `d6d03fd4e805fd4b7fa37c1e77a495434851e4e1`，新会话 `d9_fold_count_gpu0_fill_20261209`；仅停止本实验原进程组，从七折fold0的第22轮完整断点恢复。已核验fold0完成第23轮、fold1完成第1轮，两者均84次更新、skipped=0、fp32_retries=0，各轮约97.1/97.3秒。GPU0实测已用20558 MiB/总24564 MiB、空闲3524 MiB、计算利用率100%；其他三个训练主进程仍在。调度上限3，当前显存实际容纳2折，保留全局1024 MiB和每个已运行折512 MiB额外余量。每折实际约6 GiB，余量不足增加第三折。与此前本实验单折约72秒一轮相比，首轮观察本实验合计吞吐改善，未代表其他任务或整次运行加速结论。入口、训练和评估协议不变；新日志 `logs/d9_fold_count/seed1/formal_gpu0_fill_pipeline.log`，核验记录 `output/d9_fold_count/seed1/compare_3_5_7/formal/gpu0_fill_verified.json`。二折已清理，后续只比较3/5/7。

## 2026-12-09 GPU0 显存利用调整准备

用户要求提高GPU0利用。实测总24564 MiB、已用14347 MiB、空闲9735 MiB、GPU利用率100%；本实验一折占6096 MiB，另外三个已有任务各约2728 MiB。旧队列把nvidia-smi宿主机PID与容器PID直接匹配，匹配失败后又完整预留9000 MiB，造成重复保留。新增本实验专用训练队列：每新折7168 MiB、全局1024 MiB余量、并发上限3。启动前读取该折progress epoch，只有本次进程完成新一轮后才将额外预留降到512 MiB；旧恢复点不能当作已完成初始化。capture沿用原保守队列、最多2并发。训练batch64、workers2、30轮2520更新、优化器、采样和种子全部不变，从epoch断点续跑。五项调度测试及语法检查通过。Git同步后仅重启本实验进程组，保留其他三个GPU任务。当前预计能同时容纳两折；更多并发不保证总吞吐提高。待记录实际启动状态。

## 2026-12-09 二折实验产物清理完成

用户明确决定不再进行二折并授权清理。已删除本次 `output/d9_fold_count/seed1/k2/` 的正式与smoke断点、CLS缓存、清单及六份二折专属日志；服务器删除40个文件，约233.29 MiB，本地删除32个文件，约4.66 MiB。旧2/3/5混合汇总和中断记录仅作历史留痕，不再用于当前训练或评估。三折、七折清单及新3/5/7预检产物校验未变，五折归档未触碰。当前候选仅3/5/7；现有七折正式队列继续，之后三折。无需恢复二折，也不再保留二折训练断点。清理凭据为实验工作树 `output/d9_fold_count/seed1/compare_3_5_7/cleanup_k2_20261209.json`。本条更新此前“二折产物保留”的当前状态；训练与评估代码未改动。

## 2026-12-09 七折替换完成并启动正式训练

K2两套已按用户要求停止（各保存12轮），旧队列已标记interrupted_by_user，所有文件保留。新3/5/7完整真实smoke通过，K5 B参数与归档最大误差1.99e-14。正式代码d4a525b59920358e6c4897b419d79b7eac427b1c，两端HEAD/upstream一致。会话 `d9_fold_count_357_20261209` 已启动K7，随后K3，K5归档复用。GPU0出现其他计算进程，仍按实时余量最多双并发。新正式状态及结果 `output/d9_fold_count/seed1/compare_3_5_7/formal/`，日志 `logs/d9_fold_count/seed1/formal_3_5_7_pipeline.log`。当前未完成正式评分，最佳折数待Validation锁定。

## 2026-12-09 用户将二折替换为七折

已按用户要求精确SIGINT停止二折正式训练及旧队列，保留所有K2日志与epoch恢复点。GPU0释放至41MiB。候选改为3/5/7，七折每套用约85.7%的原图；Task0 seed1、每套30轮2520更新、B门控全TRAIN100步、共同全量部署模型及Validation选K流程继续。K3和K7共10套三路按GPU0最多2并发运行，K5复用历史。先对新K7做完整smoke，新汇总输出隔离为 `output/d9_fold_count/seed1/compare_3_5_7/{smoke,formal}`，每K的三路数据仍在 `.../kK/{phase}`。本条取代此前2/3/5安排。

## 2026-12-09 折数对照正式启动

Task0、seed1、K=2/3/5 的真实完整 smoke 已通过。原生五折清单与归档逐字段一致，所有正式折的真实30轮采样器均核验为每套2520更新且同batch无重复人物。K5门控对归档B参数最大误差1.99e-14。正式运行代码18a2f4681ee169eceb69cf7d14c7eab743fe6997，两端HEAD/upstream一致。GPU0最多双折，tmux `d9_fold_count_20261209`，二折fold0/1已启动，随后三折fold0/1/2。流程自动提CLS、拟合各K的B门控、Validation选K并封存，再评分Test及换图/共用对照。正式结果未完成。结果 `output/d9_fold_count/seed1/formal/summary.md`、状态 `run_status.json`，日志 `logs/d9_fold_count/seed1/formal_pipeline.log`。本轮只比较2/3/5的Task0单种子。

## 2026-12-09 Task 0 折数对照准备

用户授权快速验证折数，已实查仅 GPU 0 空闲（RTX 4090，24GB），GPU 1–7 正在运行任务。新分支 `exp/d9-fold-count` 比较 K=2/3/5，复用五折分支与同一全 TRAIN 部署三路，新训二折和三折共 5 套。仅 Task 0、seed 1，按原图分折，完整 4,817 图/5,353 评分人物，30 轮、每套 2,520 更新。第二阶段沿用 B 组 Full=1 自由逐图逐维门控，100 步 AdamW。Validation 选择折数后统一 Test，同报固定、本图、TRAIN 同条件均值、换图。入口 `bash scripts/emotic/run_d9_fold_count.sh smoke|formal`，`output/d9_fold_count/seed1/` 和 `logs/d9_fold_count/seed1/`。准备 GPU0 最多双折并行，真实 smoke 通过后启动正式。该比较限定候选折数、一个任务和一个种子。

## 2026-12-07 Full=1 五折来源与调整幅度四组执行

EMOTIC B5-C3、seed 1，完成来源与幅度四组八任务。先导 Validation 选中折外自由组 B，最终 Val/Test 为 43.6268/33.1769。自由门控只换特征来源，B 比等量已见 A 高 3.2668 个 Test mAP 点 [2.7991, 3.7243]。B 本图比同条件 TRAIN 均值低 0.0140 点，区间跨零。 [完整报告](docs/d9_oof_shrink_results_20261207.md)

## 2026-12-06 全 TRAIN 折外 CLS 八任务对照完成

Task 0–7 正式 Test 中折外组每阶段都高于固定和两组已见。26 类 Test mAP 为固定 33.1969、全量已见 33.0092、等训练量已见 33.0631、折外本图 33.2745、折外 TRAIN 同条件均值 33.2792。折外本图相对固定 +0.0776 点，相对等训练量已见 +0.2114 点。换图和均值对照未显示本图额外 mAP 收益。 报告 `docs/d9_full_train_oof_eight_20261205.md`。

## 2026-12-05 Task 0 全 TRAIN 折外 CLS 对照

正式 Task 0 Test 固定 54.5688、全量已见 54.3935、等训练量已见 54.4863、折外 54.7092。折外组同条件 TRAIN 均值 54.7352、换图 54.7202。折外训练改善了整体排序，逐图配权的额外 mAP 收益仍待验证。 报告 `docs/d9_full_train_oof_cls_20261205.md`。

## 2026-12-05 全 TRAIN 第二阶段损失八任务对照

七组已完成八阶段 Validation 和 Test。最终 Test mAP 固定 33.1969、原 BCE 33.0092、ASL-4 33.0576、加权 BCE 33.0622、排序保护 33.0047、DB Loss 33.0623、Hill 33.0589。六个学习组本图 mAP 均低于同条件换图均值。 报告 `docs/d9_full_train_loss_eight_20261205.md`。

## 2026-12-05 全 TRAIN 逐图逐维门控的 Task 0 损失对照

Task 0 全 TRAIN 换损失已完成。Test mAP 固定 54.5637、原 BCE 54.3863、ASL-4 54.4895、加权 BCE 54.5384、排序保护 54.3567。加权 BCE 的 Test BCE 更低，本图 mAP 低于同条件换图。 报告 `docs/d9_full_train_gate_loss_results_20261205.md`。

## 2026-12-04 全 TRAIN 逐图逐维融合加入类别内排序

完成全 TRAIN 逐图逐维门控的类别内排序对照。训练拟合改善没有扩大到 Validation/Test。最终 Test 上固定 33.1969、BCE 33.0092、BCE＋排序 32.9531。同条件换图的排序组为 33.0050。 报告 `docs/d9_classwise_gate_20261204.md`。

## 2026-12-03 八任务 PCA 输入宽度对照

从纯 CLS 的八阶段模型出发，固定／32／128／512 维按同一训练和评估协议进行比较。 报告 `docs/d9_pca_width_eight_20261203.md`。

## 2026-12-03 三视图图文可靠性八任务

全 TRAIN 冻结三路的 B5-C3 八任务已完成。固定／只看任务分数／加三视图 CLIP 的最终 Val mAP 为 43.6263／43.4300／43.4759，Test 为 33.1969／32.9747／32.9526。按同一名额模拟增加 Face，Test 中受损的人×类组合为 1,023／1,024（各选 1,204）。 完整报告 `docs/d9_viewclip_eight_20261203.md`。

## 2026-11-29 原生 attention 与全 TRAIN 八阶段迁移完成

seed1 两来源 Val/Test 已完成。按 Val 两边均选原生第十层 attention。全 TRAIN Val 43.5967/51.1072，Test 33.1720/40.2801，历史目标最终差 0.0050、阶段平均高 0.0718；同源固定 Test 33.2019/40.2847。90% attention Test 32.6783/39.9701。全量接收三路只换 attention 得 33.1728/40.2772，Person、Face 的局部方向分别 10/24、7/16 组相符，尚无稳定逐图增益。暂缓五折重训，优先检查 attention 与人物框位置的对应。128 组预测与逐类 AP 已复算，232 文件已同步本地并核对 SHA。实验分支 codex/d9-attention-transfer，结果 output/d9_attention_transfer/seed1，全文 docs/d9_attention_transfer_results_20261129.md。

## 2026-11-29 原生 Selector 注意力与全 TRAIN 迁移

已授权首轮三步，seed1 两来源八阶段同批 Val/Test。90% 留出原图拟合共用、人数/可靠脸、额外第十层原生注意力或最后 CLS/patch；共用初始为零、辅助分数范围 [-0.50,0.25]。独立实验分支 codex/d9-attention-transfer，结果 output/d9_attention_transfer/seed1，日志 logs/d9_attention_transfer/seed1。五折重训是条件性的后续实验。

## 2026-11-28 14:59 GPU0单卡加速正式接续已启动

补充归档：393份预检、测速和启动记录已同步本地根目录output/logs；归档acceleration_artifacts_20261128.tar.gz（114804396字节），SHA256 448c02d8a31c6cf8c382b1cbcca2d1a3559a43f015a259bd436e225f5d47e26c，校验通过。正式仍运行，当前同步不是完整正式结果。15:02后服务器其他GPU出现新的占用，已再次核对本实验协调器及存活worker的CUDA_VISIBLE_DEVICES均为0；先前6.66GiB/68–98%是启动15秒观测，不代表后续含外部作业的整卡总量。

按用户最新要求只用GPU0、最多4独立任务并发，GPU1空闲。两端启动HEAD/upstream4878e039852e22ac1f7c0de00090c3fc4b6e9da2、工作树clean，分支codex/d9-task-patch-speed；运行digest6f44a7ec1602bd3969361acaa72d3f5ef344e59af5cad6d50a45160a64332a69。旧PID3175867已主动SIGINT停止并保留全部产物；旧run_state的KeyboardInterrupt为本次接续操作，详情在旧acceleration_handoff.json，非模型异常。

新tmux ml_d9_task_patch_speed_20261128于14:59:29启动，正式phase14:59:30运行。已按SHA导入160份完成候选拟合，当前full任务3/4/5/7在GPU0并行；后续继续剩余任务与完整8阶段Val/Test，两个来源Val均封存后才能Test。启动首轮15秒实测GPU0显存峰值6818MiB（约6.66GiB）、利用率68–98%；GPU1仅11MiB、空闲。该观测不是整个流程峰值承诺。

新输出output/d9_task_patch_speed/seed1_20261128，主日志logs/d9_task_patch_speed/seed1_20261128/formal_launcher.log，各任务日志formal/fit_*.log；入口--phase formal --gpus 0 --resume-from旧formal。完整验证：26 Linux测试通过；真实预检196.867s、旧新896模型状态/928预测等数组/288特征数组/8阶段对照逐值一致；300步6组真实TRAIN也逐值一致。单卡4并发patch吞吐3.11倍；大任务CLS单拟合3.06倍、四分区23.35倍、patch单拟合无提速，不能等同整批倍率。仍未有新完整正式效果结果，不宣称达标33.1770/40.2083。运行使用4878e03，后续文档提交与运行身份区分。

## 2026-11-28 用户最新调整：正式仅用GPU0

用户补充“如果占用内存不多，就放在一张gpu0上跑”。采用已实测单卡最快的最多4任务并行，正式--gpus 0、CUDA_VISIBLE_DEVICES=0；GPU1不再用于正式运行。两来源Val/Test依次在GPU0处理，并保留两Val先封存规则。测速和预检已完成，GPU1此前的临时使用结束。启动后记录实际显存，原两卡计划以此条为准；科学配置与已通过的数值一致性检查不变。

## 2026-11-28 14:57 两卡接续前验证完成

优化代码566115e。26项Linux测试全部通过。GPU1四任务并发真实预检14:53:04–14:56:21完成（196.867s），两来源8头均拟合、Val/Test覆盖task0/7。与旧预检独立比较：896份最终/折内状态、928个TRAIN/Val/Test数组、288个特征数组和8阶段全部指标/对照/权重统计逐值一致；两来源选择及Val均值锁相同。新代码配置digest6f44a7ec1602bd3969361acaa72d3f5ef344e59af5cad6d50a45160a64332a69。

准备以SIGINT停止仅原57489e4正式进程（PID3175867），记录主动加速接续，保存其已完成候选JSON；原输出不清除。新正式入口python -m scripts.emotic.d9_task_patch_parallel --phase formal --gpus 0,1 --resume-from ../multi-lane-main-d9-task-patch-20261128/output/d9_task_patch/seed1_20261128/formal。新独立worktree multi-lane-main-d9-task-patch-speed-20261128，tmux计划ml_d9_task_patch_speed_20261128。仍两来源40行、全部8阶段Val/Test，与原实验同科学配置；最大4任务/卡。运行后以新formal_launch.json、resume_import.json、run_state和worker日志为准。

## 2026-11-28 14:52 并发测速完成，进入回归与真实预检

GPU1 full/task3相同100步patch拟合：单进程7.0285s；双进程共7.6364s（吞吐1.84倍）；四进程共9.0461s（吞吐3.11倍）。7次拟合全状态SHA完全相同。选训练每卡4独立任务、两卡合计最多8任务，按剩余工作量分配；评估仍每卡1来源。6组真实TRAIN300步原/优化状态与预测逐值一致；最大patch单拟合21.7453→22.3534s，没有单进程提速，主要依靠并发；CLS3.06倍/四分区23.35倍。

新增StagePredictor保持同头特征在GPU，缓存无可学习reader的描述（包含原图、逐次换patch及空间打乱的不同键），不缓存可学习patch输出。原predict及特征捕获文件保持不变。正式前要求25+项Linux回归、真实两来源8头预检通过，并与旧预检逐值比较。GPU0旧正式仍继续，未终止或替换产物。

## 2026-11-28 14:48 执行优化验证与两卡调度

GPU1真实TRAIN测速：全TRAIN task3、8557图/11175人物，300步CLS原5.3606s→缓存1.7521s，四分区36.8617s→1.5789s；逐值核对参数、中心、损失轨迹和预测通过。三路确定性CPU prefix sum按列合并一次传输，保持求和顺序；CPU/CUDA全部10新增候选短训练及描述/梯度一致性2项测试通过。可学习patch的300步检查仍在运行。小任务CPU测速更快，但跨CPU/GPU数值并非本次保证范围，因此不将正式拟合迁到CPU。

新增parallel入口与独立配置，按任务分配GPU0/1，最长未完成任务优先；每卡一个拟合任务为初始并发方案，评估按来源分卡，两Val封存后才有Test。正式接续只复制旧协议e3afb150下已封存候选JSON并记录SHA，不覆盖旧结果/旧工作树；每份由现有数据/配置/特征身份验证后复用。预检通过且测速核对通过之后才能切换。输出output/d9_task_patch_speed/seed1_20261128，日志同前缀。

## 2026-11-28 融合执行速度优化（进行中）

用户要求最多使用GPU0/1加速当前完整八阶段实验。独立分支codex/d9-task-patch-speed，基于fda82fb；原GPU0正式进程继续运行。检查发现已为全批融合拟合，batch64只作用特征提取；CLS/四分区静态描述反复计算，patch输入每步重复转float/遮蔽/检查，确定性CPU人物汇总造成同步。先测试缓存不变描述与patch输入，保留CPU prefix sum的运算及梯度顺序；计划按任务在两卡调度。所有公式/监督/300步/三折/Val先封存均保持。

测速入口python -m scripts.emotic.d9_task_patch_benchmark --steps 30，GPU1，EMOTIC equal90/task6与full/task3原TRAIN缓存；Adam LR.001 L2.001 seed1全批，CPU单线程/FP32/TF32关闭/严格确定性。后续300步核对全部参数、曲线、中心与预测逐值相同。输出output/d9_task_patch_speed/seed1_20261128/benchmark，logs同前缀。仅新增执行优化文件并调整task_patch_readout可分任务拟合；旧模型与捕获代码未改。尚未宣称测速通过或切换正式进程。

## 2026-11-28 14:27 两来源40条完整八阶段正式启动

实现57489e42c14aa4699f409ddcc99b6a8e55572809已按Git-only推送并同步独立服务器worktree，分支codex/d9-task-patch-fusion；启动时两端HEAD/upstream一致、服务器clean。23项Linux测试通过（10新增、13旧路径回归），配置与来源检查通过。GPU0真实预检14:22:23–14:26:02完成，219.30秒、exit0；八个任务均拟合，Val/Test检查task0与task7全部已见头。

独立复算通过321个Python文件身份、36份任务特征档、16份父TRAIN特征绑定、224个最终模型、672份折内指标、160主阶段读出、144次原logits融合逐值重放、504次GPU特征到分数逐值重放、264项保存对照指标。所有最终patch模型在0基step1得到BCE梯度；两来源配对人群/标签/Face标记一致，Val封存有效。预检digest e3afb150ab6f5bdb59c3a8aa34a11a4d49c697a5930912c6c0df4c8de6db90b6。

正式实验已于北京时间14:27:37启动，phase自14:27:39运行，GPU0独立tmux ml_d9_task_patch_formal_20261128。范围为两来源各20条（合计40条），全部task0–7 Val/Test；复用四个旧方法形成按头独立/当前广播配对，再检查有界b+u、负下界-.50、u均方惩罚0.01。三路和原标签协议保持，Full1/辅助0起步，300步Adam LR.001，无已知固定比例初始化。当前90%来源task0原模型重放及新增共用调整已完成，仍在拟合，未产生完整正式结果。

入口CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_task_patch.sh formal，输出output/d9_task_patch/seed1_20261128/formal；日志logs/d9_task_patch/seed1_20261128/formal_launcher.log，正式启动凭据formal_launch.json，退出记录formal_exit.status。估计2–4小时，约今天16:30–18:30，待全TRAIN实际耗时校准。完成两来源全部Val并封存后才评价Test；对照33.1770/40.2083及同源固定。所有运行结果以57489e4和以上digest为准，之后文档提交与运行身份分开记录。分支层面分折重训/扩大32维投影均依前述条件待证据，不在此批启动。未合并main，未改保护test-only或服务器主工作树原有文件。

## 2026-11-28 新实验Linux首轮检查

32cbcc4已Git-only推送并同步独立服务器worktree。10项新增测试中9项通过，包括全候选确定性CUDA拟合、旧任务特征与独立路径对应、两区间同初始梯度；端到端测试发现逐任务拟合存档目录未创建，已补建目录。另锁定representation/初始化/评价方式字段，避免配置名义改变而实际读取不变。真实预检和正式均未启动，待提交修复后重验；原失败日志保留。

## 2026-11-28 启动各Task Forward独立融合与有界调整实验

用户明确“开始执行”上轮下一步方案。新分支codex/d9-task-patch-fusion，本地tmp/d9_task_patch_20261128，基于5ceea9b；带入上一轮未提交分析文档，保留旧worktree原改动。服务器计划独立multi-lane-main-d9-task-patch-20261128；主工作树154项、test-only5项未提交状态保持。

本轮两来源各20结果行，共40：固定/初始2项，原共用/CLS/四分区/可学习patch四方法×当前广播与各头独立2方式共8项，三特征读法加有界共用项3项，下界-.5的共用与三特征4项，三特征增加逐图u均方惩罚0.01共3项。各任务拟合14模型，其中4复用父实验封存结果、10新增。所有输入仍为32维最终CLS与196patch，三路冻结、无原logits比例输入、Full1/辅助0起步、上界+.25；负向有界函数B*tanh(.25*u/B)与正向.25*tanh(u)在0处斜率均.25，B=.25或.50，不导入历史比例。新共用b在总有界映射内部。逐图惩罚只作用u，不惩罚b。

EMOTIC seed1；90%分支用另10% TRAIN当期合法人物拟合，全TRAIN用全部当期合法人物，训练曝光限制不变。原图三折、Adam全批300步LR.001、参数均方L2.001、weight_decay0无scheduler；100比例交换/10patch换图/一次分区位置打乱。所有Val先完成并封存，之后所有Test；各头自己的方法中按Val平均/最终/声明顺序选定，仍报告全部候选。最终task7全部26类及8阶段全已见类平均，对照Test33.1770/40.2083与同源固定。预检拟合全部8头（小人群、5步），评价task0/7（2交换/2patch换图），不能作效果结论。

新增可选task_final_tokens接口只读取每条Task Forward的真实最终CLS及其Frozen9后空间流；捕获开关原logits逐值重放，正式当前头特征必须与父实验全部存档逐值相同。新输出明确区分prediction__/control__命名，修复旧CLS均值对照与CLS+均值方法数组重名问题，旧产物不覆盖。新模块task_patch_fusion.py、提取/拟合评估/执行脚本、JSON配置和10项测试。已有四个模型文件仅新增可选捕获；旧训练推理默认路径保留。

原输入来源沿用d9_equal_updates/seed1_20261119/formal、d9_sample_fusion/seed1_20261118/sample_full，原logits/名单缓存d9_summary_eight/seed1_20261127/formal，父patch缓存d9_final_patch/seed1_20261127/formal。入口CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_task_patch.sh execute；输出output/d9_task_patch/seed1_20261128，日志logs/d9_task_patch/seed1_20261128。预计正式2–4小时，须预检后校准。分支层面分折重训、更高投影维度、扩网络及新损失均等90%证据成立后再推进，本批不启动。当前静态AST/JSON/bash检查通过，Linux测试/真实预检/正式启动待完成；无main合并。



## 2026-11-28 最终CLS与完整patch的八阶段正式结果已分析

正式运行北京时间2026-11-27 22:08:09–23:27:17完成，4747.32秒、exit0；运行HEAD35d0c1443cb5cb99ac86d8b84f335769dc9bbf46，分支codex/d9-final-patch-fusion，启动记录HEAD5ceea9b。两来源各8组、完整task0–7 Val/Test。12个学习配置均未同时达到Test33.1770/40.2083。Val在六个学习方法中均选任务共用比例：90% Val43.4783/51.0637、Test32.5708/39.8291；全TRAIN Val43.2624/50.7698、Test32.9305/40.0558。全TRAIN原固定33.2019/40.2847达到Test目标，但未学习，不能算新方法成功。90%/全TRAIN可学习patch分别Test32.4738/39.7163、32.8807/39.9471。

所有逐图特征方法在两来源两split的阶段平均均不如同Face可用性组均值；全TRAIN可学习patch相对100次交换的阶段平均Val/Test为-0.08793/-0.04668。不是patch未更新：32个最终读取模型均在0基step1获得BCE梯度。90%task6仅47原图62人；task7 patch的TRAIN mAP57.0903→61.9521，三折仅57.3753。全TRAIN三折未消除分支训练曝光；task7相同当前阳性可靠Face条件下，TRAIN单路Full/Person/Face79.1275/98.2037/99.2575，Val51.0555/46.7370/48.0600，Test50.3270/45.1513/44.2326。初始BCE对辅助分数的梯度TRAIN要求加权、Val/Test要求减权，说明训练相对可信度不能直接泛化。

结构风险：当前任务3类监督却广播全部26类；TRAIN中心化且无共用b去掉统一偏移；A0.25限制可靠Face Full至51.42–63.57%、缺Face67.92–77.73%，排除了64/80固定读出，但不等于指标理论不可超越。新patch方法与旧摘要统计不同：task7 Test辅助分数近边界比例90%40.37%、全TRAIN61.79%，需记录饱和；统计包含之后可能被mask的Face分数。当前TRAIN全为至少一项当前类正标签的人物，完整名单特征不等于完整名单监督。

结果/日志已同步本地主项目，约4.7GB完整patch缓存保留远程；正式产物包135MB、SHA256 5b5a912487cedbc48b31ed18c1887f001c4a2bd13aa8fd837596a5c26661d132。Linux只读复算通过316代码文件、48特征哈希、256主阶段读出、288折内指标、192原logits融合与权重逐值重放、192首交换、352对照指标。发现32份npz的cls_mean_logits键冲突：CLS均值对照原数组被CLS+patch均值主方法数组覆盖；从封存分数重建后JSON指标一致，主结果不受影响，后续需分开method/control键。不能宣称所有原始对照数组无问题。

详细公式/变量/16行结果/完整阶段表/历史失败/下一步在tmp/d9_final_patch_20261127/docs/d9_summary_fusion_coverage_20261126.md的2026-11-28部分；派生证据output/d9_final_patch/seed1_20261127/analysis_20261128/{analysis,train_weights,population}.json。建议先隔离各Task Forward自己的融合规则，再处理三路未见的融合监督来源，配对检验有界共用项与逐图项，最后单独检验负向分数范围/patch维度；历史按头封存、补负例、排序和逐人逐类均有失败，不能保证单项修正成功。当前仅分析及文档更新，未修改业务代码、未启动新批次、未提交推送或合并。原主工作树用户改动及保护test-only保持。

## 2026-11-27 22:08 正式启动两来源完整八阶段patch融合实验

用户明确要求启动正式实验，包含90% TRAIN和全TRAIN的8task Test。已核对本地/服务器分支codex/d9-final-patch-fusion、HEAD/upstream均35d0c1443cb5cb99ac86d8b84f335769dc9bbf46，工作树clean；92项测试和真实预检有效，正式与预检digest同为718e6ba955f50264ba7423cbcebc1dae97541727906741fbf3ea74ee49855ec9。GPU0空闲、磁盘约1.2T可用后启动唯一tmux会话ml_d9_final_patch_formal_20261127，启动北京时间2026-11-27 22:08:07，正式phase自22:08:09运行，未重复启动其他实验。

保持预先声明配置：EMOTIC seed1；90%分支来源用另10% TRAIN学融合，全TRAIN来源用全部当期合法TRAIN人物；八种对照×两来源共16结果行（12个学习配置）；全部task0–7，最终26类和8阶段全部已见类均值。三路冻结，最终CLS＋196patch逐token投影32维；Full分数1、辅助0起步、A0.25；全批Adam300步、LR0.001、所有新增参数均方L2系数0.001、无scheduler、原图三折、100次比例交换、10次patch换图。两来源完整Val后封存选择，再提取和评价全部Test；目标原D Test33.1770/40.2083，另同批Val44.0329/51.1335参照。

服务器入口CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_final_patch.sh formal，输出output/d9_final_patch/seed1_20261127/formal，日志logs/d9_final_patch/seed1_20261127/formal_launcher.log；启动凭据formal_launch.json，退出后formal_exit.status。当前90%来源task0/1的完整patch已提取，正在继续TRAIN提取，无错误或退出记录。初估1–2小时、约11月27日23:15至11月28日00:15完成，尚未实测全TRAIN拟合耗时，须以后续进度校准。正式结果尚未生成，不以预检或局部阶段判定达标。正式运行代码HEAD固定35d0c14，随后文档提交与运行身份分开记录。


## 2026-11-27 最终CLS＋完整patch融合修改完成，真实预检通过

新代码位于tmp/d9_final_patch_20261127，分支codex/d9-final-patch-fusion；运行代码e18158ca1bd8ac7715de7a20785f6be99012c042，已Git-only推送/同步服务器独立worktree。实现8种对照×90%/全TRAIN两来源，共16结果行（12个学习配置），正式入口覆盖task0–7完整Val/Test。Full=1、辅助从0开始、统一A0.25，无历史固定比例初始化；输入最终Task CLS与全部196空间位置的32维固定投影特征，最终仍只加权原logits。原固定仅评价，不参加拟合。

验证完成：13项新增测试（含全部六方法确定性CUDA拟合、原图监督人数与BCE一致性）及79项旧路径回归全部通过。真实task0/7两来源TRAIN/Val/Test预检完成，第一次完整提取与拟合180.30秒；最终运行记录修正后复用12份哈希相同的特征重验9.14秒，exit0。独立审计通过316个Python文件身份、12份真实特征的原logits逐值重放、72折内模型、24最终模型、64阶段读出、48次GPU预测逐值重放。8个最终patch读取模型均从第2次梯度计算起收到真实BCE梯度（0基step1），不是只有最后矩阵在更新。

解决了torch2.0.1严格确定性下CUDA cumsum/bincount的运行限制：仅汇总后的小特征矩阵在CPU可微聚合，监督人数在CPU预计算，GPU保持相同图均衡BCE与读取参数梯度。捕获接口不改变三路原输出。运行协议允许后续仅文档提交改变HEAD，保留首次执行身份；代码/config/source改变仍拒绝复用。失败尝试、通过版本和最终版本记录都保留。

126个结果/日志文件已同步本地主项目output/d9_final_patch/seed1_20261127和logs/d9_final_patch/seed1_20261127，压缩包SHA256为7afab283785760691c921f1e9823c549bc90c51cf57635ff7bd0bf45f1c0d8f6。详细修改说明在实验worktree的docs/d9_summary_fusion_coverage_20261126.md末尾。正式全量效果实验尚未启动，本次小样本预检不能用于33.1770/40.2083达标判断；准备好的正式入口为CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_final_patch.sh formal。原主工作树及test-only未改业务文件，未合并main。

## 2026-11-27 真实patch预检通过与运行记录修正

8b39000的12项新增测试及此前79项回归通过；GPU0预检17:44:56–17:47:56完成，exit0，两来源task0/7 TRAIN/Val/Test全部通过。独立复算通过：316个Python文件身份、12份真实特征原logits逐值核对、72个折内模型、24个最终模型、64个阶段读出及48次GPU预测逐值重放。正式8阶段效果实验尚未启动。

最后审查发现仅更新文档HEAD后重新调用预检入口会误报运行协议不同，已改为保持首次执行head/branch，严格比较代码/config/source等其余内容；代码或配置改变仍拒绝复用。这项运行记录修正增加1项测试（新增合计13），将复用全部12份哈希相同的特征做最终预检，不重复图像前向；前一次通过的预检记录保留。


## 2026-11-27 真实patch预检修复监督人数统计

6fcee75的11项新增（含CUDA汇总）测试通过，另79项旧路径回归通过。17:35 GPU0真实预检已完成90%来源task0/7完整patch提取，两阶段原生batch64的捕获开关及原存档logits均逐值一致。拟合入口随后遇到旧image_bce的CUDA bincount不支持严格确定性；未产生正式效果结果。已在新拟合器中从CPU监督人物索引预计算每图合法人物数，GPU保持相同BCE/按人物数除后原图平均公式，未修改旧损失模块。新增全部六种方法的确定性CUDA拟合及初始BCE一致性测试；累计新增12项，等待同步重验。原失败预检与日志将保留，已封存的两个特征文件在捕获代码哈希不变时校验复用。


## 2026-11-27 patch实现阶段验证

实现f543ed0已按Git-only推送并在服务器独立worktree /mnt/haoyuan/workspace/multi-lane-main-d9-final-patch-20261127同步；主工作树154项、保护test-only5项原状态保留。10项新增测试和79项受影响的旧路径回归全部通过，配置/来源检查通过。GPU确定性微检查发现当前torch2.0.1不支持浮点CUDA cumsum；已将仅完成patch汇总后的小特征矩阵按原图在CPU做可微累加并传回GPU，保持全部patch读取在GPU和严格确定性，不关闭确定性选项。新增CPU/CUDA前向及反向一致性回归，待同步验证。此问题在真实预检前发现，尚无正式效果实验结果。


## 2026-11-27 最终Task CLS与完整patch融合：开始实现与验证

用户要求“开始执行修改”。新建独立worktree tmp/d9_final_patch_20261127，分支codex/d9-final-patch-fusion，基于e38d866；上一分支未提交解释文档带入新分支，旧工作树改动保留。新增final_patch_fusion.py及提取、训练评价、执行入口、统一JSON和10项测试；四个旧模型文件仅增加冻结推理可选final_tokens接口，读取当前任务原分类头前CLS及Frozen Forward最后block全部196patch，不改原分类路径。

配置：EMOTIC CVPR17 seed1，两来源沿用90%补足更新分支+另10%融合TRAIN、全TRAIN分支+全部当期合法TRAIN；原checkpoint位于既有d9_equal_updates/seed1_20261119/formal及d9_sample_fusion/seed1_20261118/sample_full，旧原logits和摘要缓存只读复用d9_summary_eight/seed1_20261127/formal。两来源各8种：原固定只评价、初始不学习、任务共用、CLS、CLS加patch均值、四分区、可学习patch汇总、再参考Full CLS。共16结果行，12组学习。没有64/16/20初始化，Full1、辅助0起步；统一A0.25；任务共用对照只有有界b，特征组无额外b。

特征按token LayerNorm后用固定数据无关投影压到32维，全部196位置保留；CLS缓存float32、patch缓存float16，学习以float32读取。单个patch评分隐藏维8，本路参数独立，条件版只增加辅助路的Full CLS项。同图完整人物名单汇总，Face无效特征为零且逐人mask；TRAIN中心随读取参数在图内更新，拟合后封存。参数量initial0/shared2/cls196/cls_mean388/cls_regions1732/cls_patch1948/cls_patch_full2460，不宣称等容量。

正式全批Adam300步、LR0.001、所有新增参数均方L2系数0.001、weight_decay0、无scheduler、GPU float32无TF32，原图三折，100次比例交换、10次patch换图、分区位置打乱、Val锁定组均值。当前任务比例广播全部已见头，Val两来源完成封存后才提取并评价Test；task0–7完整八阶段final/average对比原D及同源固定、初始、共用、CLS、等权patch。提取batch64/workers2，保持原AMP/TF32以核对原logits。patch换图按原图Face可用性选另一张图，再匹配人物Face状态，人数不同时循环使用并记录。

本次验证范围为Linux单测及task0/7真实预检：每Face可用性组最多12原图，5步、2次比例交换、2次patch换图，配置其余相同。入口bash scripts/emotic/run_d9_final_patch.sh tests/preflight；完整入口execute按check→tests→preflight→formal。输出output/d9_final_patch/seed1_20261127，日志logs/d9_final_patch/seed1_20261127。本地AST/JSON/bash/diff静态检查已通过，Linux及真实预检待执行。旧保护test-only工作树保持不动。


## 2026-11-27 完整patch用于学习logit融合比例：解释方案，尚未实施

用户要求由浅入深解释此前最终Task CLS＋完整patch候选，沿用Multi-LANE术语。已核对实际实验worktree代码：分类头前Task CLS来自Task Forward最后的ln_post/proj/normalize输出；完整空间patch需另取Frozen Forward最后block的图像流并排除image CLS。Person/Face应取当前任务原有Frozen9交互后的对应任务图像流，不能以Task Forward末尾Selectors替代patch；三路计算和分类头冻结。以下为修订建议，不是已完成的新实验。

覆盖旧提案中的历史64/16/20先验和无约束b：所有新学习配置从Full分数1、辅助0起步；辅助=A*tanh(特征输出)，首批解释以共同A0.25为例，固定约束比较特征，不按已知固定比例初始化。只看任务的共用比例对照为辅助=A*tanh(b)，b=0初始化，仅作为任务级对照；特征组不额外加共用b。普通特征输出采用TRAIN中心化的描述乘最后矩阵，最后矩阵置0；内部patch读取参数小随机初始化，不能把多层网络所有层置0。

候选由浅至深：最终CLS；CLS加同层全部patch等权平均；CLS加四分区patch均值/波动；CLS加本路CLS决定的逐patch权重并汇总；辅助patch评分额外加入Full CLS。局部卷积保留二维位置的版本放在后续独立扩展。首批8种含原生固定评价对照、[1,0,0]不学习、任务级共用比例及上述5种特征组；两来源共16结果行，其中12组需学习。新增初始和同层等权patch对照用于区分起点、patch内容和学习读取的贡献。32维固定逐token压缩只是控参数实现候选，会损失通道信息，不能宣称保留全部原始信息；各组训练预算一致不等于参数量一致。

同图人物先各自形成特征，再按原图汇总输出一套基础分数，Face逐人mask。阶段t使用该阶段Task CLS和匹配patch，当前比例沿用上轮广播全部已见头，故当前类BCE与旧类mAP的差异仍需检查。监督仍是当前合法TRAIN真实标签的图均衡BCE，经融合误差传到两辅助分数和patch读取参数；没有最佳比例/patch权重标签，也不把原分类logits放入比例输入。90%分支用另10%融合TRAIN；全TRAIN用全部当期合法人物且保留训练曝光说明；正式同批8阶段Val/Test，task0/3/6只能预检。检查本图patch换成同可用性其他图、最终比例同组交换及均值对照；二维位置打乱只解释分区/卷积的排列依赖，普通加权汇总仅交换token顺序本来就不变。

本轮只补充解释和上下文，未修改模型或训练配置、未新建实验分支、未提取特征或运行新实验、未提交推送。旧16组分数约束实验已经完成，不再沿用早期“仍在运行”的描述。详细解释记于实验worktree的docs/d9_summary_fusion_coverage_20261126.md。


## 2026-11-27 四档分数约束：完整8阶段Val/Test已完成

用户授权的16组学习配置及4个对照均完成。运行代码86fe140b310bb1083bf1a1b03b8cbc9e4e03ca3d，分支exp/d9-feature-fusion-bounds；正式运行北京时间16:02:20–16:08:51，390.83秒，CPU。6项测试与真实缓存预检通过；独立复算310个Python文件身份、16个TRAIN阶段/384个折内模型、320个阶段读出、256个均值对照及首次交换、16套配对评估人群，全部通过。两来源先全部Val锁定再全部Test，最终task7为26类、average为8阶段全部已见类mAP平均。

16组学习配置均未同时达到原D Test33.1770/40.2083。Val选出的90%来源“平均相似度+A0.75”为Val43.4495/51.0156、Test32.5207/39.7832；全TRAIN来源“平均相似度+A0.10”为Val43.3222/50.8242、Test32.9899/40.1098。原生全TRAIN固定对照Test33.2019/40.2847达标，但该对照未学习，不能算新方法成功。所有新方法均从[1,0,0]开始，无64/16/20先验或可学习共用bias。

90%所选组相对初始读出Test final/average提高0.0400/0.0353，但相对同源固定下降0.2349/0.2151；全TRAIN所选组相对初始下降0.0039/提高0.0002，相对固定下降0.2120/0.1749。90%所选组Test平均相对同Face可用性均值对照为-0.0065、相对100次交换均值为+0.0011；全TRAIN大幅度对应统计A0.75在Val/Test的8个阶段全部不如交换均值。所有评估分数均未达到0.95A，不能把失败直接归因于tanh饱和。两所选组Test可靠Face的Full均值/标准差分别57.5851%/0.2953个百分点和57.6095%/0.0022个百分点；Full主导已保证，但逐图调整的有效性仍不足。

95个结果/日志文件已同步回本地output/d9_feature_bounds/seed1_20261127和logs/d9_feature_bounds/seed1_20261127；压缩包SHA256 c6a9d30e9536c97b29e516f2d9d7a96a08ec875de40f8ba20b9dbcfdfb27fa4e已核对。完整20行结果、阶段值、逻辑诊断见docs/d9_summary_fusion_coverage_20261126.md末尾；机器复算记录formal/independent_audit.json。下一步建议优先改进冻结patch特征的比例输入，分开检查辅助分数负向范围与特征信息量，不再单独盲扫对称A；仅为建议，未启动新批次。全TRAIN折分仍未消除三路对TRAIN图片的训练曝光，单seed和重复使用Test限制仍需后续独立验证。

## 2026-11-27 16:02 四档分数约束正式运行

实现86fe140b310bb1083bf1a1b03b8cbc9e4e03ca3d已通过Git推送并在独立服务器worktree同步，分支exp/d9-feature-fusion-bounds，两端HEAD一致、服务器工作树clean。服务器6项测试和真实缓存task0/7预检通过，16:02:20北京时间开始formal；tmux为ml_d9_feature_bounds_20261127，CPU运行，不占GPU。90%来源8阶段拟合已完成，正在全TRAIN拟合；后续全部Val→封存选择→全部Test→逐文件复算和同步结果。预计正式运行10–25分钟，尚无完整结果。输出output/d9_feature_bounds/seed1_20261127，日志logs/d9_feature_bounds/seed1_20261127。此次本地直连GitHub SSH超时，改由既有服务器SSH转发完成Git推送，未改SSH配置或复制受控代码。


## 2026-11-27 用户授权四档分数约束的完整八阶段实验

新分支exp/d9-feature-fusion-bounds，基于20ccc71，独立本地tmp/d9_feature_bounds_20261127；用户要求开始执行多档约束、90%与全部TRAIN、完整8task Test，仍同批完整Val。保留旧代码与结果，新增feature_bound_fusion.py、d9_feature_bounds.py、统一配置与入口、6项新测试。此前未提交的解释文档已带入本分支，原工作树改动不动。

新结构aFull=1，aPerson/Face=A*tanh(W^T(phi-muTRAIN))，无历史64/16/20对数项、无额外共用bias；W=0等辅助分数初始化，初始softmax为57.6117/21.1942/21.1942%，缺Face逐人mask。A固定比较0.10/0.25/0.50/0.75，分别保证Full可靠Face范围55.1530–60.0333%、51.4209–63.5724%、45.1863–69.1438%、39.0991–74.2089%；全部保证Full权重最高，但后两档允许低于50%。A约束总辅助分数而非百分比或单步变化，不做随机初始化额外混杂。四档还会改变初始梯度尺度与相对正则作用，因此按相同名义优化预算的配置对照解释，不声称仅改变硬边界。

两套摘要输入（6维平均相似度、26维对应统计）×四档×两来源=16学习配置；每来源另报不学习的[1,0,0]初始读出及原生固定读出，共20行，原固定仅评价参照、从不参与初始化或拟合。每阶段用该阶段合法标签从零拟合W；同图基础分数共享、Face逐人mask，当前比例统一用于全部已见分类头。seed1、全批CPU float32 Adam300步、LR0.001、L2 0.001、weight_decay0、无scheduler、原图3折、100次同可用性跨图交换和Val锁定均值对照，不重复bootstrap。测试完整8阶段final/average直接比较原D Test33.1770/40.2083及Val44.0329/51.1335；同时比较同源固定与初始读出。

缓存只读复用../multi-lane-main-d9-summary-eight-20261127/output/d9_summary_eight/seed1_20261127/formal；所有旧Python依赖哈希、两来源config/roles和task0–7 checkpoint身份需完全匹配缓存生产协议。三路来源依次../multi-lane-main-d9-holdout-equal-updates/output/d9_equal_updates/seed1_20261119/formal和../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full；原EMOTIC数据/CLIP身份沿缓存封存记录，不执行新模型前向、不训练三路、不占GPU。90%来源另10%人物拟合，全TRAIN来源合法人物已被分支见过，该限制不因三折消失。

入口bash scripts/emotic/run_d9_feature_bounds.sh execute，按check→单测及真实缓存task0/7预检→formal。输出output/d9_feature_bounds/seed1_20261127，日志logs/d9_feature_bounds/seed1_20261127。两来源所有配置Val完成后，分别按Val八阶段平均优先、最终值次优先、声明顺序破同分选一个学习配置并封存，再全部Test；不按Test重新挑超参，不取消Val差的组。预检5步/2交换/每可用性组至多12原图，正式完整人群。预计预检后10–25分钟；静态AST/JSON/bash检查通过，Linux检查和运行待执行。主服务器154项未提交状态、test-only5项均保留。

## 2026-11-27 最新解释：Person/Face同等或随机起步，Full权重占主导

用户最新措辞明确“除了full”可以平均或随机初始化，且Full设1是希望它占主导。以此修订紧接此前的三路等权解释：三路分数都1只能得到1/3，不符合Full优先的目的；下面采用辅助两路同等起步的说明版本，不自动落实业务代码。原64/16/20的对数项不再用于新候选，既有实验不修改。

通俗说明版本：aFull=1；aPerson(I)=0.25*tanh(WPerson^T phi(I))，aFace同式。phi是现有第10层Summarized Patches统计及既定预处理后的每图向量，W是待学参数，不额外加入阶段共用b。辅助两路同等起步可用线性W=0实现，此时分数[1,0,0]，softmax自然得到57.6117/21.1942/21.1942%；这些比例是结构推导值，不是引用已知最佳固定比例。随机版本为开始时小随机初始化W、固定随机种子，而非每次推理随机抽比例。

0.25限制的是辅助两路softmax前分数的整个训练/推理输出范围±0.25，不是比例±25个百分点，也不是单次参数更新上限。该规则下Full可靠Face时权重范围51.4209%–63.5724%，两辅助分数始终低于1，所以保证Full权重最大且大于50%。只固定aFull=1而不约束辅助分数不能保证此结论；范围也不允许Full升到80%或90%，且不保证mAP提高。此为用户要求Full优先与可接受幅度限制形成的结构假设，不能宣传为完全无人工约束的比例学习。Face不可用仍逐人mask后归一化。

流程仍是冻结三路→每图特征→学习W输出辅助分数→与Full1做softmax→加权原分类logits→当前合法TRAIN真实标签BCE更新W。每张图得到自己的比例；同图人物共享基础分数、Face遮蔽可使最终人物权重不同；当前阶段比例广播全部已见类。原分类输出只用于被融合和计算监督，不进入特征到分数的输入。90%分支仍用另外10%融合TRAIN，全TRAIN来源仍用全部当期合法TRAIN，Val/Test不拟合。本轮仅解释并更新现有说明与三个上下文文件，未改模型、未运行新实验、未提交推送。

## 2026-11-27 新候选初始化约束：等权或随机，不使用已知固定比例

用户明确新候选可以等权或随机初始化，不允许从已经知道效果的固定比例初始化；允许0.25调整幅度限制。本条覆盖此前新候选以64/16/20为起点的建议，既有实验结果不修改。Full softmax前分数1仍遵守老师要求。当前请求仅为通俗解释，未授权实现/运行新候选。

用于解释的首选版本只训练特征到Person/Face分数的线性矩阵W，不额外加入阶段共用b。三路可用时等权起步：aFull=1，aPerson=1+dPerson(I)，aFace=1+dFace(I)，d_v=0.25*tanh([W^T phi(I)]_v)；phi表示现有第10层摘要统计按原方案预处理后的输入，含TRAIN中心化时将其视为预处理的一部分。等权通过W=0初始化实现，W之后参与学习；随机版本使用小随机W，由每图特征决定初始小偏移，而非每次推理随机抽取比例。辅助分数里的1使softmax初始等权，并非原固定比例的对数项；不再使用1+log(0.16/0.64)、1+log(0.20/0.64)。

0.25沿用之前的总分数调整界，并非比例±25个百分点，也不是每次更新最多0.25。由此三路可用时Full约28.0265%–39.0991%，不能达到64%或88%；等权起步再加此界，会持续限制在等权附近，必须与仅初始化等权而后自由变化区分。用户尚未对这个范围的后果作新选择，不自动扩大范围或改成逐步累加。缺可靠Face时只对Full/Person归一化，初始化50/50/0。

比例模块仍由当前合法TRAIN真实标签经最终融合logits的BCE监督；输入只用特征，冻结三路，当前阶段一个共享函数对各图输出比例，同图人物共享基础分数并逐人Face遮蔽。本轮仅解释并记录新约束，没有改模型、没有运行新实验、没有提交推送。

## 2026-11-27 两种比例计算改法的公式澄清（仅解释，未执行）

用户要求沿MULTI-LANE术语解释b=0与整体tanh约束，不再起额外实验名字。核对原论文式(3)/(5)：g为Frozen Forward的patch/CLS特征，s为Patch Selectors，bar(g)为Summarized Patches，当前任务Y^t的真实标签BCE为监督。三路融合是本项目扩展，不属于论文原式；新增v分支下标及a/融合比例符号必须明确说明来源。

两种改法保持第10层摘要统计phi（6维平均相似度或26维对应统计）、原三路logits、当前合法TRAIN人群及按图平均BCE。phi由所有已见Task Forward和完整无标签人物名册统计得到；拟合只用当前合法人物的当前类标签，三分支及摘要冻结。u_v(I)=[W^T(phi(I)-mu_TRAIN)]_v为无额外bias的线性特征分数，b_v是当前阶段全图共用的两个可学习常数；它与固定TRAIN特征均值mu含义不同。

当前已跑完的方法是a_v=a_v0+b_v+0.25*tanh(u_v)；拟议第一种固定b=0、只学W，a_v=a_v0+0.25*tanh(u_v)；第二种同时学W/b，a_v=a_v0+0.25*tanh(b_v+u_v)。a_F=1、a_v0=1+log(w_v0/w_F0)，w0=64/16/20，Face逐人mask；两种均是每张原图计算比例，同图共享基础分数，每阶段广播全部已见类别。缓存复用指重新从零拟合W/b，不能把事后将旧b置零的结果当正式新训练。

两种改法都使辅助分数总偏移处于±0.25；可靠Face时Full范围58.0631%–69.5374%，缺Face时75.6999%–83.7030%。界来自softmax分母，并不保证mAP不降。b=0只去掉显式共用常数：phi=mu时回到原比例，但非线性使整个数据集平均比例不必等于64/16/20。当前90%第8阶段Full已约88%，新范围也会限制这种曾带来部分Test收益的上升，不能把约束说成只排除坏解。

监督信号为真实标签与融合sigmoid输出之差；单人单类对辅助分数导数为(yhat-y)*fusion_weight_v*(z_v-z_fused)，随后经tanh和特征回传W，第二种也回传b。原分类logits仅在被加权值和损失梯度中出现，不输入比例预测函数。0.25*tanh内的b在初始化处导数0.25，旧b导数1；同样300步/同名义学习率不等于完全相同的有效优化速度。b过大亦可能使tanh饱和、削弱逐图变化，需后续检查而不能先承诺更好。

90%来源用另10%原图中的合法人物拟合，全部TRAIN来源拟合分支已见人物。仅融合层三折无法消除三路已见偏差；若要覆盖所有TRAIN并得到对应分支未见预测，应按原图全局分折，跨完整增量轨迹将该折排除于三路训练，再为该折提取特征/原logits。三折需要三套三路训练轨迹，且要检验汇合预测向最终全TRAIN分支的迁移，不是此次可直接复用缓存的小改动。

本轮只补充现有实验说明及三个上下文文档；未修改模型、未新增实验分支、未训练或提交推送。原论文核验：https://arxiv.org/html/2405.15633v1#S3.SS3 。

## 2026-11-27 10:46:58 八组完整八阶段完成并复算

用户要求的两来源×四方法全部完成task0–7的完整Val/Test；每阶段使用当前阶段TRAIN拟合的一套图像比例统一广播所有已见分类头，stage7评价26类，final=stage7 mAP、average=八阶段mAP算术均值。执行HEAD18fdb4677a5c82dd00365f32a0a9f8949abfafee，正式从10:19:39至10:46:58，1638.59秒（27分19秒），exit0；真实预检293.21秒，15项Linux测试通过。前一目录创建失败已修复且保留日志，未进入特征提取或训练。

| 来源 | 方法 | Val最终 | Val阶段平均 | Test最终 | Test阶段平均 | Test双目标达到 |
|---|---|---:|---:|---:|---:|---|
| 原D参照 | 原固定比例 | 44.0329 | 51.1335 | 33.1770 | 40.2083 | 参照 |
| 90%来源 | 原固定比例 | 43.7028 | 51.2535 | 32.7557 | 39.9983 | 否 |
| 90%来源 | 共用比例 | 43.7026 | 51.1434 | 33.0559 | 40.0739 | 否 |
| 90%来源 | 摘要平均相似度 | 43.7108 | 51.1432 | 33.0575 | 40.0764 | 否 |
| 90%来源 | 摘要对应情况 | 43.7267 | 51.1447 | 33.0505 | 40.0635 | 否 |
| 全部TRAIN来源 | 原固定比例 | 43.6272 | 51.1094 | 33.2019 | 40.2847 | 是 |
| 全部TRAIN来源 | 共用比例 | 40.4053 | 47.7527 | 30.7113 | 37.9048 | 否 |
| 全部TRAIN来源 | 摘要平均相似度 | 40.3833 | 47.7233 | 30.6780 | 37.8809 | 否 |
| 全部TRAIN来源 | 摘要对应情况 | 40.3733 | 47.7094 | 30.6453 | 37.8684 | 否 |

六个学习比例组均未达到原D Test双目标。学习组中90%平均相似度数值最高，33.057474/40.076376，相对原目标差−0.119526/−0.131924；相对同源固定却为+0.301793/+0.078055。这修正上一轮三个当前头均值的外推：90%完整Test有小幅改善，不能写成其完整Test也整体下降。其Val相对同源固定最终+0.007980、平均−0.110310，两个split未同时改善。全TRAIN固定达到Test33.201891/40.284720，但属于已有分支的固定读出，不是学出逐图比例的成功。

90%平均相似度相对共用比例仅增加Test最终0.001551、平均0.002494；对应情况相对共用比例反而−0.005440/−0.010378。90%三个学习组Test均6/8阶段高于同源固定，task0、task6低；对应组Val4/8阶段高。全TRAIN三个学习组两个split均8/8阶段低于同源固定；对应组Test最终/平均相对同源固定−2.556592/−2.416363。已有三任务失败归因仍支持全TRAIN平均比例偏移问题，但不能用当期类mAP直接替代完整轨迹结论。

第8阶段Test可靠Face人物的对应组平均Full/Person/Face，90%为88.0451/6.5812/5.3737%，全TRAIN为18.8825/36.8202/44.2973%；共用比例分别88.3230/6.2550/5.4220%与18.6871/38.4905/42.8224%。说明相似度方法的主要变化仍接近同一来源共用比例。四个动态来源×方法的Test本图相对100次同可用性跨图交换，最终和阶段平均均为负；对应组90%最终/平均−0.005485/−0.008606，全TRAIN−0.016945/−0.008534。本批未重复bootstrap，不把这些微小差值宣称显著。

独立复算验证307份运行Python文件、48份特征、32份完整预测、128组方法×阶段×split预测及逐类AP、16组来源人群配对、两来源Val封存链均通过；固定精确重放各自历史八阶段分数。两来源task0/3/6的拟合参数、三折和输入provenance与旧pilot逐项相等。正式评分使用原八阶段2CPU线程和原生固定logits保持近同分排序；旧pilot的当前头末位数字不作为新完整轨迹基准。

233份产物已自动同步主本地logs/output，用户无需另传。归档logs/d9_summary_eight/seed1_20261127/complete_results_20261127.tar.gz，SHA256=c3eeaf4789b2d0e6c369e2c0cbf536cf12c8ac970bc9d79d10a858cd1cf28e7c。汇总output/d9_summary_eight/seed1_20261127/formal/comparison.json；独立复算audit_results_20261127.json，SHA256=9416e6013d52fe650d5f83baebe70911f9ac8a872ed859e3490923aa48d1f286；复算脚本recompute_audit_20261127.py存同目录，要求在记录的Linux运行版本执行。逐阶段结果与原比例、组均值、交换对照均保存。

当前请求已完成；没有新增偏置约束/patch方案训练，不合并main。后续建议先区分共用比例带来的收益与逐图增量，再考虑完整patch读出；全TRAIN已见图偏差及不受限共用bias仍待解决。本次结果文档会在实验分支提交推送，运行服务器保持18fdb46以保留记录版本，文档提交不改变这次实验代码。

## 2026-11-27 10:19:39 完整八阶段正式计算启动

运行HEAD18fdb4677a5c82dd00365f32a0a9f8949abfafee，两端branch/HEAD/upstream一致，独立服务器工作树干净。修复输出目录遗漏后，15项Linux单测再次全过，真实task0/7两来源TRAIN→Val封存→Test预检完整通过，正式formal于北京时间10:19:39启动；GPU0、tmux ml_d9_summary_eight_20261127。未因上一轮失败取消任何方法，未改变原bias/特征/loss。预计10:45–11:05完成，待实际吞吐修正。结果待完整8阶段核对，暂不报告预检值为效果。

## 2026-11-27 10:14 八阶段入口验证进度

新增3项八阶段测试和原12项summary回归共15项Linux测试全部通过；包括26类完整输出、当前阶段比例统一广播全部已见头、拒绝三任务/当前类汇总、Val/Test封存防篡改。原实现与分支已Git-only同步至独立服务器工作树multi-lane-main-d9-summary-eight-20261127。首次preflight在任何提取/拟合前因新阶段输出目录未建立而退出；已补充mkdir，失败日志保留，不存在被污染的模型/评分产物。此为运行入口修复，不改变数据或方法。继续提交修复并重跑真实预检，正式计算尚未开始。

## 2026-11-27 用户授权八组完整八阶段评价

用户明确要求将刚完成的两来源×四方法扩展到全部8task，并与原D Test33.1770/40.2083比较；覆盖此前pilot未通过则不自动扩展的限制。本次仍为原四种方法，不加入此前建议的bias约束、完整patch或新loss。新实验分支exp/d9-summary-fusion-eight，本地tmp/d9_summary_eight_20261127，基于b91cab7并带入上轮结果分析文档。

每阶段从原初始化用当期合法TRAIN拟合一个图级比例模块，当前阶段同一比例广播全部已见分类头；不拼接各历史任务单独学习的比例。训练只监督当前类，不用旧类/未来类标签。Full分数固定1、共用bias无界、图像项0.25*tanh、缺脸逐人mask均保持。冻结三路，不重新训练分支。保留90%分支/10%融合与全TRAIN已见图两来源，seed1、全批Adam300步、b LR0.01/W LR0.001、W L2 0.001、无scheduler、原图三折；GPU提取batch64/workers2。

原数据../multi-lane-main/datasets/EMOTIC；原CLIP ../CODE_DDP/pretrained/clip/ViT-B-16.pt；两来源依次../multi-lane-main-d9-holdout-equal-updates/output/d9_equal_updates/seed1_20261119/formal和../multi-lane-main-d9-sample-fusion-20261118/output/d9_sample_fusion/seed1_20261118/sample_full，均核实compact_checkpoints/task0–7.pth与完整Val/Test原生档存在。旧task0/3/6特征和全TRAIN原生预测按来源及文件SHA重验复用，缺失阶段真实前向提取。

两来源全部Val完成封存后才进行Test；每阶段评价全部已见类，最后一阶段26类。复用原summarize_tasks口径：final_mAP=stage7 mAP，average_mAP=8阶段mAP算术均值。八组全部报告Val/Test，不按pilot或本轮Val失败取消Test。保留组均值与100交换；本次主评价不重复1000bootstrap，也不把bootstrap配置字段误作已运行声明。新增检查拒绝把不足8阶段或仅当前类评分标为完整成绩，使用原生固定logits保留数值排序并逐值重放同源历史指标。

原D用户参照Val44.0329/51.1335、Test33.1770/40.2083；同源90%固定43.7028328924/51.2535339612、32.7556807662/39.9983204999；同源全TRAIN固定43.6271956403/51.1094414448、33.2018910224/40.2847201172。后两者不能改名为原D。主结果同时计算对原D与同源固定的差值和双指标是否达到。

入口bash scripts/emotic/run_d9_summary_eight.sh execute，依次check→单测/真实task0/7 preflight→formal；输出output/d9_summary_eight/seed1_20261127，日志logs/d9_summary_eight/seed1_20261127。准备使用空闲GPU0，其他GPU已有任务，不触碰。远程主工作树154项未提交状态、test-only5项状态均保留；新独立工作树仅Git同步。代码静态解析/JSON/bash检查通过，尚待Linux单测和真实预检；初估正式计算30–60分钟，以实测修正。当前尚无完整八组结果。

## 2026-11-27 八组诊断完成及结构复核：未支持逐图相似度融合

正式运行HEAD71731c3，服务器实验工作树干净，exit_code=0。2026-11-26北京时间18:25:06完成，正式部分3663.33秒（61分03秒），早于此前18:50–19:30估计。两来源task0/3/6独立拟合、Val封存后Test及各1000次bootstrap完整完成，每份bootstrap1000有效/0缺支持。不是完整八阶段成绩，不能据三任务均值判断原D Test33.1770/40.2083是否达标。

| 方法 | 90%来源 Val | 90%来源 Test | 全TRAIN来源 Val | 全TRAIN来源 Test |
|---|---:|---:|---:|---:|
| 原固定比例 | 53.6222 | 46.3747 | 53.7065 | 47.2294 |
| 当前任务共用比例 | 52.8730 | 46.0056 | 49.0891 | 42.8727 |
| 摘要平均相似度 | 52.8593 | 46.0012 | 49.0425 | 42.8295 |
| 摘要对应情况 | 52.8364 | 45.9771 | 49.0020 | 42.8219 |

四个动态来源×方法组合均未通过预定Val规则。全TRAIN固定底座Test比90%固定高0.8547，但学习读出恶化：对应情况相对同源固定Val/Test分别−4.7044/−4.4075；90%为−0.7859/−0.3975。90% task3稳定小幅改善，主要来自共用比例；task6是主要损失点，不能把结果概括为所有任务都失败。

结构核查：aFull=1只固定softmax参考分数，不固定Full份额。aAux=1+log(wAux0/wFull0)+bAux+0.25*tanh(Wx)，b无约束；0.25只限制图像项。全TRAIN对应组Test可靠Face时Full约16–17%，无Face时Full约26–30%，并未保住64%/80%。这说明当前共用偏置可以绕过“小幅调整”的保护，不是Face掩码错误。单人、多人与有/无Face组都下降，不能只怪同图人物汇总。

读取拟合参数、不重新训练的事后拆解：全TRAIN对应组原Val/Test49.0020/42.8219，去掉动态项保留自身b为49.1122/42.9151；保留动态项、把b置零恢复原中心为53.6170/47.2030，接近固定53.7065/47.2294。90%相应原52.8364/45.9771、去动态52.8368/45.9856、去b53.6085/46.3827。这些仅用于归因，不能作为新拟合方法或按Test选出的正式成绩。

全TRAIN三折只对比例模块隔离，分支仍见过所有这些训练图。task6共用比例TRAIN/折外mAP97.3106/97.3051，Val/Test22.8891/21.3816；不能把该折外分数解释为分支未见图上的泛化。task0在同一TRAIN人群内Full/Person AP63.10/82.21，到同一Val人群则61.15/52.18，辅助相对优势反转。在原固定比例处，全TRAIN三任务的辅助分数BCE梯度TRAIN为负（鼓励加份额），Val/Test为正（应减份额）。支持训练曝光/人群差异导致优化方向不泛化；无法仅凭本批量化曝光、标签构成与图像域各自因果份额。

90% task6仅47图62监督人物，全体至少一项当前类为正，Val228/2397（9.5%）、Test391/5367（7.3%）符合该条件；共用比例TRAIN BCE0.5203→0.4969，但折外BCE0.5788，折外mAP72.7881→68.7762。三折Person偏置−0.714/1.970/0.554，样本敏感性强。输入完整名册68人不等于68人都接受标签监督。即使看当前阳性子人群，也不能解释全部退化；全TRAINtask0无该类全阴性人群差异仍下降。

相似度的逐图证据不足：对应组本人−100次同可用性跨图交换，90% Val/Test−0.01594/−0.03082；全TRAIN+0.01313/+0.01414。全TRAIN该差值bootstrap95%区间Val[-0.06459,0.08480]、Test[-0.02094,0.05043]跨零。对应组可靠Face权重跨图标准差约0.06–1.42个百分点；动态tanh在|tanh|>0.95定义下饱和率0。不能据此说相似度毫无信息、或简单归咎于0.25饱和；只能说本次压缩统计/线性读取/训练人口未证实增量作用。余弦全对全→六统计→已见头平均→图内人物汇总丢失内容身份和目标位置；需要后续独立特征读出比较，而非直接扩大容量。

下一步建议而非新运行：先固定b=0或对b+图像项整体限幅，以缓存上的相同输入做配对复验，隔离原中心漂移；整体分数偏移±0.25时可靠Face组Full范围约58.06%–69.54%，只是结构范围，不保证mAP。保留90%未见分支融合池为主诊断、全TRAIN曝光组为对照；如要所有TRAIN且分支未见预测，需要独立分支层cross-fitting，不能只给融合层换折。先锁定中心/数据后，再比较CLS、CLS+空间patch、CLS条件patch汇总；保持最终原logit融合与真实标签BCE，不读取分类输出决定比例。先前同图补阴性及排序均失败，task6只补过6人，不能机械重复，也不能认为已经修复总体分布。

本轮无训练/新拟合/超参搜索/业务修改/提交推送。正式82份产物已同步主本地logs/output，归档SHA256=310f17eb5ed585c461022ee2df3de894273c4f7b92784208b43e42ba04d12a82。核验305份运行Python哈希、18份特征、12份Val/Test预测档、6份三折档、48组预测/逐类AP重放，以及6组两来源人群配对和封存链。机器诊断output/d9_summary_fusion/seed1_20261126/diagnostics_20261127.json，SHA256=3ce3eca455561ba6a19b9584e984be40bf6105f985d94b92693416d3ebaab8ab；复算脚本保存在同目录recompute_diagnostics_20261127.py。现有实验说明追加完整分析。

## 2026-11-26 17:24 八组正式诊断已启动

运行版本71731c3f460ba30ed8d9d3d1c71608a1daed5cbb，分支exp/d9-summary-fusion-coverage；Git-only同步至独立服务器worktree /mnt/haoyuan/workspace/multi-lane-main-d9-summary-fusion-20261126，两端branch/HEAD/upstream核对一致。服务器主工作树有154项状态记录、test-only有5项，均未触碰；两个来源工作树干净。使用GPU0，tmux ml_d9_summary_20261126。

新增12项单测、37项相关回归全部通过。真实preflight覆盖两来源task0/6、TRAIN→Val封存→Test流程，耗时259.22秒，于17:24:01完成；所有摘要捕获开关及原生首批分支logits逐值重放一致，固定读出与两来源评价人物/标签/Face配对通过。正式pilot于17:24:03自动启动，首次正式90% task0提取496图/678完整名册人物约5.7秒；当前未完成正式效果比较，不将smoke指标作为收益证据。

配置保持原声明的两来源四方法、task0/3/6独立当前头诊断、全批Adam300步、三折、100交换/1000bootstrap及Val封存后Test，未扩展八任务。基于GPU实测及合成AP计算速度，整批完成初估北京时间18:50–19:30；CPU bootstrap约50–60分钟为主要耗时，实际负载/异常会改变估计，不作完成保证。

预检包已同步主本地logs/output；包logs/d9_summary_fusion/seed1_20261126/preflight_complete.tar.gz两端SHA256=508a452caf059c3bc4bb3f8c032f8ccc6f6a6f6ba30b3d0077767d00d3242730。启动回执logs/d9_summary_fusion/seed1_20261126/launch_receipt.json；运行状态在远程output/d9_summary_fusion/seed1_20261126/run_state.json，正式结果在pilot/。本轮后续文档提交不拉取到正在运行的服务器工作树，运行HEAD仍为71731c3。

后续待完成：核验pilot/complete.json及两来源Val/Test、bootstrap/decision，按Git-only保留代码版本、只同步日志与结果回本地分析。实验尚在运行，原D双目标是否达到不能由本批三个当前头指标直接判定。

## 2026-11-26 用户授权执行八组对照

用户明确“开始执行，并且估算完成时间”。本次授权涵盖当前实验分支提交推送、Git-only同步独立Linux工作树、单测/真实preflight及通过后的task0/3/6八组pilot；不扩展八任务。执行配置沿用d9_summary_fusion_20261126.json：两来源各四组、seed1、CPU全批Adam300步、b LR0.01/W LR0.001、幅度0.25/L2 0.001、三折、100交换/1000bootstrap、Val封存后Test。新增运行状态与提取计时输出，execute入口顺序check→preflight→pilot，失败不继续。

17:16只读GPU0–7均空闲，计划使用GPU0；源/主/test-only原工作树保持不变。先在新独立Linux工作树验证，时间估计待真实吞吐确定。尚未记录任何新效果结果。

## 2026-11-26 新增全部TRAIN四组对照：已实现，未运行

用户授权“再增加四组同样配置全部train的对照实验，开始修改”。从干净626d812创建独立分支`exp/d9-summary-fusion-coverage`，本地工作树`tmp/d9_summary_fusion_20261126`；原工作树和其他会话代码保留。此条覆盖此前“当前四组尚未实现”的状态，不恢复已撤回的分类输出输入方案。

现为两种来源各四组：原固定比例、当前任务共用比例、Summarized Patches平均相似度、Summarized Patches对应情况。90%来源复用11,623图/补足13,950更新的冻结三路，另1,292图学习融合；新增来源复用已有sample_full冻结三路，全部当期合法TRAIN人物学习融合。全TRAIN人物已参与分支训练，不把三折解释为分支未见数据。不重训三路，不读取未来类标签。

新增第10层Summarize未平均摘要捕获接口，默认关闭；比例输入仅中间摘要统计与无标签人数/Face可用性，不含最终Task CLS、分类logits/概率/分差/分类熵或变相分类头。最后仍加权原logits。Full分数恒1，初始64/16/20，缺Face逐人80/20/0；同图共享基础分数，混合缺脸图归一化后可不同。平均相似度输入6维/14可训练参数，对应情况26维/54参数，共用比例2参数。

两来源共享同一配置：seed1、task0/3/6独立当前头诊断、按图等权当前标签BCE；b和W同时从零学习，b LR0.01、W LR0.001、全批Adam300步、0.25*tanh动态项、0.001*mean(W²)、无scheduler。动态组不再必须使用第二组学出的常量作中心。仅TRAIN均值中心化，按原图三折；Val/Test本图、分组基础分数均值、100次交换、1000次原图配对bootstrap；两来源Val决策封存后才评Test，不因Val失败取消Test。

统一入口scripts/emotic/d9_summary_run.py，配置scripts/emotic/configs/d9_summary_fusion_20261126.json，Linux launcher scripts/emotic/run_d9_summary_fusion.sh。输出output/d9_summary_fusion/seed1_20261126，日志logs/d9_summary_fusion/seed1_20261126。完整修改依据、公式及执行说明见独立工作树docs/d9_summary_fusion_coverage_20261126.md。pilot不会自动扩展八任务；三任务当前头均值不得冒充原D Val44.0329/51.1335、Test33.1770/40.2083的达标结果。

本地AST/JSON/bash语法、diff空白检查通过；新增12项PyTorch单测已写入，但本地缺PyTorch，遵守Linux运行约定，未执行单测/真实smoke/正式实验。服务器仅只读确认两来源目录、角色表及task0/3/6 checkpoint存在，90%为11623/1292、全TRAIN为12915 both；本地已有来源config结构/精度/seed匹配。没有Git提交、推送、服务器代码同步或新训练。

## 2026-11-22 补齐融合表格缺失对照

执行代码886467f已通过Git-only部署至远端独立工作树；50项测试、两条训练重放、任务诊断与图级真实smoke均通过，原分支及既有读出逐值重放。补表共21个方法×数据覆盖空项，正式批次即将启动；仍无新正式效果数字。

用户授权补齐所贴样本级融合表的缺失对照。仅采用原随机90%补足13,950更新版本；新建独立分支exp/d9-fill-fusion-tables、工作树tmp/d9_fill_fusion_tables。缺项分为同步训练重放、固定checkpoint读出和全TRAIN图级融合。GPU0空闲，其他GPU忙，按GPU提特征/CPU拟合分工，既有checkpoint只读。尚未启动正式批次，协议见新工作树docs/d9_fill_fusion_tables_20261122.md。

## 2026-11-21 双模糊强度与自然训练份额已完成

原 A 仍为正式参照 43.7811／51.3014、33.0601／40.1808。可靠组168与自然损失占一半的2×2均未通过Val双指标。clean_112 Test33.0716／40.1769，最终略升而阶段平均略低；全部沿用同一原TRAIN名册。见 docs/d9_blur_dose_20261121.md。

## 2026-11-21 同图全阴性人物融合对照已完成

保留原人群双模糊 BCE（A）43.7811／51.3014、33.0601／40.1808。C 43.6697／51.2105、33.0174／40.1478；D 43.7160／51.2029、33.0505／40.0915。研究使用原随机 90% 等步数三路，详见 docs/d9_same_image_neg_20261120.md。

## 2026-11-20 双模糊融合增加自然图排序的八阶段结果

同底座双模糊 BCE 保留 Val 43.7811／51.3014、Test 33.0601／40.1808。BCE 加自然图正负排序为 Val 43.7126／51.2201、Test 33.0541／40.1059。两人群都从等权拟合。详见 docs/d9_natural_rank_20261120.md。

## 2026-11-20 可靠 Face 人群清晰度八阶段正式结果

原随机 90% 等步数分支、无可靠 Face 沿用配对 A。可靠 Face 自然／仅身体模糊／仅人脸模糊三个候选均未通过 Val 双指标，继续以配对 A 的 Val 43.7811／51.3014、Test 33.0601／40.1808 作正式参照。详细条件与结果见 docs/d9_reliable_blur_20261120.md。

## 2026-11-20 等步数模型的自然图与清晰度配对消融

当前等步数90%底座上，自然图学 A 为 Val 43.6183／51.2480、Test 33.0091／40.1539；配对 A 为 Val 43.7811／51.3014、Test 33.0601／40.1808。两组均由当前任务的10%留出 TRAIN 学权重。 详见 docs/d9_matched_natural_a_20261120.md。

## 2026-11-20 Face 预算候选完成并锁定决定

八任务 Face 预算缓存验证结束。候选 A 的 Val 为 43.7438／51.2339，Test 为 33.1469／40.2898；相对当前正式 A 两项 Val 都低，未通过预定推进规则。保留等步数90%正式 A。 详见 docs/d9_face_budget_probe_20261120.md。

## 2026-11-19 90% 原图等步数训练

正式八任务已于上海时间 23:42 后在 GPU0 启动。历史 Full 单路 Test 由全量 32.6217／39.5756 降至普通 90% 的 31.7444／38.7912；新组将把步数对齐后再评估。

锁定历史 90/10 原图角色，逐任务补齐至全 TRAIN 的 13,950 次分支更新。在每个任务结束时用同一模型的留出 TRAIN 预测封存配对 A。以 Full 单路和同模型固定融合对比区分预算恢复与剩余差距。

## 2026-11-19 可靠组三路比例拆分已完成

同一90% Frozen9 分支，不可用Face人物用A，四种可靠组读出的Test最终／平均为：可靠固定32.3991／39.8185，只换Face份额32.4071／39.7560，只换非Face内Full/Person配比32.4630／39.8585，完整A 32.4292／39.7320。换到学习Face份额使可靠组Test八阶段全降。详见 docs/d9_reliable_parts_20261119.md。

## 2026-11-19 TRAIN 组间偏移的八阶段验证完成

seed1、同一90% Frozen9 和配对 A，每任务用自然留出 TRAIN 的跨组正负排序目标学1个偏移，仅加于 Face 不可用人物。加偏移 Val 42.6869/50.4951、Test 32.1736/39.5548；相对配对 A 分别为−0.5763/−0.4041、−0.2556/−0.1773。两个 split 的8阶段 mAP 与跨组排对率均比 A 低。组内原始名次与并列全量保持。详见 docs/d9_group_offset_20261119.md。

## 2026-11-19 分人群替换融合比例的全人群评估完成

seed1 同一90% Frozen9，四种读出在完整八阶段重新排序。固定、只改不可靠两路、只改可靠三路、完整配对 A 的 Test 最终／平均依次为32.4573/39.9684、32.3991/39.8185、32.3676/39.7821、32.4292/39.7320。只改两路在人群内部改善，却在全人群的两个 split 八个阶段全部下降；只改三路的 Val 八阶段提升，Test 七阶段下降。详见 docs/d9_face_group_swap_20261119.md。

## 2026-11-19 清晰度配对平均融合的完整八阶段对照

同一90% Frozen9 三路八阶段，seed1，固定比例 Val 43.1226/50.6976，Test 32.4573/39.9684；自然 A 为43.2230/50.8632，32.3818/39.7271；清晰度配对 A 为43.2632/50.8992，32.4292/39.7320。训练来源及预算相同。配对 A 的 Test 较自然 A +0.0474/+0.0049，较固定 −0.0281/−0.2363。详见 docs/d9_paired_a_eight_20261119.md。

## 2026-11-19 已见与留出 TRAIN 配对实验完成

同一90%模型在 task0/3/6 对比已见与留出 TRAIN 的平均融合比例。每侧558/995/62人，可靠性和Face训练资格完全匹配，整套情绪标签仅一对有一项差异。自然 Val/Test 三任务新类均值：固定 53.8039/45.6885，已见 A 46.9556/40.6856，留出 A 54.3532/45.9828。固定留出 A 的实际组均值，逐人 B 54.0914/46.0198、C 54.0905/45.9868。独立推理也未通过 Validation。详见 docs/d9_matched_source_20261119.md。

## 2026-11-19 同一人物辅助证据质量实验完成

受保护全 TRAIN、task0/3/6 上，配对监督 C 的自然 Val/Test 当前头均值为46.5744/40.2542；普通个人融合 B 为46.5958/40.0196，组平均 A 为47.1406/41.1317，固定为53.7065/47.2294。门槛未达到。保留从 TRAIN 学最终融合的目标。详见 docs/d9_paired_quality_20261119.md。

## 2026-11-19 Full 下界与辅助分配完成

受保护全 TRAIN 三路，task0/3/6 共11类。Full 至少占一半，组内统一 Val/Test 为51.9506/45.7513，按人分配51.4965/45.4650，原固定53.7065/47.2294。见 docs/d9_aux_budget_20261119.md。

## 2026-11-19 全 TRAIN 分支意见不一致诊断完成

受保护全 TRAIN 三路固定。task0/3/6 共11类，三任务当前头等权平均，固定 Val/Test 53.7065/47.2294，中间筛选 53.6346/47.1213。Sadness 候选 AUC 0.6645/0.6575，整类 AP 42.5557/50.9509，低于固定 42.9116/51.5164。见 docs/d9_disagreement_20261119.md。

## 2026-11-19 全 TRAIN Sadness 排名归因

全 TRAIN 已作为样本融合的主要参照。task6 Sadness 固定 Val/Test 42.9116/51.5164，C 29.0111/30.6320。只给正例换 C 为48.8566/54.8036，只给负例换 C 为21.0851/25.8652。90/10 配对复盘在同源固定基准上方向相同。

## 2026-11-19 中间特征可靠性监督三任务验证

借鉴 Multimodal Dynamics 的可靠性监督，在同一 90/10 分支上完成 task0/3/6。三任务当前头平均 mAP，BCE 为 Val 48.5432、Test 41.9727，加可靠性监督为 49.3673、42.9551。任务常量 A 为 54.3481、45.9449。诊断指向任务平均可信度与逐人分配的差距。

## 2026-11-19 CARAN 式四组八阶段完成

四组八阶段均完成。人物逐类 Val 37.9011/45.3997、Test 28.4186/36.4565，低于逐类常量42.6656/49.6060、32.3902/39.7067。人物逐类相对100次错配Test +0.3624/+0.3387，但低于组均值与同源固定。

## 2026-11-19 八任务任务平均融合已完成

A在每个任务合法留出TRAIN人物上从等权训练，90%分支配对固定 Val 43.1226/50.6976、Test 32.4573/39.9684，A 为43.2230/50.8632、32.3818/39.7271。Validation八阶段全升，Test八阶段全降。

## 2026-11-19 人物比例收缩诊断完成

seed1 90/10 的 task0/3/6，TRAIN 原图三折选 λ=0.19。当前头平均 mAP，混合 Val/Test 54.1821/45.6963，A 为54.3481/45.9449。只换交互消息的本人优势为 +0.0054/−0.0050。三路权重和各头 logits 固定，未通过人物选择条件。见 docs/d9_shrink_20261119.md。

## 2026-11-19 第10层人物融合诊断完成

seed1 的 90/10 三个任务 checkpoint 样本级诊断完成。Validation 锁定 A，三个当前头 Val/Test 平均 A 54.3481/45.9449，固定 53.8039/45.6885，C 48.7089/41.8067、D 48.6435/41.7567。仅交换消息时 Test 3/3 正，Val 1/3 正。详见 docs/d9_task10_probe_20261118.md。历史全TRAIN中间ASL完整结果为Val 41.1665/48.6544，Test 31.2879/38.5071。

## 2026-11-18 全 TRAIN 样本级 ASL

GPU0 于北京时间 17:58 启动第六组，全 TRAIN 的 Task10 Selectors 汇总 Frozen9 关联，ASL 学习人物融合比例，分支和 logits 入口停止融合梯度。独立运行版本 d84dde5，完整 TRAIN 与留出 TRAIN 现在各有一对同输入 ASL/BCE。协议见 docs/d9_sample_fusion_20261118.md。

## 2026-11-18 样本级融合与 ASL 对照

五个样本级融合读出已在 GPU0 的两条 TRAIN 轨迹上运行，执行版本 0589fbb。全 TRAIN 比较中间和末层 BCE，原图永久 90/10 比较相同两个 BCE 及中间 ASL。task0 全量为 5,353 人，划分组为 4,795 人训练分支、558 人训练比例。协议见 docs/d9_sample_fusion_20261118.md。

## 三动作价值诊断完成（seed1）

三动作诊断（真实标签按人物和已见任务头最小化BCE）：Val 44.9163/52.2547、Test 34.6227/41.6741。固定为43.6272/51.1094、33.2019/40.2847。同组统一最优动作各阶段均保持固定。 见 docs/d9_three_action_results_20261118.md。

## 2026-11-18 三动作只读价值诊断

对归档 logits 做真实标签下的三动作价值诊断，包含组内统一动作、Val锁定组动作和100次匹配置换。

## 2026-11-18 受保护第9层人物方向监督已在 GPU0 启动

同一条受保护轨迹同时产出固定、A融合BCE、B本人收益、C同群错配，以及等权起步的学习中心/学习中心加人物调整。每任务各300次门控更新。训练实现0a20098，后处理f101c5b。 结果批次 output/d9_direction/seed1_20261118/。

## 2026-11-18 第9层人物辅助收益监督

第9层跨视图关联增加同架构线性 A/B/C 对照，区别为融合 BCE、人物真实补充收益和匹配人群后错配收益。额外比较从等权起步的 TRAIN 中心及其真实人物调整。分支保护与 seed1 历史轨迹相同。 见 docs/d9_direction_protocol_20261118.md。

## 2026-11-17 三路受保护、三种门控同期学习已启动

完整当前任务 TRAIN 训练一套三路，四种读出共用同一次分支前向。固定读出与任务常量、第9层关联、第10层任务摘要并行比较。GPU0、seed1、8任务，训练实现 4869254。两任务小样本的分支状态及 Validation／Test 固定预测均已逐值重放。正式分数待八阶段评估。 结果批次 output/d9_protected_gates/seed1_20261117/。

## 2026-11-17 同轨迹四读出实验

比较固定、任务常量、D9 关联、Task10 摘要。全量 TRAIN 同期更新三路及三个互不影响的门控；严格核验保护组重放。 见 docs/d9_protected_gates_protocol_20261117.md。

## 2026-11-17 三视图固定比例保护对照在 GPU0 启动

独立分支 exp/d9-protected-fixed-20261117，训练代码 3166b13。复用原共同组批 fixed；唯一配置差异为 protect_branches=True。 结果 output/d9_protected_fixed/seed1_20261117/fixed。

## 2026-11-17 固定读出下保护三分支的对照

复用 20261116 fixed，新组共同组批、前向和固定读出相同，去除融合 BCE 对主参数和 Adapter 的梯度。 详见 docs/d9_protected_fusion_20261117.md。

## 2026-11-16 第9层中间关联预测最终 logits 比例，正式启动

三组共用同一完整 TRAIN 联合训练协议、同一融合 BCE、有效 batch64。fixed 固定；static 学每任务相对分数；person 从第9层两条与 Full 的关联预测目标人物权重。推理时加权三路原始 logits。正式训练代码 2f1e9c8，独立训练的历史 D9 作为外部参照。 分支 exp/d9-person-relation-logit-20261116，输出 output/d9_relation_logit/seed1_20261116/。

## 2026-11-16 第9层关联驱动最终融合比例

基于 674b647 开发固定、任务级、样本级三种共同训练读出。独立 Frozen9 强参照复用，三组从 CLIP 起步，完整 TRAIN 更新，8 阶段双 split 评价。 见 docs/d9_relation_logit_protocol_20261116.md。

## 2026-11-14 第15轮TRAIN交叉预测、融合目标与原图比例对照完成

GPU0/1、seed1、8任务：第15轮BCE相对固定在TRAIN折外迁移+0.2968，但同来源后期分支Val最终/均值−0.0276/−0.0914，按预注册规则走第30轮排序对照，15+15未启动。固定43.6798/51.7102、33.0210/40.2412；e15 BCE 43.6523/51.6188、33.0144/40.2070；e30 BCE 43.7016/51.7107、33.0079/40.1915；e30成对排序43.6738/51.6973、33.0366/40.2434。排序仍未达到原全TRAIN Test最终33.1770。 见docs/r1_early_fusion_results_20261114.md。

## 2026-11-14 提前学习融合与原图比例检验启动

新实验分支codex/r1-early-fusion-20261114，基于c957d66。GPU0/1先读八个epoch15状态，对同人群做按原图三折TRAIN检验、后期分支迁移与完整Val/Test。达到预定TRAIN/Val条件才执行单轨迹15+15，否则同源epoch30缓存上比较BCE与按类正负对排序。70/80/90初阶段分支比例审计逐类支持与同源融合样本量，不预设80%最优。详细配置见docs/r1_early_fusion_protocol_20261114.md。

## 2026-11-13 融合人群与控制恢复门禁通过，准备正式队列

43项测试通过；population真实smoke36次有效更新零跳步、8组双split前向完成。与旧holdout smoke18份分支模型/Adam/scheduler/scaler/RNG及8组输出逐值重放，原H/原融合一致；新增观察未改变θ轨迹。恢复smoke正在完成最后Test前向，正式尚未启动。

safe task3e13静态156batch AMP4096/32/FP32均有限，未重现动态e14故障；采用Person AMP32作为数值稳定复验候选，其他scaler字段/Adam/RNG保持，首个真实e14须156有效0skip。正式安全前缀已复制到output/r1_full_extend_recovery/seed1_20261113/recovered，旧源不修改。

TRAIN人口审计：t0–7原H=1031/817/160/1966/847/444/102/278；新增全阴性=0/774/1513/665/2034/2514/2893/2815。task6仅26新增人在当前图像，其余2867需历史图像；明确为融合专用历史TRAIN访问。新正式全程从头，fixed/current_positive/seen_population三个读出共用一条θ，仍无外部模型或比例导入。

准备使用launch_r1_population_recovery，仅GPU0，先控制恢复再population，各自三路并行，首组失败也继续第二独立组并记录失败。状态output/r1_population_recovery_batch/seed1_20261113/status.json。原强参照与旧产物保留，暂不扩Attention/门控/seed。

## 2026-11-13 全TRAIN控制恢复与融合人群对照开始实施

用户授权执行。新独立分支codex/r1-fusion-population-recovery-20261113基于a6a5140。GPU0空闲，其余卡有其他任务。先从full_extend task3e13无跳步完整状态做不更新的AMP/FP32梯度诊断，再决定独立输出恢复，禁止从有7次跳步的e14继续。

并行实现从头同轨迹融合人群对照：seed1/8任务/B64，80%TRAIN30轮→两套phi各BCE100步→全TRAIN5轮；原current_positive H vs seen_population H，后者补当前类全阴性已见TRAIN人物，禁止未来独占人物、Val/Test拟合。保留两个标量、等权、LR.02、原分支LR/损失/结构；历史TRAIN只作融合专用读取并公开成本，不称无回放。三个固定/学习读出共用同一θ，不导入旧实验头或比例。

先数据边界/参数封存/RNG/恢复测试与真实smoke，之后正式双split；当前尚未部署或启动新正式训练。新输出output/r1_fusion_population_train与output/r1_full_extend_recovery，logs对应。计划docs/r1_fusion_population_recovery_execution_20261113.md。原worktree、checkpoint和test-only保持。

## 2026-11-13 回填融合门禁通过，准备启动正式8任务

源码798fcd9完成预检：13项新契约测试＋2项实际runner恢复测试＋6项既有融合隔离测试共21项通过。smoke01_20261113两条件各2任务×3路×3轮×2batch，共72次有效分支更新零跳步，两个完整流程exit0。完整模型回填前/后Val/Test共16组前向通过；Adam阶段计数连续、phi封存、原图划分与Face筛样检查通过。初次单测仅因浮点LR末位严格等号失败，修复精度断言后通过，参数/Adam逐值要求未放宽。

正式seed1/8任务/GPU0将按holdout_return→full_extend依次，每条三路并行执行，自动双split评估；同一holdout分支轨迹比较fixed和learned，原强参照复用。output/r1_fusion_return_train/seed1_20261113，logs同目录。当前尚未有正式效果；不自动加入SAM或新Attention。历史calibration_scores在回填后属于已见诊断，唯一融合拟合源是回填前observations，协议和perbranch provenance已明确。

预检补记：修复仅浮点LR精度断言，保留参数与Adam严格重放；明确回填前observations是唯一融合拟合来源，回填后calibration_scores仅已见诊断。正式训练未启动。

## 2026-11-13 TRAIN临时分工→同轨迹回填开始实施

用户授权执行主候选，暂不加入辅助泛化正则。新独立分支codex/r1-fusion-return-train-20261113基于aa8dbd3；两条自行训练轨迹full_extend(全TRAIN30+5固定)、holdout_return(80%30→20%学两标量100step→全TRAIN5)，后者同期固定/学习读出。seed1/8任务/B64/GPU0，保留Frozen9与原损失/增强/Face筛样，恢复5轮保留Adam动量并将峰值LR降至0.1倍。日志/产物位于logs和output/r1_fusion_return_train/seed1_20261113。原强固定参照复用。计划每轨迹三路并行、两轨迹依次，完整Val/Test及task0/2/7回填前后归因自动完成。

当前实现与预检中，未启动正式训练。审计当前任务holdout及历史原图暴露；回填不等于原每图30轮，A/H曝光35/5单独记录。不导入其他训练来源，不更新Val/Test参数。详见docs/r1_fusion_return_train_execution_20261113.md。主树与远端受保护test-only未覆盖。

## 2026-11-12 单轨迹融合门禁通过，准备正式GPU0训练

实现提交c69961d（此前64e659f/2d81cc5/525f10c逐步修正预检）。20项回归通过。smoke03两任务×3轮×每轮2batch、36次分支有效更新、零跳步；完整checkpoint两split真实前向通过。新增融合只在同一当前TRAIN输出反传，Full/P task0人群5353全部使用，Face原筛样4082；task1 Full/P4394、Face3454，无永久留出。

补跑无额外观察控制，6条任务路径的模型/RNG逐值相同，18份epoch Adam/scheduler/scaler状态逐值相同，证明小规模下观察未改变分支训练轨迹。两融合日程预算/冻结、旧任务参数、可靠性mask、恢复状态单测均通过。训练完成前不宣称mAP提升。

预检保留失败日志：smoke01被原runner显式更新预算校验挡住（无更新）；smoke02因旧atomic_save禁止覆盖latest停止，改每轮不可覆盖完整恢复文件＋latest.json索引；smoke03训练完成后布尔mask被输入搬运转float导致评估拒绝，修复为bool后只补真实前向与控制，retry_exit=0，不重训、不改smoke模型。准备启动正式seed1完整8任务GPU0，根output/r1_single_trajectory_fusion/seed1_20261112，C0/C1/C2同期三个预定义读出，共用一次本轮全TRAIN三路轨迹，不使用跨实验参数。

## 2026-11-12 单一训练轨迹融合开始实施

用户授权执行C0固定、C1持续学习、C2中期冻结方案。独立分支codex/r1-single-trajectory-fusion-20261112，基于2d0202a；主树及服务器test-only未修改。新增single_trajectory_fusion模块和run_r1_single_trajectory_fusion入口，不修改原runner的训练损失或优化循环，通过其现有epoch保存钩子同步三路。

三路从CLIP起点按原全TRAIN配方自行训练；同一轮当前输出训练两个独立融合日程，停止梯度保证三组共享的分支轨迹相同。因此只训练一次三路、同期保留三个预定义读出，节省重复训练；不是跨实验组装。每轮保存三路模型/Adam/scheduler/scaler/RNG与融合参数/Adam的完整checkpoint，任务末封存。C1第6–30轮每轮4次，C2第6–15轮每轮10次；两组均100次/任务，FP32 BCE/Adam .02、等权初始化。30轮/64/seed1/8任务、主LR .0125、Adapter/交互LR .0004、scale .1、P/F AMP4096、训练72线程保留；观察前向2线程且恢复RNG/模式。

GPU0，output/r1_single_trajectory_fusion/seed1_20261112；logs/r1_single_trajectory_fusion/seed1_20261112。先远程单测、两任务三轮每轮2batch smoke及无观测控制的模型/优化器/RNG逐值对照；通过后正式全TRAIN8任务、Val/Test完整模型前向。当前代码编写中，尚未通过远程检查或启动正式训练。未合并main，无已有checkpoint改动。

## 2026-11-11 TRAIN-only第一轮完成，准备80/20对照

首轮eaae912八任务仅TRAIN反传已完成：fixed Val44.0329/51.1335、Test33.1770/40.2083；equal42.7440/49.8807、32.0237/39.1104；TRAIN Smooth-AP40.5209/47.5329、29.9943/36.9996。八任务TRAIN目标与真实AP均改善，模型16参数、16份固定逐值重放、Val/Test参数变化0、源SHA不变。17回归通过；首次smoke TF32图像协议不一致已修正，smoke02六路图像重放及融合均逐值一致。

按已授权计划新分支codex/r1-train-holdout-fusion-20261111，实现预先原图80%分支训练/20%融合训练、匹配已见人物Smooth-AP/留出BCE/留出Smooth-AP及固定和等权。Full/P/F从头训练，原配方不加载实验参数；GPU0先门禁后按显存尽量三路并行、自动8任务Val/Test。执行协议docs/r1_train_holdout_fusion_execution_20261111.md，当前待远程检查与smoke。

## 2026-11-11 TRAIN-only 融合第一轮实现

用户要求执行docs/train_only_learnable_fusion_plan_20261111.md。新分支codex/r1-train-only-fusion-20261111实现任务私有两参数nn.Module，等权初始化，原Frozen9 checkpoint/TRAIN缓存上FP32 Adam .02/300步/温度.15，逐任务冻结。Val/Test只评估不拟合，无完整Val重估。先回归与真实smoke再GPU0跑完整8任务；80/20重训尚未启动。执行协议docs/r1_train_only_fusion_execution_20261111.md。

## 2026-11-10 Frozen9 Smooth-AP 温度消融结果

EMOTIC seed1 八阶段完成。顺序为 Val 最终/阶段平均与 Test 最终/阶段平均。固定 44.0329/51.1335、33.1770/40.2083；有界 BCE 44.1213/51.1973、33.2188/40.2374；task0 硬 AP 44.1214/51.1746、33.2557/40.2250；固定温度 .5 43.8223/50.9267、33.0468/40.0585；固定温度 .15 44.1414/51.1875、33.2560/40.2352；退火 44.1413/51.1874、33.2592/40.2354。

低温与退火均在 2/3 Val 折双指标超过原固定，Test 6/8 阶段提高。两组锁定比例接近：固定低温 a=.826923、b=.134354，退火 a=.826689、b=.134407。task0 拟合集真实 mAP 从原平滑 60.3081 提高到两组约 60.811，接近硬 AP 网格 60.8275。退火比固定低温 Test 仅约 +.003/+.0002，主要证据支持降低终点温度。现有结果仅一个 seed。

## 2026-11-10 Frozen9 Smooth-AP 温度消融

基于 `28abd6a` 建立实验分支。保持首任务校准后全任务复用，复用 EMOTIC Frozen9 seed1 三视图归档 logits。Smooth-AP 对照固定 0.5、固定 0.15、100/150/50 步线性退火，等权起点、FP32 Adam 0.02 和 300 步一致，GPU0 执行。原固定、10% 有界和首任务硬 AP 保留同口径对照。

## 2026-11-10 Frozen9 两参数共享融合结果

EMOTIC Frozen9 seed1 八阶段完成。顺序为 Val 最终/阶段均值、Test 最终/阶段均值：固定 44.0329/51.1335、33.1770/40.2083；10% 有界 44.1213/51.1973、33.2188/40.2374；task0 冻结 Smooth-AP 43.8223/50.9267、33.0468/40.0585；task0 冻结硬 AP 44.1214/51.1746、33.2557/40.2250；前缀 Smooth-AP 43.7818/50.8680、33.0257/40.0441；前缀硬 AP 44.0774/51.1238、33.2493/40.2287。

task0 硬 AP 无 R1 比例锚点，完整 Val 锁定 a=.825、b=.125，Full/Person/Face 可靠组 .721875/.153125/.125，不可靠组 .825/.175/0。Val 两项 +.0885/+.0411，Test +.0787/+.0167，2/3 Val 折两项正差，Test 6/8 阶段提高。前缀硬 AP 同样通过原配对折判据，但合并 OOF 阶段均值 −.0097。两组 Smooth-AP 在 Test 八阶段均低于固定，32 次平滑拟合目标均下降。

## 2026-11-10 Frozen9 两参数共享融合

基于 `aec955f` 新建 `exp/r1-frozen9-shared-fusion-20261110`。Full/Person 共用相对份额，另学可靠 Face 份额。四组为 task0 拟合后冻结、截至当前任务汇总，两种时序分别用 Smooth-AP 和硬 AP。后者只给新引入类别估计比例，旧类块锁定。三路输出保持冻结，原比例与 10% 有界 BCE 作对照。

## 2026-11-10 Frozen9 无锚点反向传播结果

完成 EMOTIC Frozen9 seed1 八阶段。下列顺序为 Val 最终/阶段均值和 Test 最终/阶段均值：固定 44.0329/51.1335、33.1770/40.2083；任务 BCE 43.6758/50.7040、32.8344/39.8600；样本 BCE 43.3889/50.7360、32.8404/39.8795；任务 Smooth-AP 43.7706/50.9998、32.7861/39.7325；样本 Smooth-AP 43.5073/50.7074、32.7480/39.6634。10% 有界 BCE 44.1213/51.1973、33.2188/40.2374，仍是唯一通过原三折双指标规则的方案。

各新组的 32 次拟合都有非零初始梯度和目标下降。任务级 Smooth-AP 优于任务级 BCE 的 Val 两项，Test 两项反向。样本 Smooth-AP 优于自身组均值对照，但低于任务 Smooth-AP；样本 BCE 不及自身组均值对照。任务 BCE 校准目标比原 SLSQP 平均高 0.00438，300 步 softmax 拟合无需解释为精确求解同一最优值。

## 2026-11-10 Frozen9 无锚点反向传播融合

基于 `fbb144b` 新建 `exp/r1-frozen9-fusion-backprop-20261110`。冻结 EMOTIC seed1 的八阶段 Frozen9 三视图输出，对比任务常量与逐人物线性权重，各用 BCE 与 Smooth-AP。Face 可靠时三路 softmax，否则仅 Full/Person 两路。等权初始化，样本门控只读取当前任务可用 logits 的幅度与分歧，旧类沿用各自任务参数。

沿用按原图三折与完整 Validation 拟合后锁定再评 Test。FP32 Adam，LR 0.02，300 步，排序温度 0.5，样本斜率 L2 0.001。保持整校准群体共同排序，按 128 个正例分块反传。重放固定、无锚点 BCE、10% 有界 BCE、直接 AP；动态组另测拟合人群均值权重。

## 2026-11-08 第9层辅助视图证据边

以seed1原Frozen9双接收为D组。新增Full-only证据mask，保留所有参数和证据槽位。先做原checkpoint完整八阶段Val/Test四组屏蔽归因，再训练Full-only Person/Face两条同预算路径，形成A仅Full、B加Person→Face、C加Face→Person、D双边的四组真实前向。GPU0/1，原30轮/B64/固定AMP4096/5%cap和固定logits融合。详情docs/r1_frozen9_edges_20261108.md。

51项回归通过，入口初始化改为允许已有测试日志父目录，输出目录仅允许全新或空目录，已有实验产物仍受保护。

## 2026-11-07 非对称真实前向与配对控制

用户授权四seed的Person10/Face9真实八阶段Val/Test、双9/双10/非对称task0/2/7 ON/OFF及同seed原R1/Face-only Pool。新增批次级三分路推理及调度入口。旧Full/P9/P10/F9/F10源checkpoint和预测保留并SHA记录，ON逐值重放。新增12条原生P/F/Pool F控制、复用同seed Full，保留原30轮/B64/8任务及历史动态AMP，GPU0/1按预检峰值并行。详情docs/r1_asymmetric_verify_20261107.md。

## 2026-11-07 第9/10层四个指定seed执行

按两个独立单层配置执行seed3047/1024/42/123，共8组。新增run_r1_patch_seed_search入口，扩展指定seed白名单。每seed一条Full、两层各Person/Face共20路径，原30轮/B64/8任务及固定logits融合。GPU0/1按真实预检峰值加余量并行准入，保留完整恢复状态，跳步停止，自动8阶段Val/Test和排名/统计。配置见docs/r1_patch_seed_search_20261107.md。

## 2026-11-06 Frozen9 Person＋Face 多 seed 扫描

用户要求新增seed0/2并多测seed。预先固定追加seed3/4，共四个新seed各从头训练Full/Person/Face，复用seed1完整结果。原seed0/2 Full Test存档配方相同，Val存档有校准训练排除，故统一训练同seed Full并对历史Test预测核验。新实验不改变正在运行Task10，按其峰值预算预留后使用GPU0/1。八阶段Val/Test及各指标排名、均值/样本std自动输出。配置见docs/r1_frozen9_seed_sweep_20261106.md。

## 2026-11-06 Frozen9 patch 后接 Task10 Pool 的双接收对照

按用户授权，Person/Face各自先在Frozen9接受空间patch交互，经Task10 Summarize/MSA后再写Task CLS。Pool取两发送方原Frozen9 patch，和patch阶段共用冻结发送前向；Person屏蔽不可靠Face。Patch上限为5%图像CLS，所有新Pool上限2.5% Task CLS，统一初始化、原BCE/Adapter-ASL、seed1/8任务/30轮/B64/AMP4096。四条新路径形成Face加Pool、两路加Pool及仅Pool三个正式组合，复用原Frozen9双接收/R1/历史Face Pool。配置见docs/r1_frozen9_task10_pool_20261106.md，实际状态以启动核验为准。

## 2026-11-06 Face Task Pool 与 Frozen patch 组合

用户授权执行。新Face接收路从头自训，Task6后原Pool更新Task CLS，Frozen9后patch更新图像tokens，Task10起同一任务表示合并两种证据。固定原Full/Person，八阶段对照R1、原Pool、L9 Face patch及共训组合。自动task0/2/7两split开关，原Pool无限幅，patch限5%。另在旧源只读补Pool Face＋L9 Person的八阶段OFF。配置见docs/r1_face_pool_patch_20261106.md，实际状态以启动记录为准。

## 2026-11-06 第8＋9层 patch 双接收对照

以第9层为单层参照，按相邻层Validation先选第8＋9层，按用户追加请求同时做第9＋10层。每对共享/独立交互各训练Person与Face，共八条路径，两处各2.5%，Full复用原R1。固定seed1/8任务/30轮/B64/AMP4096，原R1 BCE+Adapter-ASL及固定logits读出。自动全8 Val/Test和task0/2/7开关归因。统一显存准入并为八路任务评估保留余量。已修复Linux Python3.9的入口类型注解，配置见docs/r1_patch_two_layer_20261106.md，正式状态以后续记录为准。

## 2026-11-06 Frozen Forward 单层 patch 双接收层位对照

按用户授权在独立实验分支执行。固定 Full，Face/Person 各自从头训练，发送方为另外两视图的未交互同层冻结 patch，Person 读取时屏蔽不可靠 Face。第6/11层在GPU0，第8/10层在GPU1，每层两路径，复用第9层双接收、原R1及Face-only Pool。统一seed1、EMOTIC八任务、30轮、B64、AMP固定4096、原BCE/Adapter-ASL及5%限幅，按固定logits融合。新增脚本仅编排训练、预检和汇总，不改交互模型。入口与路径见docs/r1_patch_receiver_depth_20261106.md。真实预检、正式训练与结果状态以后续记录为准。

## 2026-11-05 第6层有效恢复与第9层六组对照实现

用户授权补齐原两配置并将Attention后移。新分支exp/frozen-cross-view-late-stable-20261105（基于24b34d6），第6层CLS Person仅从task3 epoch18恢复model/Adam/scheduler/scaler/RNG，task0–2完整边界及预测只读复用，拒绝epoch19跳步记录和训练配置/优化器顺序变化。补跑仍30轮完整预算，新增固定loss scale4096、禁增长；此为数值策略变化，明确记录，不当作旧轨迹完全重放。

固定epoch18权重、按保存RNG重建epoch19前8及末16个TRAIN原增强batch，共24批×AMP131072/4096/1与FP32，全部梯度有限、未复现动态训练的溢出；4096与FP32方向余弦最低约.9985。诊断0更新、不用Test，checkpoint SHA不变；不能声称定位到溢出算子。接下来需真实两更新续训smoke及完整epoch19确认。

第9完整Frozen block后（index8）从头训练image_cls/patch × Person/Face四路径，形成Face-only/Person-only/双接收六配置；QKV/权重形式/上限/各路BCE+Adapter-ASL/seed1/B64/30轮不变，loss scale也4096。比较深度包含同层证据接口变化；旧第6层三个有效组为历史动态scaler，不作绝对纯位置因果结论。新损失缩放不改变AMP前向或LR，不增加loss/模块。GPU0最多2任务显存准入。

新增DAG编排：先恢复及验证第6层，后移训练可并行；失败只阻断依赖项，成功模型继续评估。输出output/r1_frozen_late_stable/seed1_20261105，日志同名logs目录。修改runner.py/FrozenR1Receiver/配置加载器，新增late/stable入口、测试、计划。此时仅静态检查通过，远程测试/smoke/正式启动待核验，未宣称效果。旧worktree及所有源checkpoint不覆盖。

## 2026-11-05 预检分开结构保护与AMP批形状舍入

四条真实smoke训练各2任务×2更新均完成、0skip。原预检将T=1与T=2的AMP输出直接按2e-5比较，拦截1.22e-4至2.44e-4差异；已确认首条路径旧Adapter/CA/Selectors/Prompts/head块逐值不变。修订预检：旧参数逐值核对及相同lane数量的旧路径比较；零修正同时报告AMP差异与关闭TF32的FP32等价性，不再把不同GEMM形状的舍入直接判为训练漂移。尚待新版实际检查通过。

训练模块未改，增加verify-smoke入口，仅在git diff确认全部multi_lane训练代码不变时重用已完成的16更新，独立重跑四条前向/梯度检查；不改旧protocol、不把旧失败写成原先通过，不重训已有基线。正式八任务仍未放行。

## 2026-11-05 Frozen Forward六组接收方向实验实现

用户授权图像CLS/patch两种交互各做Face-only、Person-only和Person+Face。新分支exp/frozen-cross-view-six-20261105，基于ee5dcbb独立worktree。四条新接收路径各seed1/8task/30epoch/B64，六组预定读出；Full与未增强路径复用原R1，不重跑基线。两接收者只读取交互前冻结patch，因此双接收复用同批Person/Face路径等价于原独立监督训练图，不根据结果挑头或参数。

第6完整Frozen block后注入；图像CLS Q只更新自身CLS，196patch Q保留196输出分别写回，K/V为自身CLS+另两路原冻结patch，无效Face在softmax前屏蔽。64维4头、投影后分head无仿射QK LN、零out、逐图总修正cap=0.05×接收方原图像CLS范数。ViT权重冻结，接收后缀及Summarize保留输入梯度；CA每任务独立并冻结旧模块，不原地覆盖公共前缀。原BCE/Adapter-ASL，main0.0125/new+adapter4e-4，固定R1 logits后sigmoid。

修改model.py/runner.py/r1_crossvit_experiment.py，新增r1_frozen_cross_view.py、六组controller/GPU0入口、专项测试和详细计划。GPU0按显存准入最多两进程，先真实梯度/旧路径/零恢复/无效Face/8lane smoke，再完整训练及八阶段Val/Test、TRAIN探针、task0/2/7完整OFF。目录output与logs/r1_frozen_cross_view/seed1_20261105。当前实现完成静态检查，远程单元测试/smoke/正式启动尚待核验，不能报告效果。

## 2026-11-04 Face-only Selector Query三组实现及待启动协议

用户授权只跑CLS单Q、Selector均值单Q、10 Selector Q，不重训原R1/Pool。新分支codex/r1-selector-query-20261104，基于a2642bc独立worktree。仅三条Face从CLIP起点训练，Full/Person及基线使用既有独立R1预测；统一中层index5、冻结patch KV(含原Face CLS)、768→64/4头、原投影前LN、零out无额外cap、10Q平均context后写回CLS继续后6层。原Face BCE/Adapter-ASL、seed1/B64/30轮、主LR0.0125/Adapter及交互4e-4/cosine，固定R1 logits融合。三组任务模块初值/参数量匹配。

实现修改r1_crossvit.py、runner.py、r1_crossvit_experiment.py，新增run_r1_selector_query.py/GPU0入口、专项测试及docs/r1_selector_query_20261104.md。先单元回归与每组2任务×2更新的Val64 smoke，检查梯度/旧状态保护，再自动三组正式8任务；GPU0最多3训练、2验证，显存不足排队。失败不清空其他作业。输出/日志r1_selector_query/seed1_20261104。只读检查确认GPU0空闲，其余GPU不使用；原服务器主树/test-only已有用户dirty保持。

本条为实现/启动前记录，验证与运行状态待后续更新，不宣称已启动正式训练。

## 2026-11-04 最终CLS QK归一化最小对照实现

新分支 codex/r1-cls-qk-normalized-control，继承ef6fdcc。复用上一轮自行训练并精确重放的三路原生阶段，重训Uniform与投影后Q/K分别无仿射LayerNorm的Attention。固定64维、同V/out初值、同shuffle、cap0.05、5epoch、B64、Adam0.0004/cosine、融合BCE。新入口 scripts/emotic/run_r1_cls_qk_control_gpu0.sh，详细协议 docs/r1_cls_qk_control_20261104.md。新增TRAIN探针、日志、恢复、原生重放和同checkpoint强制均匀读出。CPU静态检查通过，远程测试与GPU smoke待执行。输出 output/r1_cls_qk_control/seed1_20261104，日志同名目录，仅GPU0。

2026-11-01 入口验收更新：服务器161项测试通过。首轮真实smoke在数据集入口拒绝了误传给Full/Person的Face清单；未启动正式训练。已把本视图清单与交互证据清单分离，并补CLI/数据集工厂回归，保留失败日志，准备使用新批次重新验收。

## 2026-11-01 当前主线：历史独立三视图 R1 + CrossViT

用户将参照改正为独立专家固定R1，Test final=33.0119±0.3038（seed0/1/2）。这是概率融合，不是原始logits；本轮seed1配对参照32.9575/40.1154。新分支 codex/r1-anchored-crossvit-20261101 从历史源 acf4634 创建，保留原scale0.1、Person颜色扰动、独立BCE+Adapter-ASL。先原生三分支重放，再运行第6层CLS跨视图Attention及同输入Pool。没有历史任务参数装配、教师或融合loss。GPU0、8task、30epoch、B64。详细协议 docs/r1_anchored_crossvit_20261101.md；当前尚未启动远程正式训练。下文较早的下一步只作历史记录。

# 项目上下文

## 2026-09-09：R1中心Router公平性修正完成，动态Router停止

提交`5675a3b`只将可靠Face初值/正则中心从`[0.72,0.18,0.10]`校正为固定R1赢家
`[0.64,0.16,0.20]`，无效Face仍严格`[0.8,0.2,0]`；服务器147项完整单测通过。复用原三专家
scores和描述符只重跑CPU Router，未重训、未使用GPU或test。修正后R1/最佳R2/最佳R3 final val
mAP为`42.7974/42.6804/42.6322`；R3同时低于R1 `0.1652`和R2 `0.0482`，不进入动态Router
seed1/2或test。可靠Face平均权重已对齐约0.20但仍失败，排除prior中心偏低作为主因；弱prior继续
显著过拟合，确认主要限制是per-task calibration样本量和当前类监督对旧类权重的冲突。本路线正式
停止，不扩大hidden或类别权重。校正结果52个文件已同步并通过组合SHA-256核验，详见本批
`analysis.md`。

## 2026-09-09：三视图Router seed0 validation完成

batch`three_view_router_seed0_20260909_163655`的90/10 Face source完成240 epochs、9,930
updates、0 skipped；描述符和Router均完成，明确未访问test。首次Router因无脸manifest的nullable
检测分读取失败；修复`16c0b87`增加null fail-closed回归，服务器147项完整单测通过后复用既有
scores/descriptors仅重跑CPU Router成功。85个非compact结果/状态/日志已同步本地，三组组合
SHA-256与服务器一致。

R0固定FP、R1固定Face0.20、最佳R2、最佳R3的final val mAP依次为
`42.4101/42.7974/42.6674/42.6707`；R3比R2仅高0.0033但比R1低0.1268，8个task均未超过
R1，因此不补seed1/2且不运行test。R2/R3均由prior1胜出，无prior时final降至41.55/41.39并
显著恶化forgetting，证实小calibration过拟合。当前Router prior中心Face权重为0.10而固定赢家为
0.20；最强prior使可靠Face平均权重仅约0.095--0.151，构成不公平起点。下一步仅建议复用现有产物
做一次R1中心`[0.64,0.16,0.20]`的CPU公平性修正；仍失败则停止per-task calibration Router。
详细见本批`analysis.md`。

## 2026-09-09：三视图样本级Router实现与验收完成

已从Face endpoint结果提交创建`codex/three-view-router-validation`。新增90/10 Face source支持，
复用已有seed0 Full/Person source；新增R0固定FP、R1固定Face beta0.20、R2质量/预测统计Router、
R3再加三个冻结CLIP跨视图余弦的validation-only选择。Router逐task独立、hidden16、masked softmax，
无效Face权重严格为0；R2/R3各只比较prior 0/0.1/1。视觉描述只覆盖train calibration与val，
不触及test。实现提交`906ac10`、测试断言修正`ada5bf1`均已推送并Git-only同步至服务器独立
worktree。服务器146项完整单测通过；真实train/val三视图ID、target与稳定分桶对齐通过。冻结CLIP
GPU smoke同时覆盖可靠/不可靠Face，三项余弦有限且不可靠Face相关值精确为0。Face source task0
两步GPU smoke完成且0 skipped；5,353条eligible中499条只用于calibration，fit侧另剔除1,152条
无效/歧义Face，3,702条实际参与loss，val/calibration scores及compact checkpoint均完整。
现已具备启动seed0完整validation条件。详细协议见`docs/three_view_router_validation.md`。
正式batch`three_view_router_seed0_20260909_163655`已在服务器clean HEAD `9b5d08c`启动，tmux为
`multilane_three_view_router_seed0_20260909`。GPU0训练90/10 Face source，GPU1并行导出三视图
描述符；启动后task0前三轮均58 updates、0 skipped，显存有余且错误扫描为空。两路成功后launcher
才会在CPU运行R0/R1/R2/R3选择，并写明`test_accessed=false`。

## 2026-09-09：Face endpoint validation完成

批次`face_endpoint_val_seed0_20260909_1320`在clean commit `285f3e1`完成240 epochs、10,980
updates、0 skipped，无checkpoint且未读取test。18个小产物已同步本地并逐文件SHA-256一致。
固定FP=`0.8F+0.2P`的final/average val mAP为`43.3035/50.4283`；可靠Face beta
`0.05/0.10/0.20`的final分别为`43.4777/43.5468/43.5812`，预声明赢家beta0.20提高
`+0.2777`，8个task mAP均提高。可靠子集FP到赢家为`44.7192→45.2443`，不可靠子集指标完全
相等，排除占位Face污染。Face-only全量/可靠子集仅`33.3521/36.3096`，说明收益来自弱专家错误
互补而非Face替代主路。代价是final cF1 `-0.7834`、oF1 `-0.0796`、forgetting `+0.0048`。
阶段1满足进入样本级三路Router的条件，但不直接test、不继续扩静态beta。详见本批`analysis.md`。

## 2026-09-09：Face endpoint validation实现与验收

已从阶段0提交创建`codex/face-endpoint-validation`。新增严格manifest驱动的`face_crop`输入：Face
expert训练和内部validation只包含`valid_face && !ambiguous_match`，过滤在DataLoader之前完成，
无脸/歧义样本不会进入BCE或ASL loss。最终validation score仍覆盖完整原始样本池。
融合固定既有`0.8 Full + 0.2 Person`，只对短边>=24px且检测分>=0.6的可靠Face尝试
beta `{0,0.05,0.10,0.20}`；其余样本逐元素精确回退锚点。新增来源/hash/ID/target/指标重算审计、
分组诊断、单GPU安全等待入口与回归测试。本阶段seed0、完整8-task、validation-only、无checkpoint，
不读取test。服务器142项完整单测、真实manifest数据检查和task0 1-epoch GPU/score-dump smoke均通过：
64 updates、0 skipped；2,285个完整task0 val样本中1,382个可靠Face可参与融合，903个不可靠样本
已验证逐元素精确回退FP。协议详见`docs/face_endpoint_validation.md`。
完整seed0 validation随后在服务器独立worktree以clean HEAD `285f3e1`运行，tmux为
`multilane_face_endpoint_val_seed0_20260909`，批次`face_endpoint_val_seed0_20260909_1320`，GPU0。
启动检查显示task0每epoch 64 updates且skipped0；launcher在完整训练后已自动审计既有
Full/Person端点并执行固定beta融合，结果见上节，全程未读取test。

## 2026-09-08：Full–Person–Face动态路由路线（计划）

根据组会方向，停止共享Person CLS引导Selector及当前query-only扩展，暂缓此前四组Person residual
计划。新主线为Face离线检测/匹配审计→Face互补性→同协议三路软/稀疏路由→任务独立统一特征融合
→三seed validation与锁定test。固定legacy Full、letterbox Person及冠军Image-token Adapter。
详细工作包、矩阵、预算、缺失脸规则和停止条件见
`docs/full_person_face_dynamic_routing_plan_20260908.md`。
阶段0已在`codex/face-manifest`实现离线Face manifest与审计入口，尚未启动完整训练。任务独立router按lane输出三路权重，不宣称全26类共用一组权重；
90%fit/calibration诊断不能混用100%train锚点。新路线优先解决Face质量及旧router持续更新风险。
阶段0固定InsightFace SCRFD `det_10g.onnx`、640输入、阈值0.5、CPU provider，只读取train/val。
同图检测复用缓存；目标人体与脸做一对一全局分配，并记录候选歧义而不把它误称为真实错配率。
产物包含逐样本稳定ID/脸框/原始尺寸/有效mask、每task当前类有效正例和200个train目标可视化抽检。
全量阶段0已完成：train/val有效率`84.98%/86.32%`，歧义风险占全部目标`7.22%/8.68%`，
有效脸短边中位数约36.5px且约40%小于32px。所有task/当前类均有有效正例；task6三类train有效
`229/274/161`、val有效`106/99/91`。稳定ID、合法框和一对一无复用检查通过，19个同步产物哈希一致。
结论是允许进入Face endpoint的seed0 validation，但必须mask歧义，并将短边/检测分作为质量条件；
不允许直接正式test或让低质量Face无条件主导。详细见阶段输出`analysis.md`。
排队的真实Face crop→letterbox/CLIP normalization→冻结ViT-B/16 GPU smoke随后在GPU0通过；
4个样本覆盖短边4.74--994.21px，输入`[4,3,224,224]`与输出`[4,512]`均有限。阶段0现已完整结束。

## 2026-09-07：Full + 初始Person crop固定融合对照（已完成）

用户要求补齐此前缺失的`Full + initial Person-only`对照。新分支
`exp/emotic-initial-person-fusion-control`只重训seed0初始Person分支并保存task0--7 test scores；
Full直接复用已核验的seed0 `32.5365`逐样本scores，不重复训练。Person严格复现初版：bbox
margin0.15、legacy RandomResizedCrop scale0.70--1.0、评估Resize256+CenterCrop224、无ColorJitter；
模型仍为Image-token layer1/b32/LR4e-4/scale0.1/ReLU/independent、主BCE+Adapter ASL9.8/0/0.05、
30 epochs/task、AMP/TF32。融合固定转移原letterbox validation锁定规则：probability Full0.80/
Person0.20、threshold0.5，test不搜索。新增严格来源审计、单一规则融合入口、单GPU训练/融合脚本和
回归测试；不保存checkpoint。commit `44ad8ed`已在服务器独立worktree通过129项完整单测和
真实EMOTIC train/test样本检查。8张GPU当前均高负载占用，等待器将在单卡连续两次满足
used<=2GB、util<=10%时，先做Adapter GPU smoke，通过后自动启动正式test。

实验已在GPU0完成：240 epochs、13,950 updates、skipped0，无OOM/非有限值异常，8份test
scores完整。初始Person-only精确复现final mAP `28.7815`；固定Full0.80/Person0.20融合为
`33.1429`，比Full `32.5365`高`0.6064`，但8个task均低于letterbox融合，后者仍以`33.2672`
保持seed0冠军。小结果和日志已同步本地且逐文件SHA-256一致，详细分析见
`output/emotic_track_a_initial_person_fusion/20260907_0145/analysis.md`。

## 2026-09-06：selector-specific Person patches 2×2完成

四组seed0完整8-task test均在`f1ada22`完成，各240 epochs/13,950 updates/skipped0，结果、
task0--7 test scores及日志52文件已同步并逐SHA匹配，manifest aggregate为
`0cc78d2b1f78ada2d59b3403daf630cc128fce82668f4215b00dbfc9286b4670`。
legacy-disabled / legacy-patches / target-disabled / target-patches final mAP依次为
`32.5365/31.6826/30.5018/30.2505`。legacy下patch下降`0.8540`，只在task0略升，task1--7
均下降；target-aware无论是否加patch都显著更差。target-aware虽将test bbox可见率从0.8032提高到
0.9778，训练loss也更低，但test mAP下降1.43--2.03，指向上下文/中心构图或裁剪分布泛化问题。
真实train无空Person mask，因此已知空mask bug不是本轮退化主因。
当前query-only与target-aware路线停止，不补seed1/2或调其参数。下一轮固定legacy crop，比较
每Selector Person value residual、frozen deep Person CLS residual、task-adapted deep Person lane
residual与fresh disabled；先seed0完整validation，赢家再做aux/等算力对照、多seed与锁定test。
完整报告见`output/emotic_track_a_person_conditioned_selector/selector_patch_2x2_test_20260906_analysis/analysis.md`。

## 2026-09-06：下一阶段分析与历史解释修正

本轮仅审计与制定方案，未改业务代码或启动新实验。01:52远端快照四组2×2约在task0 epoch14--15。
代码发现Person只改query，不直接注入value；padding未在Person前序self-attention屏蔽；空patch
mask会被safe_mask放开且输出未归零（合成用例已复现，真实频率未知）。下一步优先比较Person
summary残差与深层特征残差，暂不重复Adapter大网格。完整方案见
`docs/person_fusion_next_experiments_20260906.md`。
纠正旧说明：非当前logits置零切断旧head梯度、Adam逐task重建且head WD0，不能仅凭共享head
认定旧类持续被改坏。历史disabled task0五类AP为52.7473，task7相同ID为52.7182，扩展样本池为
36.3269；至少此部分下降主要来自评估池扩张。原forgetting仍报告，但需新增固定ID漂移诊断。

## 当前开发：target-aware crop × selector-specific Person patches（2026-09-06）

用户要求在第一版shared Person CLS条件失败后执行干净2×2。已从`455617a`创建
`codex/selector-specific-person-patches`：Full新增`legacy/target_aware`裁剪；target-aware
训练随机采样包含完整目标bbox的场景范围，评估在Resize256后选择尽量包含完整bbox的224裁剪。
Person继续bbox+margin0.15、letterbox224及共享flip，并新增14×14有效patch mask，softmax前屏蔽
letterbox padding。新`person_patches`模式在zero-based layer1使用与Full相同深度的冻结Person
patch tokens；每个Selector以自身query分别汇总Person patches，再经过当前task独立hidden32/ReLU/
scale0.1的零输出MLP产生不同查询增量。原Full Selector、Drop & Replace、Image-token Adapter及
BCE/Adapter-ASL路由不变。新增单组参数与4卡2×2启动入口；因val/test完整训练成本相同，按用户
要求本轮直接seed0完整8-task test，明确标记为结构探索，不在test搜索结构内参数。
本地新增4项针对性回归，完整127项CPU单测、Python编译、Shell语法、CLI解析和diff检查通过。
服务器独立worktree已通过真实数据与127项全测；用户随后确认允许在现有GPU任务上叠加。
disabled/person_patches真实CLIP Adapter-ASL GPU smoke均通过，AMP零初始化最大差分别为
4.58e-5/9.92e-5。四组seed0 test已于2026-09-06 01:43在GPU0--3启动，tmux为
`multilane_selector_patch_2x2_test_20260906`，源码固定`f1ada22`。四组均已生成config并完成task0
首个epoch，skipped0、无OOM/非有限错误；叠加后GPU0--3总显存14.7--15.2GB，仍余约9GB。

## 当前开发：Person-conditioned Full Selector（2026-09-05）

用户要求开始方向一代码修改并创建新分支。从`3f8327a`创建
`codex/person-conditioned-selector`，保留先前3份上下文文档的未提交结果记录。
实现disabled/bbox/person/bbox_person对照，默认只在zero-based layer1把条件增量加到
Selector查询；Drop & Replace仍恢复原Selector，不写回frozen image tokens。
Person内容来自共用冻结CLIP的最终ln_post CLS（投影前），不加载Person分类器或Adapter。
每task/layer独立hidden32/ReLU/scale0.1 MLP，末层零初始化，初始化RNG隔离；
新增参数走主模型BCE，独立LR4e-4，Adapter保留ASL9.8/0/0.05；旧task条件模块冻结。
数据返回同标注full/person/框/有效性；Full增强像素与RNG保持原路径，Person采用margin0.15
letterbox并共享flip，框映射到实际Full裁剪，完全不可见/无效目标关闭条件增量。
paired训练、val/test评估与score dump及compact模型重建已接入。提供val-only单组脚本，
支持四模式，固定原100%train/seed0完整8-task/30ep/batch64/main LR0.0125/AMP+TF32。
用户随后授权Git-only服务器同步及四组seed0运行；因val/test训练耗时相同，明确要求直接test。
实现提交`51b94a8`及GPU smoke容差修复`a8a759f`已推送。服务器主工作树两轮Automatic
Upload文件逐项SHA一致、分别备份后恢复clean；备份为
`git-sync-backup-person-conditioned-selector-20260905-preworktree`与
`git-sync-backup-person-conditioned-selector-20260905-smoke-fix`。独立worktree为
`/mnt/haoyuan/workspace/multi-lane-main-person-conditioned-selector`，test-only未改。
本地123项CPU回归（其中新增13项）、Python3.9编译、Shell语法及命令参数解析已通过。
服务器完整123项与真实EMOTIC paired数据smoke通过；三条件GPU smoke修复后通过，AMP
最大初始差bbox/person/bbox_person为3.05e-5/6.10e-5/4.58e-5，均低于1e-4。
四组seed0完整8-task test已在GPU0--3启动，tmux
`multilane_person_conditioned_test_20260905`，批次`person_conditioned_selector_test_20260905`。
disabled/bbox/person/bbox_person均进入task0，初始显存约2.0--2.1GB，无OOM；源码固定`a8a759f`。
输出写独立worktree的`output/emotic_track_a_person_conditioned_selector/`，日志写`logs/`。
四组现均完整结束：各240 epochs/13,950 successful updates/0 skipped，8份test scores齐全。
52个结果/日志文件已同步，本地与服务器聚合SHA均为`edb5458b783f1ae319d4910885e8ea4516c0a98973697d4778b47361bead6b1b`。
disabled/bbox/person/bbox_person final mAP分别为32.5365/32.0791/31.1695/31.3557；
average mAP为39.1445/38.8454/37.8552/38.0583。三条件均未超过disabled，forgetting也均恶化。
disabled与历史Full seed0所有task logits逐元素相同，证明paired数据路径保持基线。
固定0.8/0.2融合历史Person后final mAP为33.2672/32.6246/31.9731/32.0676，仍无条件化收益。
Person两组训练BCE更低而test更差；训练目标条件有效率88.31%、平均人物可见面积54.89%，
支持共享条件过拟合以及Full随机crop/Person完整crop失配的解释。详细分析见本批次`analysis.md`。
下一步建议停止本版shared-delta参数搜索，先做target-aware Full crop同批disabled锚点，再将
Person有效patch summaries以selector-specific查询交互；回到validation，失败则结束该路线。
方案与边界详见`docs/person_conditioned_selector.md`；实验四模式disabled/bbox/person/bbox_person，
GPU0--3并行，test只作为结构探索结果；保留独立Full及固定0.8/0.2融合两种报告。

## 最新结果：严格同seed Full+Full正式test重复对照已完成（2026-09-04）

用户要求对标同seed Full+Person的32.8263±0.4025。新分支`codex/same-seed-full-full-test`，
分别真实重训第二个Full_seed0/1/2，与原同seed Full按0.8/0.2融合，不将同一预测复制作为新实验。
保持完全相同的全局seed、训练参数及source提交：seed0使用clean c9fa74c，seed1/2使用clean d2442ee。
这属于严格重复性对照，两次Full可能相同/极接近；不是独立随机初始化集成，不改变seed制造多样性。
新增3卡调度器、独立同seed汇总器和3项回归。GPU0/1/2各一组，完整8-task/30epochs、batch64、
main LR0.0125、cosine/min0/no warmup、Image-token layer1/b32/LR4e-4/scale0.1/ReLU/independent、
BCE+Adapter ASL9.8/0/0.05、AMP/TF32 on、Full crop0.05、无checkpoint。先完整单测及两版source GPU smoke。
调度结果写入`output/emotic_track_a_same_seed_full_full/`、日志写入`logs/`；完成后自动比较原同seed
Full+Person、记录两次Full逐task logits/probability差异及训练轨迹。不运行新Person或其他候选。

实现`20dae80`已推送，独立调度工作树`/mnt/haoyuan/workspace/multi-lane-main-same-seed-full-full`
通过110项完整单测、六组历史score审计及c9fa74c/d2442ee两版Adapter GPU smoke。批次
`same_seed_full_full_test_20260904_122941`、tmux `multilane_same_seed_full_full_122941`已启动，
GPU0/1/2分别为seed0/1/2。三份新config与对应原Full逐字段（含Git元数据）完全相同，
task0首轮均84 steps/skipped0、loss有限；以下为本轮完成后核验结果。
Automatic Upload匹配副本已校验备份至`/mnt/haoyuan/workspace/git-sync-backup-same-seed-full-full-uD5CDy`，
primary恢复clean；运行中的原source及调度工作树不更新提交，test-only未改动。

三组现均exit0、完整240epochs/13950updates/skipped0、24份test scores齐全；训练/汇总成功。
三seed全部task的重复Full logits/probabilities逐元素相同，训练历史除耗时外相同；同seed Full+Full
全部指标与单Full相同，final test为32.1562±0.3701。原同seed Full+Person为32.8263±0.4025，
逐task/summary精确复现，配对增益0.6701±0.0670。这是重复性对照，不是独立随机集成无效的证据。
已有循环seed对照仍显示Full+Full32.6551、匹配Full+Person32.7957，额外人物贡献0.1406。
新输出及日志已同步，本地/远端99项source哈希一致；结果JSON SHA为
f7847c4ebfa158d307c05a650fbdd83f435ed57ab32e44a303accdbc5c76590c。
详见`output/emotic_track_a_same_seed_full_full/same_seed_full_full_test_20260904_122941/analysis.md`。
不再重复相同Full或搜索输出权重；建议下一阶段为最小Person条件Selector/bbox条件对照，先seed0
完整8-task val，再候选seed1/2、锁定后test。保持原100%训练数据协议，不混入门控90%fit协议。
本轮未实现或启动新结构；仅本地更新完成记录，不提交推送或改变实验source。

## 最新状态：2026-09-04 Full+Full固定正式test对照

用户要求补齐此前仅validation的Full+Full正式test。新分支`codex/full-full-locked-test`，
复用原seed0/1/2已保存的Full和Person test预测，不重训或新增推理。固定probability 0.8/0.2、
threshold0.5、循环辅助seed映射0→1/1→2/2→0；同步报告matched Full+Person及同seed旧融合锚点。
新增独立test入口及回归，validation入口仍拒绝test。不搜索权重、配对、阈值或挑选test赢家。
先完整单测，再服务器独立worktree离线评估；source逐task指标/类别AP和ID审计、记录SHA-256。
下方原顶部及后续条目保留历史时间线；本节为当前执行状态。

已完成：clean实现`c54e330`通过107项完整单测，服务器独立`multi-lane-main-full-full-test`仅CPU离线
计算。Full+Full test为`32.6551 ± 0.2622`（32.9567/32.5271/32.4815）；匹配辅助seed的Full+Person
为`32.7957 ± 0.2378`，配对净增益`+0.1110/+0.1656/+0.1453`，平均`+0.1406`，24个task配对均正。
同seed旧融合`32.8263 ± 0.4025`逐字段精确复现；不能把其与Full+Full的差0.1712当作匹配辅助归因。
Full+Full相对单Full平均增加0.4989，人物视图仍有额外收益但小于validation的0.3281；forgetting
相对Full+Full平均恶化0.0421。结果/日志已同步，JSON SHA一致，source66个文件哈希记录完整。
详见`output/emotic_track_a_ensemble_control_test/full_full_locked_test_20260904/analysis.md`。
无新训练/推理/test搜索。Automatic Upload匹配副本备份到`git-sync-backup-full-full-test-S0yRpG`；
primary恢复clean，test-only保持不变。Person条件Selector仍未启动。

最后一次更新：2026-09-04；当前本地分支为`exp/emotic-constrained-gated-fusion`。
用户已要求在三种子validation上搜索Full/Person全局概率权重、完成bbox可靠性分层，并尝试跨三个seed
方向一致的强约束类别/几何门控；validation锁定后只允许一次正式test评估。当前从`343ddca`创建
独立分支，复用已有六组validation和六组test score，不重新训练模型、不生成checkpoint。
全局person权重搜索固定`0.00--1.00`步长0.01，以三种子final mAP均值优先、average mAP破平；
门控以0.20为base，类别与质量方向需三seed一致且幅度至少0.05 AP/mAP，只搜索
`class_delta,quality_delta ∈ {0,0.025,0.05}`。门控必须逐seed不低于全局权重赢家才可进入一次test。
几何分层固定面积占比`<0.10/0.10--0.30/>=0.30`、绝对长宽比`<=2/>2`和单人/多人，不从test拟合。
实现`69cff55`及数据根目录修复`baf2263`已提交推送；服务器新独立worktree通过91项完整单测。
首次路径失败发生在validation selection前且未加载test；修复后新batch先锁定validation规则，再对
test只评估一个候选。全局validation最佳为Full0.75/Person0.25，final mAP`43.3060 ± 0.3732`；
受限门控以base0.20、class delta0.05、quality delta0.025达到`43.3420 ± 0.3906`并逐seed超过
全局赢家，因此锁定进入test。唯一test结果为`32.8380 ± 0.4002`，比固定0.20提高`0.0117`；
三个seed均为正但效应极小。当前静态score-level门控视为基本饱和，下一步优先从train/calibration
学习共享样本级可靠性门控，仍无效再转Person token辅助selector结构。
用户已要求执行统计流程修复和固定权重的等计算量validation对照。本分支在已有三种子结果基础上，
新增schema2 score dump（实际probabilities、batch长度及数值来源），兼容schema1按原batch重建；
离线anchor逐字段/逐类AP核验，不放宽容差。runner只增加预测保存元数据，不改变优化或前向算法。
新增full/full与full/person配对validation分析：固定0.8/0.2、threshold0.5，主seed0/1/2对应
辅助seed1/2/0；另报告同seed双视图。复用seed0两视图val，计划GPU0--3补seed1/2四个run。
不搜索融合参数，不启动新test。提交同步后先完整单测、历史数值回归、真实score dump和GPU smoke。
旧seed0的schema1 validation缺少后增的score-purpose字段，仅在val/ID/指标全部审计通过后兼容，
不改写旧文件、不把此例外应用到schema2或test，也不放宽训练配置一致性要求。
实现`5274d14`及受限兼容`ebf49a2`已提交推送；独立服务器工作树为
`/mnt/haoyuan/workspace/multi-lane-main-ensemble-control`，训练源码固定clean`ebf49a2`。
完整87项单测通过；三种子历史固定test结果与上轮恢复结果完全一致，seed0 validation固定融合
精确复现43.30347536439419；真实EMOTIC两视图各67样本、batch64+3的schema2保存/读回和ID对齐、
真实Adapter GPU smoke均通过。batch`fixed_ensemble_control_val_seed12_20260903_191515`已启动，
GPU0/1为seed1 full/person，GPU2/3为seed2 full/person；只运行validation，没有新test。
四份config与对应seed0除seed/Git及规范化旧用途字段外一致；task0前几轮均84 steps/skipped0，
无OOM/非有限值，GPU0--3仍余约21.6--22.1GB显存。
全部完成后自动输出`output/emotic_track_a_ensemble_control/<batch>/ensemble_comparison.json`。
四组训练已完整exit0/240 epochs/13950 updates/skipped0且新schema2 scores齐全；初次汇总因新runner
写入`val_scores/`而汇总器沿用旧`validation_scores/`路径失败，原launcher exit1保留。当前修复
显式兼容两种目录且要求只能存在一种，并增加回归测试；将直接使用现有scores汇总，不重跑训练。
目录兼容修复`343ddca`已推送；服务器独立实验工作树ff-only同步后88项完整单测通过。恢复汇总
使用原有六组validation scores完成，未重训、未读test、未搜索融合参数。等计算量循环配对中，
Full+Person相对Full+Full的final mAP三组均提高`+0.2939/+0.3183/+0.3722`，平均
`+0.3281 ± 0.0401`；average mAP平均提高`+0.4616 ± 0.0820`，24个seed×task mAP差值全部为正。
同seed Full+Person相对单Full的final mAP平均提高`+0.8931 ± 0.1050`。因此人物视图具有超出普通
双Full集成的稳定互补信息，但本轮只是validation归因，不产生新test成绩。
服务器结果与日志已同步到本地`output/emotic_track_a_ensemble_control/20260903_191515/`并完成
整体SHA-256一致性校验；详细报告为该目录`analysis.md`。
Automatic Upload的逐文件一致副本已备份到`/mnt/haoyuan/workspace/git-sync-backup-ensemble-control-1CWO07Me`，
primary已恢复clean，test-only保持不变；后续运行记录只提交本地文档，不更新活动训练工作树。
服务器seed0独立正式工作树使用clean实现提交`c9fa74c`。validation预先锁定的full0.80/person0.20
probability融合已完成seed0完整8-task正式test：final mAP`33.2672`，超过同批单视图冠军
`32.5365`共`0.7307`，8个task的mAP/cF1/oF1均提高。结果已同步本地并逐组核对哈希；
未在test搜索融合参数。用户现已要求保持全部参数不变，补seed1/2正式配对确认。
已审计服务器171份config：旧full seed1/2只有指标、没有scores/checkpoint，person seed1/2不存在；
因此需补四个训练进程：seed1 full/person用GPU0/1，seed2 full/person用GPU2/3。
本分支仅增加seed参数化、四卡调度和三种子严格配对汇总，不改变模型、数据或优化算法。
实现`d2442ee`已提交推送；服务器独立`multi-lane-main-dual-view-seed12`工作树clean，完整75项
单测、Adapter GPU smoke、原seed0训练预算审计均通过。batch
`dual_view_locked_formal_seed12_20260903_174938`已在GPU0--3并行启动；四份config逐字段核对，
与对应seed0除seed/Git外完全一致。固定probability full0.80/person0.20/threshold0.5。
seed1/2现已完整结束，四组训练均exit0/240 epochs/13950 updates/skipped0；自动融合因全表与原
batch64 sigmoid的细微浮点差异导致anchor指标校验失败，原launcher exit1记录保留。已按原batch64
严格重建六个run所有task指标，并保持原固定融合计算不变，在独立analysis_recovery产物中完成汇总。
融合final mAP为`32.8263 ± 0.4025`，full为`32.1562 ± 0.3701`；配对增益
`+0.7307/+0.5981/+0.6815`，均值`+0.6701 ± 0.0670`。24个seed×task mAP差值均正。
task6 Sadness/Suffering平均提高`1.6915/3.5961`，Sensitivity下降`0.0333`；forgetting平均恶化
`0.0519`。70个结果/score/log/状态文件已同步并通过分组SHA校验，详见
`output/emotic_track_a_dual_view_seed_confirmation/20260903_174938/analysis.md`。
上述结果分析轮没有新训练；当前开发轮开始通用修复及validation对照。Automatic Upload副本已逐文件哈希校验、
备份到`/mnt/haoyuan/workspace/git-sync-backup-dual-view-seed12-DbO8J9xs`并恢复primary clean。
test-only工作树保持原样，未被本轮同步、分析或实验修改。以下旧实验条目作为历史记录保留。

## 项目目标

本仓库基于 MULTI-LANE 官方实现：

> "Less is more: Summarizing Patch Tokens for efficient Multi-Label Class-Incremental Learning (MULTI-LANE)", CoLLAs 2024。

当前项目方向是在 MULTI-LANE 基础上做 CLIP 相关多标签类增量学习实验，重点数据集为
EMOTIC。当前工作分支以最初的 `feature/clip-vit-b16` 代码为基线；后续
`clip_taskCLS_text`、DDP v1 / Progressive Confidence Decoupling (PCD) 改造仍完整保留在
对应远端功能分支和迁移安全备份中，并未丢失。

## 开发与运行环境

- 本地 macOS 项目路径：`/Users/denghaoyuan/workspace/MyCode/multi-lane-main`。
- 服务器项目路径：`/mnt/haoyuan/workspace/multi-lane-main`。
- 本地和服务器分别维护独立 `.git`，共同跟踪
  `git@github.com:denghy12/multi-lane.git`；Git 负责受控代码同步。
- PyCharm Automatic Upload 按规则必须关闭；此前实际仍多次上传文档，不能仅凭默认配置认定已关闭。
  `.git/` 永远不得通过 SFTP 同步。
- 当前Track-A实验使用服务器`ddp`环境；历史实验曾使用`multilane`。
- 数据集优先使用 `./datasets/`。
- 实验日志写入 `./logs/`。
- 实验输出写入 `./output/`。

## Git 架构与迁移状态

- 2026-08-11 已完成从“服务器单边 Git + SFTP 代码同步”到“两端独立 Git 工作树”的迁移。
- 两端主工作树共同跟踪 `origin/fix/independent-git-worktrees`；该分支从
  `feature/clip-vit-b16@0b591388da2f9efa2e9157a00c64d1b3d68d5c38` 创建，迁移文档
  提交不改变该业务代码基线。
- 迁移前服务器 HEAD `b984688` 已由远端分支
  `backup/pre-local-git-migration-20260811-1145` 保护；同一提交也仍存在于
  `origin/feature/emotic-ddp-semantic-tau2`。
- 完整 Git bundle、stash、patch、状态清单和未跟踪业务文件备份位于服务器：
  `/mnt/haoyuan/workspace/git-migration-backups/multi-lane-main-20260811-1145/`。
- 恢复完整仓库时应在新目录执行
  `git clone repository-all-refs.bundle <new-directory>`；恢复 patch 时先在其原始基线分支
  执行 `git apply --check <patch>`，确认无冲突后再 `git apply <patch>`。未跟踪文件从
  `main-untracked/` 或 `test-only-untracked/` 手动复制，禁止覆盖现有文件。
- 服务器主工作树迁移前改动保存在命名 stash（提交 `7d0366b`），本地对应改动保存在
  本地 stash（提交 `a9a4ef5`）；恢复前必须先创建专用分支并检查 patch。
- 服务器额外 worktree `/mnt/haoyuan/workspace/multi-lane-main-test-only` 保持原样，分支为
  `fix/emotic-test-only-clip-vit-b16`，其中仍有 test-only 业务改动和两个未跟踪运行脚本。
- 标准开发流程为：本地分支修改、检查、提交并 push；服务器 fetch 后切换同一分支，
  仅允许 fast-forward 更新。标准回滚流程为从旧 commit 创建恢复分支，而不是硬重置。

## 当前技术路线

### Task-lane Transformer Adapter 实验

- 新的诊断分支为 `exp/emotic-adapter-position-diagnostics`，从已完成warm-start结论的
  `5b2f791` 创建；诊断实现提交 `5766860` 已推送，本地与服务器主工作树均切到该分支。
- runner新增可选 `legacy_full_zero/current_only` loss；默认继续使用legacy，保证历史严格复现
  不变。current-only直接对当前任务5/3类logits计算BCE，去除26维零填充常数，并把原始有效
  梯度分别放大约 `26/5` 与 `26/3`；但Adam矩归一化会抵消大部分纯常数缩放，必须用完整
  seed0 validation实证选择，不能预设current-only一定提升。
- 输入预处理新增独立 `none/clip` normalization和可配置RandomResizedCrop scale；旧默认仍为
  无normalization、scale `(0.05,1.0)`。CLIP normalization使用OpenAI mean/std，crop诊断候选
  为最小面积 `0.05/0.50`，两项以2×2 disabled对照分开评估。
- 诊断流程固定为三阶段：先disabled比较legacy/current-only loss；再用选中loss做normalization
  × crop 2×2；最后以选中的disabled配置为基线，运行independent Adapter的单层零基索引
  `5/8/11`（即第6/9/12 block）。每阶段均限seed0、完整8-task、val-only、clean Git；只有中层
  改善task6 mAP、task7 final mAP和task6新类平均AP，才考虑小范围多层。
- 新增通用validation diagnostics汇总器，用于loss和预处理阶段的disabled多运行对照；它严格
  校验seed0/8-task/val-only/clean Git并输出完整曲线、汇总指标和task6三类AP，但不使用单一
  scalar自动选优，避免average mAP掩盖后期退化。
- GPU smoke入口支持显式指定零基Adapter layer indices；本轮验证计划仅在GPU2/3/4分别对
  layer `5/8/11`执行真实CLIP batch2 forward/backward、零初始化等价、梯度/冻结与路由检查，
  不读取EMOTIC、不写checkpoint，也不启动任何诊断训练。
- 服务器完整Track-A单元测试20/20通过。GPU2/3/4上的layer `5/8/11` smoke均通过：每组
  可训练参数 `788314`，零初始化Adapter与disabled路径的AMP logits最大差均为
  `6.103515625e-05`；本轮未启动loss、预处理或层位置实验。
- 第一阶段loss诊断已于2026-08-12启动：同一clean `001d8a0`、seed0、完整8-task val-only、
  Adapter disabled配置下，GPU2运行`legacy_full_zero`，GPU3运行`current_only`；batch64、
  30 epochs/task、LR0.0125、none normalization、crop `(0.05,1.0)`。启动后两组各新增约
  1.9GB显存，仍各有约14.1GB空闲；task0前5个epoch均steps84/skipped0且无OOM/NaN/异常。
- 两组均以240 epochs、13950 optimizer updates、exit code 0完成。current-only相对legacy的
  final/average mAP为`-0.645109/-0.096314`，final cF1/oF1为`-0.875881/-0.078401`；
  forgetting数值改善`0.095630`，但task6/7 mAP下降`0.757291/0.645109`。task6新类引入时
  Sadness/Sensitivity/Suffering AP变化为`-0.557096/+0.750446/-13.552041`，均值下降
  `4.452897`，因此loss选择为保留`legacy_full_zero`。
- legacy结果与上一轮clean disabled对照的8-task mAP及五项summary逐项完全一致，确认随机轨迹
  与历史行为未漂移。current-only与legacy在数学上仅相差常数项和每task整体梯度缩放；Adam
  基本抵消该缩放，所以它没有修复监督逻辑，剩余数值轨迹扰动反而损害后期Suffering。
- 第二阶段预处理诊断已启动：固定`legacy_full_zero`、Adapter disabled和其余协议，GPU2/3/4/7
  分别运行`none+crop0.05`、`clip+crop0.05`、`none+crop0.50`、`clip+crop0.50`。四组均为
  clean `001d8a0`、seed0、完整8-task val-only；首个epoch均84 steps、skipped0，每组约占
  1.94GB显存且仍有约22.1GB空闲，无OOM/NaN/异常。
- 四组均完成240 epochs/13950 updates并自动汇总。相对旧默认`none+crop0.05`，
  `clip+crop0.05`的task6/final mAP为`+0.134184/+0.211756`，average mAP`+0.098297`，
  task6新三类均值`+0.484693`；但final cF1/oF1为`-0.090485/-0.285273`，且Sadness
  `+7.019647`的同时Suffering`-5.928491`。按预先三项排序指标规则，下一阶段预处理固定为
  CLIP normalization与crop `(0.05,1.0)`，同时将Suffering列为层位置诊断硬性观察项。
- crop minimum提高至`0.50`在none/clip下分别使final mAP下降`1.318310/1.003698`，并且
  8个task mAP全部下降；虽然末轮训练loss更低，validation更差说明较弱裁剪增强导致泛化下降，
  因此淘汰crop0.50。四组21个JSON/日志文件已同步本地并逐项通过SHA-256校验。
- 第三阶段单层位置诊断已启动：固定`legacy_full_zero + clip normalization + crop(0.05,1.0)`，
  independent Adapter b64/LR4e-4/ReLU/scale0.1，GPU2/3/4分别运行zero-based layer `5/8/11`。
  三组均为clean `001d8a0`、seed0、完整8-task val-only；首两轮84 steps、skipped0，每组约
  1.94GB显存且仍有约22.1GB空闲。最终除task6/final mAP和task6三类均值外，增加Suffering
  AP不得低于同预处理disabled基线的硬性条件。
- 三层均完成240 epochs/13950 updates且无运行异常。相对同预处理disabled基线，layer5/8/11
  的task6 mAP为`+0.031871/+0.540776/-0.340454`，final mAP为
  `-0.093808/+0.380562/-0.439175`，task6新类均值为
  `-0.525884/-1.296133/-8.770622`，Suffering AP为
  `-0.528539/-2.105999/-14.799475`；没有一层通过四项硬条件，停止多层与容量扩张。
- layer8虽是aggregate最优位置，average/final mAP提升`1.013492/0.380562`，但task6旧类平均
  AP提升`0.816313`的同时新类均值下降`1.296133`；layer11更是旧类`+0.924071`、新类
  `-8.770622`。位置变化主要强化已学lane而损害后期新类可塑性，不能解决当前task-lane
  Adapter的结构问题。18个JSON/日志文件已同步本地并逐项通过SHA-256校验。
- 2026-08-12已正式收口该路线：停止layer位置扩展、多层Adapter、bottleneck扩容和Adapter深度
  增加，不再使用正式test调参。当前保留的validation基线为Adapter disabled、
  `legacy_full_zero + CLIP normalization + crop(0.05,1.0)`；三个已完成诊断tmux已关闭，活动
  诊断runner为0，日志与结果目录完整保留。后续若提出针对新类可塑性/类别不平衡的新假设，
  应另建实验分支，而不是继续扩展当前task-lane Adapter。
- 2026-08-13按用户确认开始新的Image-token Adapter方向，实验分支为
  `exp/emotic-image-token-adapter`。该模式在zero-based CLIP block 8读取冻结并经`ln_1`
  归一化的全部`CLS + patch tokens`，为每个task训练独立bottleneck32 Adapter；适配后的图像
  tokens只供对应lane的selector相似度计算与patch汇聚，不回写冻结CLIP残差流。现有
  `disabled`与`task_lane`路径保持不变。
- 用户确认时间紧，跳过validation筛选，直接运行一个seed（seed0）的完整8-task held-out test
  正式实验。固定配置为`legacy_full_zero + CLIP normalization + crop(0.05,1.0)`、30 epochs/task、
  batch64、Adam、base LR0.0125、Adapter LR4e-4、scale0.1、ReLU、independent初始化。该单seed
  结果只能作为探索性对照，不能报告三seed均值或统计显著性。
- 新实现已以`e10324f`提交并推送，服务器主工作树与本地同HEAD且clean；服务器`ddp`环境
  22/22完整单元测试通过。GPU2真实CLIP smoke通过：可训练参数`739130`，zero-up Adapter与
  runtime-disabled输出最大差`3.4332e-05`（AMP容差内），forward/backward、Adapter梯度、
  frozen visual无梯度和concat inference均正常。
- seed0 held-out test正式实验已于2026-08-13 00:45在GPU2启动，tmux为
  `mla_image_token_seed0_004500`，run ID为
  `image_token_adapter_b32_layer8_seed0_20260813_004500`，运行代码提交为`a322419`。
  task0 epoch1耗时17.7秒、loss `0.61481267`、84步且skipped0；GPU2占用约2.0GB，未出现
  OOM、NaN、Traceback或RuntimeError。实验仍在运行，不启动seed1/2。
- 用户随后要求参照本地`CODE_DDP`的ASL，在Image-token Adapter基础上直接做三组seed0正式
  test：仅selectors/prompts/head使用ASL、仅Adapter使用ASL、两者都使用ASL。新分支为
  `exp/emotic-image-token-asl-routing`，其余Image-token架构与训练协议保持不变。
- ASL公式锁定为`CODE_DDP`的`gamma_neg=9.8, gamma_pos=0, clip=0.05, eps=1e-8`、detach
  focal weight，并保持MULTI-LANE `legacy_full_zero`的26维mean reduction。混合loss采用一次
  forward后对两个不相交参数组分别求`autograd.grad`：model组为selectors/prompts/head，
  Adapter组只包含当前task的Image-token Adapter，从而保证model-ASL与adapter-ASL不是同一
  梯度的不同命名。三组均为seed0、完整8-task、30 epochs/task、held-out test，不做validation
  筛选；单seed/test直跑只作探索性结果。
- ASL实现提交`6d5430a`已推送；为避免切换GPU2正在运行的原Image-token BCE主工作树，服务器
  新建独立worktree `/mnt/haoyuan/workspace/multi-lane-main-asl-routing`并检出同一clean提交，
  test-only worktree保持原状。服务器25/25完整单元测试通过；GPU3/4/7上的
  `model_asl/adapter_asl/both_asl`真实CLIP smoke全部通过，初始等价最大差分别为
  `3.0518e-05/4.1962e-05/3.0518e-05`，可训练参数均为`739130`，无OOM或梯度/冻结异常。
- 验证记录提交`8840e96`同步后，三组正式实验于2026-08-13 01:16在tmux
  `mla_image_token_asl_seed0_011602`启动：GPU3=`model_asl`、GPU4=`adapter_asl`、
  GPU7=`both_asl`，共同时间戳`20260813_011602`。task0 epoch1均完成84步/skipped0，耗时
  16.4--16.8秒；model/Adapter objective loss分别为`0.01573/0.76665`、
  `0.61468/0.02818`、`0.01578/0.01578`，与三种路由定义一致。单卡占用约2.0--2.4GB，
  无OOM、NaN、Traceback或RuntimeError。
- 原Image-token BCE及三组ASL均已正常完成：每组8 tasks × 30 epochs，共240 epochs、13950
  optimizer updates、skipped0、launcher exit code0，config均记录clean Git。四组除loss路由
  外的数据、seed、预处理与Adapter配置逐项一致。
- Image-token BCE的final/average mAP、cF1、oF1、forgetting为
  `31.676786/38.564709/31.911654/49.231766/4.801635`。相对它，`adapter_asl`为
  `+0.742543/+0.314189/+0.247229/-0.130171/+0.022592`，是四组中final mAP最佳配置；
  task6/7 mAP分别提高`0.735797/0.742543`。
- `adapter_asl`在task6的Sadness/Sensitivity/Suffering AP分别提高
  `7.524682/0.652493/8.239046`，三类均值提高`5.472074`，且提升在task7仍保留；它通过
  Sadness与Suffering必须同时改善的方向性检查。但只有seed0且直接观察held-out test，不能
  宣称统计显著或继续据此在test上调参。
- `model_asl`使final mAP下降`1.214722`；`both_asl`虽使final mAP提高`0.522624`，两者的
  final oRecall均接近100%、oPrecision约17%，oF1分别下降`20.004362/19.356518`。根因是
  gamma-neg9.8与negative clip过度压低主模型易负样本梯度，导致logit校准在固定0.5阈值下
  偏向全正预测；mAP排序能力不能掩盖该F1失效。仅Adapter使用ASL时主模型BCE仍维持校准，
  因而没有该坍塌。
- 四组结果与日志已按24文件白名单打包，不含checkpoint。本地目录为
  `output/emotic_track_a_image_token_loss_routing_formal/image_token_bce_asl_seed0_results_20260813/`，
  本地压缩包SHA-256为`60cb61ebe7f64d639f351821834c95539bad149ad0abe6e1d3f4796a2d8df884`；
  详细对照见该目录`comparison_analysis.md`。本轮未启动任何后续实验。
- 2026-08-20开始Image-token Adapter-only ASL调参阶段，新分支为
  `exp/emotic-image-token-asl-hparam-search`。第一阶段预注册为seed0、完整8-task、30
  epochs/task、validation-only；固定主模型BCE、legacy监督、CLIP normalization、crop0.05、
  image-token layer8/b32/LR4e-4/scale0.1/ReLU/independent，仅联合搜索
  `gamma_neg={1,2,4,6,9.8}` × `clip={0,0.025,0.05,0.1}`、`gamma_pos=0`，并加入一组
  joint-BCE对照，共21组。
- 新增通用Image-token validation worker、8-GPU队列启动器和专用汇总器。汇总器严格校验
  clean Git、8 tasks、240 epochs、13950 updates、skipped0、完整预注册网格与配置一致性；
  只有task6/final mAP、Sadness、Suffering不下降且final cF1/oF1下降不超过0.5的候选才进入
  排名。新增`--no-save-checkpoints`，调参输出只保留小型JSON和日志，旧正式流程默认保存
  checkpoint的行为不变。
- 8-GPU启动器加入资源门控：每张卡必须连续两次满足空闲显存至少5000MiB且利用率不高于
  10%，检查间隔60秒，才允许执行；指定smoke卡先运行真实CLIP Adapter-ASL smoke，通过后
  各GPU独立等待并顺序执行自己的2--3组队列。这样可以在当前任务结束后自动启动，同时避免
  把调参任务叠加到繁忙GPU。
- 2026-08-20服务器GPU0--7预检时全部已有高负载进程：每卡使用约20.4--22.2GB、仅余
  1.9--3.7GB，利用率57%--91%。为避免OOM和干扰现有任务，第一阶段尚未启动，也未终止任何
  进程。Automatic Upload产生的服务器主worktree漂移已备份到
  `/mnt/haoyuan/workspace/git-sync-backup-image-token-hparam-upload-20260820`并恢复clean；
  ASL独立worktree同样保持clean。
- 第一阶段队列已进入tmux等待态，session为
  `mla_image_token_asl_hparam_s0_20260820_191924`，batch ID为
  `image_token_asl_loss_seed0_20260820_191924`。首次门控快照GPU5仅余3520MiB且利用率99%，
  因而正确保持等待；此时尚未运行GPU smoke、尚未创建任何训练run，也没有占用新增显存。
- 第一阶段最终完成18/21组；所有完整组均为240 epochs、13950 updates、skipped0，另有
  `gn4/clip0`、`gn6/clip0.025`、`gn9.8/clip0.025`在task3因非有限ASL loss主动终止，
  判为数值无效而不进入排名。不是OOM，当前GPU0--7均已释放。
- 严格汇总按预先硬门槛选出`adapter_asl_gn9p8_clip0p05`。相对同轨迹joint-BCE validation，
  其final/average mAP提高`0.709193/0.922159`，final cF1/oF1提高
  `0.686412/0.430169`，task6 mAP提高`0.695724`；8个task的mAP均有改善。
- 最优配置task6 Sadness/Sensitivity/Suffering变化为
  `+1.404916/-0.530427/+8.675063`，三类均值提高`3.183184`。它解决了本阶段硬性关注的
  Suffering方向，但未改善Sensitivity；forgetting由`0.940729`变为`1.017189`，恶化
  `0.076460`，因此不能宣称已解决遗忘或所有稀有新类。
- 唯一另一组全门槛合格配置为`gn9.8/clip0`，其final mAP提高`0.526062`，但cF1、forgetting
  与Suffering均弱于赢家。此前held-out test探索恰好使用同一赢家参数，final mAP与Suffering
  同方向改善；由于test已被观察，仍不能把它当作调参后的未触碰最终检验。
- 结果已按107文件白名单打包并同步本地，含18组JSON/日志和失败日志，不含checkpoint；
  压缩包SHA-256为`90e0ea0817ec0ea266e72f3961a58e4f2abe89603c31f4755ef91c8ad0ab7684`，
  详细报告位于本地结果目录`analysis.md`。服务器failure-aware汇总实现完整单测29/29通过。
- 当前没有活动实验。由于赢家`gamma_neg=9.8`仍位于预注册搜索上边界，下一阶段若获确认，
  应先用seed0完整8-task val-only做`gamma_neg={8,9.8,12,16}` ×
  `clip={0.0375,0.05,0.075}`局部边界确认（复用已有9.8/0.05，共11个新运行），得到内部最优
  后才搜索gamma-pos；不得直接启动新test。
- 失败日志进一步表明三组均在task3约2000次连续更新后开始出现AMP GradScaler跳步，恰好接近
  默认loss scale增长区间；随后跳步逐渐增多并出现非有限logits/loss。因此稳定版不用特殊LR
  掩盖失败，而是让joint-BCE与全部12个局部ASL组合统一使用FP32，重新生成同提交对照。
- 新分支`exp/emotic-image-token-asl-stable-refine`已准备FP32 smoke、13组8-GPU启动器和
  `stable_refine_fp32`严格汇总profile。局部网格为`gamma_neg={8,9.8,12,16}` ×
  `clip={0.0375,0.05,0.075}`、gamma-pos0；由于精度协议变化，旧9.8/0.05不再复用，需重跑
  12个ASL加1个joint-BCE。runner额外在ASL入口显式检查logits/targets有限性，便于区分上游
  NaN与loss公式异常；历史AMP入口默认行为保持不变。
- 稳定版实现提交`3564e12`已推送并安全同步到服务器ASL独立worktree；完整Track-A单元测试
  30/30通过。GPU0真实CLIP FP32 Adapter-ASL smoke通过，可训练参数739130，零初始化Adapter
  与disabled logits最大差`1.70e-08`，梯度路由与冻结visual正常。
- 13组正式validation队列已于2026-08-21 23:14启动，batch ID为
  `image_token_asl_stable_refine_seed0_20260821_231444`，tmux为
  `mla_asl_stable_refine_s0_20260821_231444`。第一轮GPU0--7分别运行joint-BCE、gn8的三个
  clip、gn9.8的三个clip和gn12/clip0.0375；第二轮GPU0--4自动运行gn12剩余两组与gn16三组。
- 第一轮8组config均记录clean`3564e12`与`amp=false`；task0 epoch1均为84 steps、skipped0，
  单卡显存约2.8--3.0GB且仍余约21GB，无OOM、NaN、Traceback或RuntimeError。服务器ASL
  worktree在13组全部结束前不得fast-forward到后续文档提交，否则第二轮Git commit会不一致。
- FP32稳定版13/13组已完成，每组8 tasks、240 epochs、13950 updates、skipped0、exit code0；
  总计3120 epochs、181350 updates。严格汇总确认同一clean`3564e12`、`amp=false`，无OOM、
  NaN、Inf或异常，说明上一轮三个非有限loss确由AMP数值轨迹触发，FP32已解决运行稳定性。
- 但严格硬门槛没有合格赢家。FP32 joint-BCE的final/average mAP、cF1、oF1、forgetting为
  `42.164859/48.795463/37.501026/58.083137/0.832476`；12个ASL组合的final cF1全部下降、
  forgetting全部恶化，不能宣称ASL整体优于BCE。
- final mAP最高仍为`gn9.8/clip0.05`，相对FP32 BCE为
  `final mAP +0.425109 / average mAP +0.660861 / cF1 -0.635873 / oF1 +0.443694 /
  forgetting +0.058057`；task6 Sadness/Sensitivity/Suffering为
  `-2.088062/-1.408021/+6.074236`，失败Sadness与cF1门槛。
- 最接近全部门槛的`gn16/clip0.075`仅失败Sadness门槛，final/average mAP提高
  `0.362468/0.850003`，Suffering提高`6.925002`，但Sadness下降`2.326867`、forgetting
  恶化`0.213311`，按预先规则仍不得选中或据此放宽门槛。
- 81文件无checkpoint结果包已同步本地并逐文件SHA-256通过；压缩包SHA为
  `5e917f92033491bf6d281a6e9f281167434f40194dd6188cd624ac6a1f302e22`，详细报告见本地
  `image_token_asl_stable_refine_seed0_20260821_231444_results/analysis.md`。当前不启动
  gamma-pos或test，建议收口无目标的gamma扩展。
- 2026-08-22按新的结构调参计划创建`exp/emotic-image-token-structure-tuning`。第一阶段只
  诊断Image-token Adapter的单层位置，不复用Task-lane Adapter的位置结论：zero-based
  layer `0--11`分别成对运行Adapter-BCE与“主模型BCE + Adapter ASL”，并加入同轨迹
  Adapter-disabled BCE锚点，共25组。ASL固定`gamma_neg=9.8/gamma_pos=0/clip=0.05`。
- 25组统一使用FP32、seed0、完整8-task validation-only、30 epochs/task、batch64、
  `legacy_full_zero + CLIP normalization + crop(0.05,1.0)`、Image-token b32、Adapter
  LR4e-4、scale0.1、ReLU、independent初始化；不读test、不保存checkpoint。只有层位置确定后
  才允许进入bottleneck/LR搜索，后续依赖阶段不会预先排队。
- 新增8卡独立资源门控启动器：全局真实CLIP FP32 Adapter-ASL smoke使用最先空闲的任意GPU；
  每个GPU lane在每组训练前都必须连续两次满足空闲显存至少8000MiB、利用率不高于10%，默认
  间隔60秒。现有GPU0--7均被其他高负载任务占用，启动器必须保持等待且不得终止现有进程。
- 新增严格层搜索汇总器：强制25组同一clean commit/tree、完整240 epochs/13950 updates、
  skipped0、无checkpoint和配置完全一致；每层先比较BCE与disabled，再比较ASL与同层BCE。
  选择除final/task6 mAP外还要求Sadness与Suffering不降、Sensitivity/cF1/oF1下降不超过
  0.5点且forgetting不恶化；ASL候选需要同时相对同层BCE与disabled锚点通过这些门槛，防止
  只靠aggregate mAP或较弱的同层BCE掩盖task6新类退化。
- 实现提交`d63da6b`已推送并由服务器ASL独立worktree切换到同一clean HEAD；服务器完整
  Track-A单元测试33/33通过。Automatic Upload产生的服务器主worktree漂移已完整备份到
  `/mnt/haoyuan/workspace/git-sync-backup-image-token-layer-search-upload-20260822`并恢复clean，
  test-only worktree保持原有未提交状态且未被修改。
- 8卡门控队列已于2026-08-22 23:52放入tmux
  `mla_image_token_layer_s0_20260822_235242`，batch ID为
  `image_token_layer_search_seed0_20260822_235242`。启动审计时GPU0--7空闲显存仅
  1906--4604MiB，全部低于8000MiB门槛；launcher log显示8卡均在等待，输出目录只有
  `search_manifest.tsv`，尚未执行GPU smoke、创建训练config或启动任何本批runner。
- 服务器实验worktree必须固定在`d63da6b`直至25组全部结束并汇总；后续文档提交只推送远端，
  此期间不对该worktree fast-forward。某张GPU率先连续两次满足门槛后会先执行全局smoke，
  smoke通过才创建8个独立lane，其他繁忙GPU继续各自等待。
- 25组已全部正常结束并自动汇总：每组8 tasks、240 epochs、13950 updates、skipped0、exit
  code0，总计6000 epochs与348750 updates；同一clean`d63da6b`，无OOM、非有限数值或异常，
  无checkpoint。当前tmux已退出、无残留runner，GPU0--7均空闲。
- disabled锚点final/average mAP、cF1、oF1、forgetting为
  `41.955741/48.656124/37.493415/58.151120/0.806163`。BCE final mAP最高为layer9，
  相对disabled提高`0.402611`，但Sadness下降`1.836305`且forgetting恶化`0.216600`；
  12个BCE层的forgetting均恶化，因此没有BCE层通过硬门槛。
- ASL final mAP最高为layer3，相对disabled的final/average/task6 mAP提高
  `0.976536/0.956794/1.048385`，cF1/oF1提高`0.655264/1.155307`，但Suffering下降
  `2.695190`且forgetting恶化`0.043960`。layer7以Sadness下降换取Suffering上升；layer11
  虽同时改善Sadness/Suffering，却使Sensitivity下降`1.126123`、forgetting恶化`0.300807`。
- 严格汇总结果`eligible_bce_layers=[]`、`eligible_asl_layers=[]`，两种loss均无winner和continue
  标志。层位置没有消除task6类别间交换或遗忘，按预注册依赖关系不进入bottleneck/LR、scale、
  activation或ASL微调，也不启动新test。
- 结果已按153文件白名单打包同步本地并逐项SHA-256通过，不含checkpoint；压缩包SHA为
  `8f6d4dd4f6fa0cb9aa0f917dd6f7f971c0acde77b5742e01608142ab356e7c05`，详细报告见本地
  `output/emotic_image_token_tuning/layer_search/image_token_layer_search_seed0_20260822_235242_results/analysis.md`。
- 当前layer8 BCE与上一批相同训练数学和seed的FP32 layer8 joint-BCE相比，final/average mAP
  仍出现`-0.307112/-0.719150`的重复运行差异，且从task0 epoch1已有微小数值分叉；两次位于
  不同物理GPU。因此本批约0.1--0.4点的小幅位置收益不能视为可靠结构优势。
- 2026-08-25按用户要求继续做一次受控多层诊断，但不直接把失败硬门槛的layer3/11送入正式
  held-out test：layer3牺牲Suffering，layer11牺牲Sensitivity且forgetting显著恶化，尚不能
  判断为“预期正式效果好”。新分支为`exp/emotic-image-token-multilayer-screen`。
- 多层screen共15组、8卡两轮：同批重跑disabled锚点与single3/single11的BCE/ASL作为数值
  可重复性控制；多层结构为zero-based`[2,3]`、`[3,7]`、`[3,11]`、`[8,9]`与物理block
  8--12对应的zero-based`[7,8,9,10,11]`，每种均成对运行BCE和Adapter-ASL 9.8/0/0.05。
- 多层Adapter不是级联改写CLIP残差流：每个选定block拥有独立task-specific Adapter，只将
  该层`LN1(CLS+patch)`的适配结果用于selector匹配与patch汇聚；冻结CLIP image-token残差流
  继续原样传到下一block。5层配置每task新增`5*49952=249760`个当前可训练Adapter参数，远低于
  4090显存容量，但仍需真实CLIP多层FP32 smoke后才启动训练。
- 15组继续固定seed0、完整8-task validation-only、FP32、30 epochs/task、batch64、
  legacy+CLIP normalization+crop0.05、b32/LR4e-4/scale0.1/ReLU/independent，不读test、不存
  checkpoint。多层除原Sadness/Sensitivity/Suffering/F1/forgetting门槛外，final与task6 mAP
  还不得低于同批single3/single11中同loss最佳值，避免仅靠增加参数得到无意义小幅波动。
- 多层实现提交`976f2a1`已推送并安全同步到服务器独立实验worktree；服务器完整Track-A测试
  36/36通过。GPU0真实CLIP layers`[3,11]` FP32 Adapter-ASL smoke通过，可训练参数789082，
  zero-init与disabled logits最大差`1.7695e-08`，梯度路由和冻结visual正常。
- 15组队列已于2026-08-25 11:16启动，batch ID为
  `image_token_multilayer_screen_seed0_20260825_111638`，tmux为
  `mla_image_token_multilayer_s0_20260825_111638`。第一轮GPU0--7依次运行disabled、single3
  BCE/ASL、single11 BCE/ASL、pair2_3 BCE/ASL和pair3_7 BCE；8组task0 epoch1均完成84
  steps、skipped0，约16.0--18.0秒，无异常。
- 第一轮单卡总显存占用约2.4--3.3GB，仍余20.8GB以上，无OOM风险信号。第二轮由各GPU lane
  自动接续pair3_7 ASL、pair3_11 BCE/ASL、late8_9 BCE/ASL与late_blocks8_12 BCE/ASL；
  每组开跑前继续执行8GB/10%资源门控。实验worktree固定`976f2a1`直至15组全部结束并汇总。
- 15/15组已全部完成：每组8 tasks、240 epochs、13950 updates、skipped0、exit code0，总计
  3600 epochs与209250 updates；同一clean`976f2a1`，无OOM、NaN、Inf或异常，无checkpoint。
  tmux已退出、无残留runner，GPU0--7均空闲。
- 同批disabled锚点final/average mAP为`41.532346/48.189057`。single3 ASL仍以Suffering
  `-4.979032`换取final mAP`+0.823415`，确认不能正式test；single11 BCE本批通过全部门槛，
  final/task6 mAP`+0.753962/+0.817999`且三类均不降，但其跨批方向仍有明显波动。
- 多层唯一合格结构为zero-based`[8,9]` BCE：相对disabled的final/average/task6 mAP为
  `+0.939906/+0.844164/+1.007650`，cF1`+1.052756`，Sadness/Sensitivity/Suffering为
  `+3.473313/+2.236642/+3.889481`，forgetting改善`0.048449`。严格汇总
  `winner_bce_structure=late8_9`且`continue_with_bce=true`。
- 所有5个多层ASL相对同结构BCE的final mAP均下降`0.252--1.369`点，且没有候选通过类别/F1/
  forgetting门槛；`eligible_asl_structures=[]`。dense zero-based`[7,8,9,10,11]`也使Suffering
  下降`4.981710`、forgetting恶化`0.194592`，说明增加层数不是单调收益，停止多层ASL与dense
  后段扩展。
- `[8,9]` BCE相对同批single11 BCE仅提高final/task6 mAP`0.185944/0.189651`；上一批最佳
  single9 BCE绝对final mAP为`42.358352`，本批pair为`42.472252`，跨批只差`0.113899`且两批
  disabled自身相差`0.423396`。由于本批没有fresh single9，尚不能证明双层优于layer9单层，
  暂不启动held-out test。
- 93文件白名单结果包已同步本地并逐项SHA-256通过，无checkpoint；压缩包SHA为
  `ddd5c6c0a07702a70094f4b89cec2cf0a2ef47db5be5a2006d60630688ce2f44`。详细分析位于
  `output/emotic_image_token_tuning/multilayer_screen/image_token_multilayer_screen_seed0_20260825_111638_results/analysis.md`。
- 2026-08-25按用户确认进入最小BCE-only pair8/9复核分支
  `exp/emotic-image-token-pair89-confirmation`。只运行fresh disabled、single8、single9和
  pair`[8,9]`四组，同一提交在GPU0--3一轮完成；不再运行ASL、layer3/11或其他多层结构。
- 四组继续固定seed0、完整8-task validation-only、FP32、30 epochs/task、batch64、
  legacy+CLIP normalization+crop0.05、b32/LR4e-4/scale0.1/ReLU/independent，不读test、不存
  checkpoint。启动前使用pair`[8,9]` BCE做真实CLIP FP32 smoke，每卡连续两次满足8GB/10%
  资源门槛后才开跑。
- 严格确认规则预先固定：pair先通过相对disabled的原硬门槛；相对fresh single9还必须同时满足
  final/average/task6 mAP不降、Sadness/Sensitivity/Suffering不降、forgetting不增，final
  cF1/oF1下降不超过0.5。任一失败都不进入正式test，并推荐参数更少的fresh最佳单层。
- 确认实现提交`e50b4a3`已推送，服务器39/39完整Track-A测试通过；pair`[8,9]`真实CLIP FP32
  BCE smoke通过，可训练参数789082，zero-init最大差`1.4901161e-08`。
- 四组于2026-08-25 13:21在GPU0--3同批启动，batch ID为
  `image_token_pair89_confirmation_seed0_20260825_132139`，tmux为
  `mla_image_token_pair89_s0_20260825_132139`。disabled、single8、single9、pair8_9的task0
  epoch1均为84 steps、skipped0、12.5--14.6秒；每卡占用约2.4--2.8GB、剩余21.2GB以上，
  无OOM、NaN、Inf或异常。GPU4--7未占用，本轮没有ASL、其他多层或held-out test。
- 四组最终均完成240 epochs、13950 updates、skipped0、exit code0，无异常或checkpoint。
  disabled/single8/single9/pair的final mAP为`41.863114/42.422405/41.615440/42.350681`。
- pair相对single9的final/average/task6 mAP虽提高`0.735241/1.187716/1.020656`，但Sensitivity
  下降`1.210430`、forgetting恶化`0.216919`，且相对disabled forgetting也恶化`0.193886`；
  因此`confirmed_for_formal_test=false`，停止pair、多层、扩容和ASL，不运行正式test。
- single8相对disabled在八个task阶段的mAP均提高，final/average提高`0.559291/0.902963`且
  forgetting改善`0.093862`，但Sadness下降`5.071147`，只能作为下一轮validation探索锚点，
  不能宣称已通过方法门槛。task6仅627个训练样本而pair每task参数99904，下一方向应优先测试
  single8小容量/低Adapter LR来降低方差；若仍有类别交换，再转双视图上下文融合。
- 本批虽关闭AMP，但四组`config.json`仍记录`tf32=true`，所以此前“FP32”应准确表述为
  AMP off而非严格IEEE FP32。该设置不破坏本批同配置比较；下一轮筛选小效应前应显式
  `--no-tf32`并重跑同批fresh anchors。
- 2026-08-26用户明确后续方法固定为“主模型BCE + Image-token Adapter ASL”，不再以BCE
  Adapter作为主候选。新的阶段一分支为`exp/emotic-image-token-asl-capacity-lr`，固定zero-based
  layer8、scale0.1、ReLU、independent及ASL 9.8/0/0.05，联合搜索
  bottleneck`{8,16,32,64}` × Adapter LR`{1e-4,2e-4,4e-4}`，另加fresh disabled BCE，
  共13组、8卡自动两轮。
- 阶段一统一seed0完整8-task validation-only、30 epochs/task、batch64、legacy、CLIP
  normalization、crop0.05、AMP off、TF32 off、无checkpoint，不读取held-out test。b32/LR4e-4
  是同数值协议下的当前冠军参数锚点；候选必须同时相对disabled和该锚点保护final/average/task6
  mAP、task6三类、F1和forgetting，并至少提高0.5 final mAP才进入scale/activation阶段。
- worker新增显式`NO_TF32`路由，GPU smoke新增`--no-tf32`并报告TF32状态；新增13组资源门控
  launcher、严格汇总器和3项隔离测试。启动前先在服务器运行完整Track-A测试及b64真实CLIP
  Adapter-ASL严格FP32 smoke。
- 阶段一实现提交`94f3327`已推送并安全同步至服务器独立实验worktree，完整Track-A测试42/42
  通过。GPU1 b64最大容量真实CLIP Adapter-ASL smoke通过，明确记录`precision=fp32 tf32=off`、
  可训练参数788314、zero-init最大差`1.8626451e-08`，无冻结、梯度或数值异常。
- 13组总队列已于2026-08-26 16:49启动，batch ID为
  `image_token_asl_capacity_lr_seed0_20260826_164945`，tmux为
  `mla_image_token_asl_caplr_s0_20260826_164945`。首轮8组已全部运行到task0 epoch4--5，均为
  84 steps、skipped0，ASL loss有限；每卡约占2.8--3.0GB、仍余21GB以上，无OOM、NaN、Inf或
  异常。GPU0--4将在首组结束后自动接续剩余5组，实验worktree固定`94f3327`直至自动汇总。
- 用户确认单卡显存允许并行多进程后，没有中止已运行到task4的首轮8组；从同一`94f3327`
  创建临时detached clean worktree`/mnt/haoyuan/workspace/multi-lane-main-asl-capacity-lr-parallel`，
  将剩余5组立即放到GPU0--4。现在13组全部同时运行，GPU0--4双进程总占用约5.9--6.1GB、
  仍余约18GB；新增5组task0 epoch1均为84 steps、skipped0、ASL loss有限且无异常。
- 为后续可复现，launcher已改为默认一次启动13个进程：GPU0--4各两组、GPU5--7各一组，并以
  8GB显存门槛保护启动。当前批次仍全部记录同一实现commit/tree`94f3327`；原总launcher随后
  对已存在的第二轮目录会安全失败退出，因此本批完成后需基于13份完整产物手动运行严格汇总器。

- 阶段一13/13组现已全部完成并同步本地：每组均为seed0完整8-task validation-only、240 epochs、
  13950 updates、skipped0，AMP/TF32均关闭，无OOM、NaN、Inf、Traceback或RuntimeError；未保存
  checkpoint、未读取held-out test。结果包位于
  `output/emotic_image_token_tuning/asl_capacity_lr/image_token_asl_capacity_lr_seed0_20260826_164945_results_package_v2/`，
  压缩包为`image_token_asl_capacity_lr_seed0_20260826_164945_results_v2.tar.gz`。
- fresh disabled BCE的final/average mAP为`42.0628/48.5032`。绝对最高为bottleneck16、LR4e-4的
  Adapter-ASL：`42.5718/49.5165`，但相对同批b32/LR4e-4锚点虽有final mAP `+1.1516`，
  Sensitivity下降`2.0188`且forgetting恶化`0.0678`，不能作为合格候选；b64/LR2e-4虽有
  `42.3616` final mAP且forgetting较锚点改善，但Sensitivity仍下降`1.5427`。
- 唯一通过锚点全部单项门槛的是b32/LR1e-4，但相对fresh disabled的task6 mAP、Sadness、
  Suffering仍分别下降`0.0235/7.7775/1.1387`；严格汇总`winner_label=null`、
  `eligible_labels=[]`，不进入scale×activation，也不运行正式test。
- 结论是容量和Adapter LR没有解决ASL的类别收益交换：较大容量/较高LR偏向提高aggregate或
  Suffering，却会牺牲Sadness、Sensitivity或遗忘；低LR仅减轻部分遗忘，未稳定改善task6。
  若继续Adapter，应先做同一DataLoader/worker随机轨迹下的paired复现（disabled、b32/LR4e-4、
  b32/LR1e-4），量化独立运行约`0.64` final mAP差异；若仍不能同时保护三类与forgetting，
  则结束容量/LR调参，转向双视图融合或类别感知校准。
- 2026-08-30重新审计并同步同一batch：13组结果、严格汇总与2026-08-27分析一致。
  新增白名单归档`image_token_asl_capacity_lr_seed0_20260826_164945_results_20260830.tar.gz`，
  SHA-256为`d35c62f6f73e3ba08eadeaa6c6c171a794f54204d1c7e44151347917485863dd`；不含checkpoint。
- 2026-08-31用户将优化目标改为尽快超过历史正式test final mAP`32.4193`，允许个别
  类别、F1或forgetting退化。因此validation final/average mAP最高的b16/LR4e-4与次高
  b64/LR4e-4被选为一次性正式test候选；原严格类别门槛仅作观察指标。
- 两组于2026-08-31 00:35在GPU0/1并行启动，batch ID为
  `image_token_asl_capacity_formal_seed0_20260831_003546`，使用服务器clean`94f3327`。固定seed0、
  8 tasks×30 epochs、batch64、layer8、LR4e-4、scale0.1、ReLU、independent、主模型BCE +
  Adapter ASL 9.8/0/0.05、CLIP normalization、crop0.05、AMP/TF32 off、reporting=test。
- b64真实CLIP smoke通过；正式运行的b16/b64 task0 epoch1均为84 steps、skipped0，无数值
  或显存异常，GPU占用约3.4/3.0GB。服务器磁盘已满，本轮显式`--no-save-checkpoints`，
  避免重复产生历史每组约2.7GB的checkpoint；小型JSON与日志仍按正常路径保存。
- b16/b64正式test均已完成8 tasks、240 epochs、13950 updates、skipped0，无OOM、NaN、Inf、
  Traceback、RuntimeError或写盘错误。b16的final/average mAP为`32.0269/38.6674`，b64为
  `31.3193/38.4295`，相对历史b32冠军`32.4193/38.8789`分别下降`0.3924/0.2115`和
  `1.1000/0.4494`；本轮没有新冠军，b16明显优于b64。
- 8-task轨迹显示b16仅task0超过历史b32，task1--7均略低；b64从task4开始差距扩大，
  task6/7均低约`1.10` mAP，进一步否定扩大容量。但历史冠军是AMP/TF32 on，新运行是
  AMP/TF32 off，所以不能将所有差异只归因于bottleneck。
- 新结果已不含checkpoint打包同步本地，archive SHA-256为
  `66ef7139375d2913830bc5683f26c378506c3e2430fc7f18b47d0b9bd74d1484`。若继续冲击最高mAP，
  下一个最小对照是只b16/LR4e-4完全对齐历史冠军的AMP/TF32模式；当时尚未启动。
- 用户随后明确要求利用8张4090和单卡多进程容量，将b16 AMP/TF32-on正式test与
  b32 scale×activation 8组validation同时并行，不再等待第一步结果。为对齐目标冠军，
  8组validation也统一AMP/TF32 on，其余固定seed0、8 tasks×30 epochs、batch64、layer8、
  b32、LR4e-4、independent、主模型BCE + Adapter ASL 9.8/0/0.05、CLIP normalization、crop0.05。
- 9组于2026-08-31 11:42启动：formal batch为
  `image_token_asl_b16_amp_formal_seed0_20260831_114209`，validation batch为
  `image_token_asl_scale_activation_amp_seed0_20260831_114209`。GPU0同时运行b16 formal与scale0.025/ReLU，
  GPU1--7各一组validation；实际GPU0约5.2GB，其他卡约2.4GB，余量充足。
- 启动核验时9组均已进入task0 epoch2，每轮84 steps、skipped0，loss和Adapter loss有限，
  无OOM、NaN、Inf、Traceback、RuntimeError或写盘错误。全部显式关闭checkpoint；服务器实验
  worktree保持clean`94f3327`。
- 完成审计显示b16 AMP/TF32-on正式test完整完成240 epochs、13950 updates、skipped0，final/
  average mAP为`31.3796/38.8129`。相对历史b32冠军分别下降`1.0397/0.0660`；相对自己
  FP32运行，final mAP也下降`0.6473`。b16在task0--4略高于冠军，但task6/7分别低
  `1.0856/1.0397`，表明关键问题是后期任务容量不足，不是AMP/TF32未对齐。
- scale×activation的8组validation中5组完成全部任务；`0.1/GELU`、`0.2/ReLU`、
  `0.2/GELU`均在task3出现ASL非有限logits并主动终止，失败前已有明显skipped updates。
  三组不纳入指标排名，也不建议为追求高scale改成FP32补跑。
- 有效5组中原始`scale0.1/ReLU`同时获得最高final mAP`42.6673`、average mAP`49.2378`和
  task5--7平均mAP`44.8851`。其他完成组的final mAP低`0.5031--0.7962`；因此保留
  scale0.1/ReLU，停止这两个维度的搜索。
- 43个结果/日志文件已打包同步本地，压缩包160KB，SHA-256为
  `29c87d99ddcc868bd0c1989ec921d5c22c20a36c9a6a6c77c9d8220254241461`，不含checkpoint。下一建议是
  固定scale0.1/ReLU，在b32附近做`{24,28,32,40}` × LR`{3e-4,4e-4}` 8组validation。
- 用户随后明确以最快获得最高test mAP为目标，由于val与test单组均约50分钟，授权跳过
  validation并直接并行8组seed0 held-out test。新批次为
  `image_token_asl_local_capacity_lr_amp_formal_seed0_20260831_124751`，搜索bottleneck
  `{24,28,32,40}` × LR`{3e-4,4e-4}`，GPU0--7各一组。
- 8组固定layer8、scale0.1、ReLU、independent、主模型BCE + Adapter ASL 9.8/0/0.05、
  seed0、8 tasks×30 epochs、batch64、CLIP normalization、crop0.05、AMP/TF32 on、reporting=test、
  无checkpoint；b32/LR4e-4是同批冠军锚点。
- 启动时GPU已有其他任务，每卡仍余8.6--11.8GB；本实验另占约2.4--3.0GB，没有停止或
  改动其他进程。启动后每卡仍余6.2GB以上；8组均已到task0 epoch3--4、84 steps、skipped0，
  loss有限，无OOM、NaN、Inf、Traceback、RuntimeError或写盘错误；实验worktree保持clean`94f3327`。
- 8组局部容量/LR正式test均已完成8 tasks、240 epochs、13950 updates、skipped0，无数值、显存或
  写盘异常。同批b32/LR4e-4的final/average/cF1/oF1/forgetting及8-task曲线与2026-08-13历史
  冠军完全一致，final mAP仍为`32.4193`；这证明管线精确可复现。
- 最接近候选b24/LR3e-4的final/average mAP为`32.2492/39.1457`，相对冠军为
  `-0.1702/+0.2668`，task5--7平均mAP也略高`0.0104`。但它在task6类别组均AP低`3.5030`，
  其中Suffering/Sadness低`8.2892/2.8459`，因而最终mAP未胜出。
- 其余按final mAP依次为b28/LR4e-4`32.1666`、b32/LR3e-4`32.1172`、b40/LR4e-4
  `31.9602`、b28/LR3e-4`31.8790`、b24/LR4e-4`31.2931`、b40/LR3e-4`31.1764`。
  容量与LR有强交互，统一超参网格已没有稳定超过b32/LR4e-4的趋势。
- 41个结果/日志文件已打包同步本地，压缩包180KB，SHA-256为
  `acc4e0682ecc6ff170dc92e1663dafb4d94e97cc5aa7d56c03696b440dc1a978`，不含checkpoint。下一方向应在
  b32结构上局部微调ASL，或利用Adapter按任务独立的特性实现task-dependent容量/LR。
- 2026-09-01完成此前只做过validation的Image-token层位置正式test补测。候选为单层
  zero-based`1/2/3/4/5/7/11`与多层`[2,3]`，其余固定b32/LR4e-4/scale0.1/ReLU、
  主模型BCE + Adapter ASL 9.8/0/0.05、AMP/TF32 on。single1/2/3/4/5/11完整完成且
  skipped0；single7在task3因非有限ASL logits失败；pair`[2,3]`虽完成但task3跳过91次更新。
- single1的final/average mAP为`32.5365/39.1445`，相对精确复现的layer8冠军提高
  `0.1172/0.2656`；cF1/oF1提高`0.4167/0.2811`，forgetting降低`0.0934`。8个task mAP
  均为正增益，主要来自task4/5的`+0.5355/+0.6315`，因此layer1成为当前探索性正式冠军。
- 其余完整候选final mAP依次为single4`32.0577`、single5`31.9281`、single2`31.9014`、
  single3`31.3633`、single11`31.0015`、pair`[2,3]``30.8747`，均未超过旧冠军。
  single1仍存在类别交换，最终Suffering/Sadness分别低约`7.0468/4.9255` AP；当前只追总mAP，
  因而不据此否决。
- 旧层搜索为AMP off，而本轮正式test为AMP on；6个可配对单层的validation/test final mAP
  Pearson相关仅`-0.273`。layer3从validation第一变为test较差，说明旧validation排序不能
  直接外推AMP test。新冠军只高`0.1172`且从多组test筛选，属于探索性小效应，不能宣称显著。
- 39个JSON/日志文件已同步本地且无checkpoint；192KB压缩包SHA-256为
  `d8e22c7c8cab09af697ce9c705530af5446c7de51b168d2b3049037cf46380c4`。详细分析见
  `output/emotic_track_a_image_token_asl_layer_formal/image_token_asl_layer_formal_seed0_20260831_154234/analysis.md`。
- 用户随后要求并行推进三条正式test路线，批次为
  `image_token_asl_layer1_local_multilayer_formal_seed0_20260901_100337`。共同固定EMOTIC seed0、
  8 tasks×30 epochs、batch64、主模型BCE、Adapter ASL 9.8/0/0.05、ReLU、independent、
  CLIP normalization、crop0.05、TF32 on、reporting=test、无checkpoint。
- single7补测固定layer7/b32/LR4e-4/scale0.1并使用FP32。layer1局部搜索使用AMP，运行
  b24/b28/b32/b40与LR3e-4/4e-4的7个尚未完成组合，复用已完成的b32/LR4e-4作为冠军锚点。
- 多层7组均使用FP32：容量与残差强度双归一化的`[0,1]/[1,2]/[1,4]/[1,8]`
  （每层b16/scale0.05）；`[1,2]` b32/scale0.05容量控制；`[1,2]` b16/scale0.1强度控制；
  `[0,1,2]` b12/scale1/30三层归一化。该设计区分分布到多层、参数翻倍和残差介入增强。
- FP32/TF32-on smoke因TF32重复前向差异约`1.1e-5--2.2e-5`超过纯FP32严格容差；改用
  FP32/TF32-off做结构不变量验证后，single7及所有代表性双层/三层均通过，最大初始差约
  `6.52e-8`。正式训练仍按计划保持TF32 on并由非有限检查兜底。
- 15组在clean`94f3327`上同时启动；GPU0--6各两组、GPU7一组。全部已生成config并进入task0，
  每卡总显存约2.6--5.5GB、最低仍余18.6GB，启动核验无OOM、非有限值或Traceback。
- 首批15组随后全部完成240 epochs、13950 updates且无异常。layer1局部7组均未超过single1
  b32/LR4e-4冠军；最佳为b32/LR3e-4的`32.1281`。single7 FP32为`31.7931`，补测未取胜。
- 首批多层最佳为`[1,2]` b16/scale0.05，final mAP`32.3233`，仍低冠军`0.2132`；其次
  `[1,4]` b16/scale0.05为`32.2490`。已有`[1,2]` b32/scale0.05仅`31.7764`，初步显示
  多层增大容量反而退化。
- 按用户要求继续补齐每层b32多层容量上界：`[0,1]/[1,4]/[1,8]` scale0.05、
  `[0,1,2]` scale1/30，以及`[1,2]` scale0.1，共5组FP32/TF32-on正式test。三层b32
  FP32/TF32-off严格smoke通过，初始最大差`1.49e-8`；5组已在GPU0--4启动，仍无checkpoint。
- 首批15组的75个JSON/日志文件已单独打包同步本地，328KB archive在两端SHA-256均为
  `b6eb43e335ec0031f36d022ac701ff80aba0f78c29be27af393e906221169cbb`，不含正在运行的5组
  b32目录和任何checkpoint。完整分析位于
  `output/emotic_track_a_image_token_asl_layer1_multilayer_formal/20260901_100337_initial15/analysis.md`。
- 首批结论已收口：layer1 b32/LR4e-4是尖锐局部最优；归一化多层最佳`[1,2]` b16/s0.05
  在8个task上仍全部低于single1；single7 FP32在task6/7下降`0.7912/0.7434`。追加5组只作为
  每层b32容量上界证据，不改变当前冠军或继续扩大结构的优先级。
- 追加5组每层b32全部完成240 epochs、13950 updates、skipped0。最佳`[1,4]` b32/s0.05
  final mAP`32.2213`，低冠军`0.3152`；其余`[0,1]`、三层`[0,1,2]`、`[1,8]`、
  `[1,2]` b32/s0.1分别为`32.0605/31.9493/31.7306/31.6235`。
- 与小容量对应组相比，b32对`[0,1]`和三层分别提高`0.1816/0.1629`，对`[1,4]`近似持平，
  对`[1,8]`和`[1,2]` s0.1分别下降`0.3211/0.1307`。容量效应无稳定方向，且没有一组
  超过多层最佳`[1,2]` b16/s0.05或single1冠军；多层与容量扩张正式收口。
- 新增5组25个小文件已同步本地，无checkpoint；112KB archive两端SHA-256为
  `72995ac436e75d0f9d51eff3da2c0c1c0823cbc8051b47c4b13d3b7e8eb37698`。分析位于
  `output/emotic_track_a_image_token_asl_layer1_multilayer_formal/20260901_100337_b32_extension5/analysis.md`。
- 用户因validation与test耗时相近，明确要求layer1阶段一8组直接运行seed0完整held-out test。
  批次`image_token_asl_layer1_lr_scale_formal_seed0_20260901_171236`固定layer1/b32/ReLU/
  independent、主模型BCE + Adapter ASL 9.8/0/0.05、CLIP normalization、crop0.05、
  AMP/TF32 on、无checkpoint；联合测试LR4e-4×scale0.075/0.1/0.125、LR5e-4×三种scale，
  以及LR6e-4×scale0.075/0.1，共8组。
- 启动前GPU0--7全空闲、无残留runner，服务器实验worktree为clean`94f3327`；GPU0--7各一组。
  8组均已生成config并进入初始化，每卡约1.8--2.5GB、仍余21.6GB以上，无启动异常。
- 阶段一8组均完成240 epochs、13950 updates、skipped0。同批LR4e-4/scale0.1精确复现
  历史single1冠军`32.5365`并保持final mAP第一；次优LR5e-4/scale0.075为`32.3851`，虽
  average mAP高`0.1017`，但task5--7转负、final低`0.1514`。LR6e-4两组至少低`0.4977`，
  不向7e-4扩展；阶段二固定LR4e-4/scale0.1。
- 阶段一40个JSON/日志小文件已同步且无checkpoint；180KB archive SHA-256为
  `403004fba2f2244dc9c1f630c1f1490f89cc256dfe734d808a9cda64a941bc89`。分析位于
  `output/emotic_track_a_image_token_asl_layer1_lr_scale_formal/20260901_171236/analysis.md`。
- 阶段二批次`image_token_asl_layer1_asl_local_formal_seed0_20260901_182542`直接运行8组正式
  test：锚点9.8/0/0.05；gamma-neg 8/12；clip 0.0375/0.075；gamma-pos 0.25/0.5/1.0。
  其余固定layer1/b32/LR4e-4/scale0.1/ReLU/AMP+TF32、无checkpoint，GPU0--7各一组。
- 2026-08-31经用户明确批准，已删除8个明确失败/中止实验的`checkpoints/`目录，保留其配置、
  日志、指标和父目录，实际释放`6796956 KiB`（约6.48 GiB）。删除前再次验证与当前
  Python训练进程无关；删除后8个目标均不存在，b16/b64正式test tmux仍正常。ext4普通
  `df`仍显示100%/非root可用为0，包含预留块的实际空闲约139.3 GiB。

- 当前实验分支为 `exp/emotic-multilane-transformer-adapter`，起点是已严格复现注册结果的
  `ce7d9a0`；严格复现分支保持冻结。
- Adapter 只作用于 MULTI-LANE 的 task lane tokens，不修改共享 CLIP image tokens；默认
  放在第 12 个视觉 block（Python 索引 11），与冻结 MLP 并联：
  `MLP(LN2(x)) + 0.1 * Up(ReLU(Down(LN2(x))))`。
- 每个 task/layer 使用独立、预分配的 Adapter；进入新任务时只解冻当前任务 Adapter，
  旧任务与未来任务 Adapter 均冻结，concat inference 按 lane id 路由，因此不需要 task
  oracle，也不会覆盖旧任务 Adapter。
- 上投影权重和偏置全零初始化，启用 Adapter 的初始 forward 应与原 MULTI-LANE 完全一致；
  `--adapter-mode disabled` 是默认值，原正式 launcher 不传任何新参数，保持旧训练计算路径。
- 阶段 0 新增 bottleneck、layer、residual scale、activation 和独立 Adapter LR 配置，并增加
  `--max-tasks 1 --reporting-split val` 的 task0 验证集筛选能力；该模式不会构造或读取 test
  split，避免用测试集选超参数。
- 首轮候选固定为 layer 11、ReLU、scale 0.1，对 bottleneck `32/64` 与 Adapter LR
  `1e-4/4e-4` 做 seed0 task0 validation screen；尚未启动任何训练。
- 服务器 8/8 单元测试通过；原基线 GPU smoke 仍为 `689178` 个可训练参数。真实 CLIP
  Adapter 诊断确认零初始化残差非零元素严格为 0；两次独立 GPU forward 的 AMP 最大数值差
  为 `6.1035e-5`、FP32 最大差为 `1.4901e-8`，因此 GPU smoke 使用 `1e-4` 容差，同时 CPU
  单测继续要求逐 bit 相等。
- 修正后的 Adapter GPU1 smoke 已通过：bottleneck64 单层当前任务可训练参数为
  `788314 = 689178 + 99136`，零初始化真实 CLIP AMP logits 最大差为 `3.0518e-5`。该验证
  只执行 batch2 forward/backward，没有加载 EMOTIC 或启动训练。
- task0 validation screen 已于 2026-08-11 15:30 启动，batch ID 为
  `task_lane_adapter_task0_seed0_20260811_153033`。四组 bottleneck `32/64` × Adapter LR
  `1e-4/4e-4` 分别运行在 GPU 1/2/3/4；均使用 seed0、30 epochs、batch64、base LR
  0.0125、val-only。四组均完成 30 epochs/2520 updates、skipped 0，val mAP 依次为
  `56.792729/58.974777/57.720757/59.697275`；相对 seed0 基线 `57.339154` 的增益为
  `-0.546425/+1.635623/+0.381603/+2.358121`，因此只晋级 b64/lr4e-4。
- b64/lr4e-4 的 task0 三种子确认已启动：复用 screen 的 seed0 结果，seed1/2 分别在 GPU1/2
  运行，run ID 前缀为 `task_lane_adapter_task0_confirm_b64_lr4e4_20260811_155343`。两组在停止
  信号到达前已正常完成，seed1/2 val mAP 为 `59.329355/56.178599`，相对各自基线均提升。
  按老师意见，后续不再把额外 task0 多 seed 确认作为正式实验前置条件。
- 新增 b128/lr4e-4 seed0 task0 val screen，GPU3、30 epochs，其每任务 Adapter 参数为
  `197504`、当前总可训练参数 `886682`。其 val mAP 为 `56.824802`，比 b64 的
  `59.697275` 低 `2.872474`，因此淘汰 b128，正式配置确定为 b64/lr4e-4。
- 正式三种子实验 `multi_lane_task_lane_adapter_b64_lr4e4_seed012_20260811_160927` 已在
  GPU1/2/3 启动，对应 seed0/1/2。配置为完整 8 tasks、30 epochs/task、batch64、base
  LR0.0125、Adapter LR4e-4、b64/layer11/ReLU/scale0.1、AMP/TF32、held-out test、阈值0.5；
  运行提交固定为 clean `6e8b15d`。三组均完成 240 epochs/8 tasks、skipped0、exit code0。
- Adapter 三种子均值为 final mAP `31.128461`、final cF1 `31.994054`、final oF1
  `48.878881`、average mAP `38.599579`、forgetting `4.869595`。相对无 Adapter 严格复现
  分别变化 `-0.171025/+0.182944/-0.230322/+0.601003/+0.081138`；forgetting 越低越好，
  因而当前 Adapter 提高了阶段平均 mAP 和 cF1，但没有提高最终 mAP/oF1/forgetting。
- 正式结果已生成无 checkpoint 的17文件白名单压缩包，SHA-256
  `16e0a9fcf9dc7d66dbf8ac5ba0a681539a400fdcf0f53916bd122071818946e1`，并下载、校验、解压到
  本地 `./output/emotic_track_a_adapter/multi_lane_task_lane_adapter_b64_lr4e4_seed012_20260811_160927/`。
- 逐 task 诊断表明不是运行失败：test mAP 在 task0–5 均高于基线，但 task6/7 转为
  `-0.233741/-0.171025`；task6 新引入三类的平均 AP 在引入时下降 `4.514579`，主要来自
  Sadness `-6.289815` 和 Suffering `-7.842116`，而不是训练后覆盖旧 lane。
- Adapter 每个新任务独立随机初始化且不继承上一任务；task6 训练 view 只有627样本、
  10 updates/epoch、总计300 updates，其最终 up-weight norm `2.494252` 也是8个 task中最低。
  所有 task 的训练 BCE 都更低，但 task3/5/6/7 val mAP 更低，说明当前 BCE/零起点 Adapter
  在低数据后期任务上出现目标错配或欠适应，而非数值爆炸。
- 当前实现还存在严格对照混杂：Adapter Bank 在 DataLoader 创建前消耗全局 PyTorch RNG，
  导致同 seed 的 Adapter 与基线、不同 bottleneck 之间使用不同 shuffle/augmentation 随机
  序列。三种子同向结果仍说明权衡具有一致性，但下一轮必须先隔离 Adapter 初始化 RNG，
  再评估方法本身。
- 当前版本已增加 `independent/copy_previous` 两种 task 初始化策略；warm-start 模式在新
  task 激活时复制上一 task Adapter 的完整参数，再仅解冻当前副本，旧 Adapter 继续冻结。
  默认仍为 `independent`，保证上一轮实验配置可复现。
- Adapter Bank 构造已放入独立 torch RNG context，构造后恢复全局 RNG state；新增单元测试
  对比 disabled/adapter 模型构造后的 RNG state。新增 seed0 完整8-task val-only入口
  `run_multilane_track_a_adapter_full_val.sh`，固定不读取test。实现提交 `313618c` 已推送并在
  服务器 fast-forward 同步；服务器10/10单元测试及GPU1 `copy_previous` Adapter smoke均
  通过。seed0完整8-task val-only warm-start已在GPU1完成，run ID为
  `task_lane_adapter_full_val_seed0_b64_lr0.0004_copy_previous_20260811_174404`；不读取test，
  GPU2的同seed/同配置clean disabled val-only配对对照
  `multi_lane_disabled_full_val_seed0_paired_clean_20260811_174847`也已完成。尚未启动新的正式
  test实验。
- 配对validation表明warm-start在task0–5 mAP均提升，但task6/7分别下降
  `0.334822/0.448594`；task6新类平均AP下降 `6.165031`，Sadness/Suffering分别下降
  `8.788894/10.703310`。average mAP虽提升 `1.021565`，final cF1提升 `0.482067`且forgetting
  改善 `0.079821`，但final mAP和oF1分别下降 `0.448594/0.770218`。
- 按实验前固定判定规则，task6 mAP、task7/final mAP、task6新类平均AP三项继续条件均失败。
  当前task-lane Adapter不适合解决MULTI-LANE后期低数据任务问题，停止继续扩大bottleneck或
  增加层数；结果保留为方法消融，不再使用正式test调参。
- 配对分析实现以 `3d7c5aa` 提交推送并在服务器同步，13/13单元测试通过。训练history表明
  warm-start在所有task的最终BCE更低，但新类平均AP从task3开始多数下降，task6降幅最大。
  task6仅300次更新，最终Adapter与task5余弦相似度 `0.9841`；连续复制使Adapter范数从task0
  `12.3918`累积至task6 `17.8840`。结合selectors/prompts本已复制，问题是重复继承造成的
  prior-task偏置和低数据可塑性不足，而非初始化RNG或单纯容量不足。

### 当前仓库内的 EMOTIC Track-A 严格复现

- 新增 `multi_lane/track_a/`，在当前仓库内实现目标 benchmark 使用的冻结 OpenAI
  CLIP ViT-B/16 MULTI-LANE 路径；历史 `clip_vit_b16_patch` 和 `main.py` 默认行为不变。
- OpenAI CLIP checkpoint 固定为 SHA-256
  `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`；加载器不依赖
  DDP worktree 或运行时网络下载。
- Track-A 模型保留 10 selectors、10 组逐层 K/V prompts、前 5 层 prompt、
  drop-and-replace、上一任务 slice 初始化、共享 512 维 projection 后分类器和 concat
  inference；可训练参数应严格为 `689178`。
- 冻结协议为 EMOTIC B5-C3、8 tasks、30 epochs/task、seed 0/1/2、batch 64、
  Adam LR 0.0125、每任务重置 cosine scheduler、AMP/TF32、held-out test、固定阈值 0.5。
- 三种子 launcher 先运行 GPU smoke，再在 GPU 0/1/2 并行运行；日志进入
  `./logs/emotic_track_a/`，项目汇总进入 `./output/emotic_track_a/`，完整产物进入服务器
  `emotic_benchmark_runs`。
- 目标注册结果 final mAP/cF1/oF1/average mAP/forgetting 为
  `31.2995/31.8111/49.1092/37.9986/4.7885`。
- 服务器预检已通过：4/4 单元测试通过；当前 loader 与目标 loader 的 152 个视觉权重及
  同输入输出最大误差均为 `0.0`；GPU forward/backward smoke 通过，可训练参数严格为
  `689178`，冻结视觉塔没有梯度。
- 正式实验 `multi_lane_main_track_a_seed012_20260811_132448` 已在 tmux
  `emotic_multilane_track_a_seed012` 完成，seed 0/1/2 分别使用 GPU 0/1/2。最终五项
  三种子均值/标准差与注册实验完全一致：final mAP `31.2994855 ± 0.1410457`、final cF1
  `31.8111103 ± 0.2026319`、final oF1 `49.1092038 ± 0.1330790`、average mAP
  `37.9985757 ± 0.4824589`、forgetting `4.7884572 ± 0.0199469`。
- 已生成不含 checkpoint 的 17 文件下载包，SHA-256 为
  `d3a2f23080da5ff6bd5d0fde99c6ebb9eae1916db31b1e09e9ebb6ed5fb15dcc`，并下载、解压到
  本地 `./output/emotic_track_a/multi_lane_main_track_a_seed012_20260811_132448/`。

已提交基线：

- `clip_vit_b16_patch` 使用 `open_clip` 加载 CLIP ViT-B/16 visual transformer。
- `clip_taskCLS_text` 使用 MULTI-LANE task CLS，经 `visual_proj` 映射后与固定 CLIP text prototypes 计算 similarity。
- `main.py` 已从 dataloaders 提取类别名并传入支持 `set_class_names()` 的模型。

后续功能分支中已提交的 DDP v1 / PCD 改造（当前基线分支不包含这些实现）：

- 新增独立 `head_mode=clip_ddp`，保留旧 head 不变。
- DDP 路径不使用 MULTI-LANE selectors/task CLS 作为分类依据，而是以 class-specific prompts 为基本单位。
- 每个类别拥有 learnable positive/negative text prompts 与 positive/negative visual prompts。
- 文本侧通过 CLIP text transformer 编码 `[SOT] + learnable prompts + class name + [EOT]`。
- 视觉侧在最后 `ddp_prompt_layers` 个 CLIP visual blocks 中注入 class-specific visual prompts。
- 输出使用 `CLIP logit_scale * (s_pos - s_neg) / tau` 作为 binary softmax 的 logit；训练阶段 `tau=1`，评估阶段可启用 PCD。
- 当前 EMOTIC PCD 默认采用 `ddp_tau_max=3.0`、`ddp_gamma=0.7`。

迁移前后续分支及工作记录中的评估/诊断改动：

- `--eval` 开始支持通过 `--eval_checkpoint` / `--eval_dir` / `output_dir/checkpoints.pth` 加载 checkpoint 并只跑评估。
- DDP 评估会输出并写入 detail report：`predicted_positive/support`、micro precision/recall/F1、score/logit 分布和多阈值诊断。
- 新增 `--ddp_diagnostics` 与 `--ddp_diagnostic_thresholds`，默认诊断阈值为 `0.5 0.7 0.8 0.9`，主指标仍保持项目默认 `sigmoid(logits) > 0.8`。
- 结构核对后新增 DDP 实验开关，默认保持旧结果可复现：`--ddp_logit_scale_mode clip|none`、`--ddp_prompt_norm_mode legacy|prompted`、`--ddp_similarity_aggregation pooled_cls/patch_mean/patch_max/cls_plus_patch_max/topk_mean`、`--ddp_similarity_topk`、`--ddp_train_text_prompts`、`--ddp_train_visual_prompts`、`--ddp_prompt_polarity`。
- 2026-06-23 margin-first 排查新增 `--ddp_text_init random|same|semantic`、`--ddp_positive_text_template`、`--ddp_negative_text_template`；`semantic` 会用正/负模板前缀初始化 learnable text prompt，默认 `random` 保持旧实验可复现。
- detail report 与 DDP diagnostics 新增正/负样本拆分后的 `margin`、`ddp_prob`、`margin_gap` 和过阈值比例，用于直接判断 positive/negative prompt margin 是否真正拉开。

## 当前已知方法表现

### EMOTIC 纯 test 评估修正

- 已确认历史实验 `emotic_b5c3_alphabetical_valtest_clip_vit_b16_patch_v1` 的评估集是
  `val+test`，不是纯 test；其日志配置为 `store_model=False`，本地和服务器均未找到
  对应 checkpoint，因此这组 baseline 若要得到纯 test 指标必须重新训练。
- 新增 `--emotic_eval_splits val test|test`，默认仍为 `val test`，保证旧命令可复现；
  `--emotic_eval_splits test` 时训练集不变，只把每个 task 的评估样本限制为 test split。
- 数据构建入口现在会实际传递 `--emotic_input_mode` 和 `--emotic_eval_splits`。
- 新增 `run_emotic_b5c3_clip_vit_b16_patch_test_only_30ep.sh`：复现历史 B5-C3、
  30 epochs/task、batch256、concat head、seed0 配置，仅将评估改成纯 test，并保存
  checkpoint；现有引擎继续生成同格式 log、逐类逐任务 HTML 和 JSON。
- 历史 baseline 的权威代码起点是 `feature/clip-vit-b16@0b59138`。为避免混入 DDP
  改动，服务器使用独立 worktree `/mnt/haoyuan/workspace/multi-lane-main-test-only` 和
  分支 `fix/emotic-test-only-clip-vit-b16` 运行纯 test 重训。
- 对已经保存 checkpoint 的实验，无需重新训练；使用相同训练参数加 `--eval`、
  `--eval_checkpoint` 和 `--emotic_eval_splits test` 即可重新生成纯 test 报告。
- 数据核验：val `2397`、test `5368`、val+test `7765` 人物样本；三者均保持 26 类
  字母序，B5-C3 task sizes 为 `[5,3,3,3,3,3,3,3]`。
- B5-C3 纯 test 重训已完成：final `mAP/amAP/oF1/cF1 =
  29.9174/36.6938/45.5877/19.5187`，总耗时 `36:01`，服务器已打印 checkpoint
  保存信息；待核验并同步 HTML/JSON 后与历史 val+test 逐类对比。
- 历史 joint-training upper bound 同样没有 checkpoint，已在 GPU0 启动纯 test 重训：
  `dataset=EMOTIC,num_tasks=1,base_classes=26,epochs=30,batch_size=256`，其余训练协议
  与旧实验一致，输出名为 `emotic_upper_bound_test_clip_vit_b16_patch`。

从已同步日志确认：

- Baseline `clip_vit_b16_patch` 完整增量实验：
  - `mAP 32.8635`，`amAP 39.8831`，`oF1 47.0667`，`cF1 20.2515`，`Loss 0.4933`。
- `clip_taskCLS_text` 使用 CLIP scale 加 per-class bias：
  - `mAP 31.1848`，`amAP 37.2170`，`oF1 57.2128`，`cF1 22.7483`，`Loss 0.5715`。
- SigLIP-style global scale 完整增量实验：
  - `mAP 30.5178`，`amAP 36.3047`，`oF1 22.8700`，`cF1 11.4511`，`Loss 0.4596`。

## 重要注意事项

- `clip_ddp` 目标严格按 DDP v1 / PCD，而不是 DeCLIP v2 / AST。
- 半成品 DDP 代码已保存到 `stash@{0}: wip clip_ddp draft before clean restart`，本轮实现没有直接恢复该 stash。
- 当前实现已在服务器环境完成静态检查、配置解析、dummy forward/backward smoke 和梯度冻结检查；尚未运行 EMOTIC smoke 实验。
- 2026-06-22 VOC smoke 暴露出纯 cosine DDP logit 在 `sigmoid > 0.8` 阈值下会导致 CF1/OF1 全 0，因此已恢复 CLIP `logit_scale` 到 DDP similarity logit；重新 smoke 后 final mAP/OF1/CF1 为 71.52/64.06/62.12。
- VOC B0-C4 需要 `base_classes=0,num_tasks=5` 特殊切分，当前已修正为空 base 不再产生空 task；B0-C4 `cls + tau3/gamma0.7` 20 epoch 已完成，B10-C2 需在 B0-C4 checkpoint 复评估后按选定 PCD 配置继续跑。
- DDP 核心提交 `0f0db5f Add CLIP DDP prompt head` 和语义 prompt/诊断提交
  `19417f1 Add DDP semantic prompt diagnostics` 已推送至
  `origin/feature/clip-taskCLS-posneg-text-head`；尚未合并到 `main`。
- VOC B0-C4 20 epoch `tau_max=7,gamma=0.2` 的 final mAP/OF1/CF1 为 76.98/21.60/22.82；问题主要是 PCD 抑制过强导致 recall 极低。
- VOC B0-C4 3 epoch `tau_max=3,gamma=0.7` 诊断实验 final mAP/OF1/CF1 为 76.16/64.21/62.18；checkpoint 复评估结果与训练末尾完全一致，说明 eval-only 路径可用。
- 同一 checkpoint 关闭 PCD 后 final mAP/OF1/CF1 为 76.16/56.00/59.06；PCD off 提高 recall 但 precision 掉太多，当前 `tau_max=3,gamma=0.7` 更优。
- 同一 checkpoint PCD sweep 已完成：tau2/gamma0.7 final OF1/CF1 为 62.98/63.15，tau3/gamma0.7 为 64.21/62.18，tau5/gamma0.5 为 46.40/45.95，tau7/gamma0.2 为 20.34/23.77；当前 tau3 最均衡，tau2 可作为 macro-F1 候选。
- VOC B0-C4 3 epoch aggregation 对照已完成：mean final mAP/OF1/CF1 为 76.16/64.21/62.18，max 为 71.66/59.63/59.11，cls 为 77.77/64.05/63.88；当前 `cls` 的 mAP 和 CF1 最好，`max` 明显不如 mean/cls。
- VOC B0-C4 `cls` checkpoint PCD sweep 已完成：tau2/gamma0.7 final OF1/CF1 为 60.36/62.05，tau3/gamma0.7 为 64.05/63.88，tau5/gamma0.5 为 55.33/55.44，tau7/gamma0.2 为 36.01/39.61；固定阈值 0.8 下 `cls + tau3/gamma0.7` 是当前最佳主配置。
- VOC B0-C4 20 epoch `cls + tau3/gamma0.7` 已完成并保存 checkpoint：final mAP/amAP/OF1/CF1 为 79.79/87.39/65.70/64.75，pred/support 为 8568/7632，micro P/R/F1 为 0.621/0.697/0.657；这是当前 VOC B0-C4 最好结果。
- 当前主要差距：相对 DDP 论文 VOC B0-C4 主表仍低约 10 mAP、15 OF1、12 CF1。问题不再是 tau7 那种 recall collapse，而是 class-level calibration 和 per-class prompt 表达仍不足，尤其 chair、bicycle、sheep、diningtable、sofa、pottedplant、bottle、bird 等类别。
- 2026-06-23 结构修正已开始：`pooled_cls` 用于显式表示论文抽象中的单个 class-conditioned visual feature；`prompted` pre-norm 可让 prompt 与 image tokens 一起过 LayerNorm；`ddp_logit_scale_mode=none` 可检查严格 raw cosine DDP/PCD，`clip` 保留项目阈值兼容路径。
- VOC B0-C4 结构对照 3 epoch 已完成：`pooled_cls+prompted+raw` final mAP/OF1/CF1 为 `81.71/0/0`，证明 raw cosine 排序不差但固定阈值不兼容；`pooled_cls+prompted+clip` 为 `79.86/61.55/62.97`，高于旧 control `cls+legacy+clip` 的 `77.10/61.55/64.16`。当前结构候选更新为 `pooled_cls + prompted + clip + tau3/gamma0.7`。
- GPT5.5Thinking 独立分析已纳入当前判断：下一步优先补严格 DDP probability 评估、score dump、dense threshold/oracle threshold、CLIP mean/std normalize 和 VOC class-order 日志，再决定是否直接启动新结构 20 epoch。原因是当前 gap 更像 calibration/protocol/preprocessing 与 prompt 细节叠加，而不是 DDP 主框架缺失。
- 2026-06-23 已实现第一批 calibration 诊断：`--ddp_eval_score_mode logits|probability`、`--ddp_eval_threshold`、`--ddp_score_dump`、dense threshold/oracle threshold、`s_pos/s_neg/margin/ddp_prob/scaled_logit` 分布、`--clip_normalize_input` 和 class order JSON。默认仍是 logits 模式，旧实验行为保持。
- 2026-06-23 已在服务器启动三个 tmux 诊断实验：`voc_ddp_eval_logits_diag` on GPU0、`voc_ddp_eval_probability_diag` on GPU1、`voc_ddp_3ep_clipnorm` on GPU4。等待用户同步完整日志/输出后分析。
- 三组诊断结果已同步：strict probability final mAP/OF1/CF1 为 `79.86/46.23/51.53`，明显差于 scaled-logit `79.86/61.55/62.97`，说明 raw DDP probability 分布过度集中在 0.5 附近；CLIP normalize 3 epoch final 为 `81.57/65.06/66.61`，较 no-normalize 同结构提升 `+1.71 mAP/+3.51 OF1/+3.64 CF1`。下一步主配置应改为 `pooled_cls + prompted + clip + CLIP normalize`，优先跑 20 epoch。
- VOC B0-C4 `pooled_cls + prompted + clip + CLIP normalize` 20 epoch 已完成并保存 checkpoint：final mAP/OF1/CF1 为 `82.95/67.32/68.90`，相对旧 `cls+legacy+clip` 20 epoch 提升 `+3.16/+1.61/+4.16`。final threshold 0.9 的 micro-F1 为 `0.690`，高于主阈值 0.8 的 `0.673`，下一步应基于该 checkpoint 做 `tau/threshold` eval-only sweep。
- 2026-06-23 已开始 margin separation 结构排查：新增 semantic text prompt initialization 和 per-class positive/negative margin diagnostics；下一轮优先跑 `random` vs `semantic` 的短实验，并检查 `pos_margin_mean`、`neg_margin_mean`、`margin_gap_mean` 是否扩大。
- VOC B0-C4 3 epoch `random` vs `semantic` text init 对照已完成：semantic final mAP/OF1/CF1 为 `83.87/70.26/70.64`，优于 random 的 `82.34/66.73/67.89`；但 semantic 的 raw margin gap 从 `0.1688` 降到 `0.1356`，说明收益主要来自减少过度预测和改善 scaled-logit 阈值表现，而不是直接扩大 raw DDP margin。
- VOC B0-C4 semantic 20ep 与 branch ablation 已完成：semantic 20ep 达到当前最高 mAP `84.27`，OF1/CF1 为 `70.54/72.57`；3ep `text_frozen` 达到当前最高 OF1/CF1 `71.16/72.77`。这说明固定 semantic text anchors、主要训练 visual prompts 可能比 full text+visual 长训更适合固定阈值 F1。
- 所有 semantic/ablation 组的 raw DDP probability 仍集中在 0.5 附近，`raw_prob_pos_mean≈0.506`、`raw_prob_neg_mean≈0.495`，说明 raw margin 尺度问题仍未解决；当前好结果主要来自 CLIP logit scale 后的 calibrated logits。
- 2026-06-24 已完成 `text_frozen 20ep`、`positive-only 20ep` 及 seed1 稳定性复验：
  - `text_frozen 20ep` final `mAP/amAP/OF1/CF1=80.84/87.91/68.22/71.30`，明显低于同配置 3ep seed0 的 `82.32/89.16/71.16/72.77`；predicted positives 从 `9044` 增到 `10475`，precision 从 `0.656` 降到 `0.590`，说明长训导致过预测。
  - `positive-only 20ep` final `83.06/89.38/70.09/72.61`；相对 3ep 提升 mAP/CF1，但 OF1 下降，仍未超过 full semantic 20ep 的 mAP/OF1。
  - full semantic 3ep seed1 为 `83.68/90.18/70.60/70.85`，与 seed0 的 `83.87/90.18/70.26/70.64` 高度一致；这是当前最稳定的结构。
  - text-frozen 3ep seed1 为 `81.54/88.55/69.29/71.37`，较 seed0 回落 `0.78 mAP/1.87 OF1/1.40 CF1`，此前 seed0 的最高 F1 有明显随机性。
  - text-frozen 的 learnable 参数为 `491,520`，与论文约 `0.49M` 参数规模高度吻合，但实验不支持仅凭参数量认定该分支就是论文完整训练结构。
- 当前主结论更新为：full semantic text+visual prompts 是稳定复现主线；text-frozen 和 positive-only 保留为消融，不再作为下一轮默认主结构。下一步优先排查 20 epoch 调度与类别级过预测，尤其 `bicycle/chair/bottle/car`。
- 当前 margin 已实现“方向性分离”但没有实现“大尺度分离”：full semantic 20ep final
  `pos_margin_mean=0.0731`、`neg_margin_mean=-0.0521`、gap `0.1252`，
  正样本 margin 为正的比例 `93.4%`，负样本 margin 错误为正的比例仍有 `15.0%`；
  PCD task5 `tau=3` 后 raw probability 均值仅为 `0.5061/0.4957`。此外 random 3ep
  的 gap 更大但 mAP 更低，证明仅扩大 mean gap 不能直接提高 AP。
- 训练调度存在已确认的实现差异：配置中的 `warmup_epochs`、`warmup_lr` 和 `min_lr`
  当前没有接入实际 scheduler；`engine.py` 只创建
  `CosineAnnealingLR(optimizer, T_max=args.epochs)`，并且每个 task 无条件重建 optimizer。
  下一阶段应先与 DDP 论文/官方实现核对这些训练协议，再增加论文外 margin loss。
- 2026-06-24 已取得并核对 OpenReview supplementary 中的官方 DDP 代码。此前“严格
  DDP 应使用 raw margin 训练”的推断需要纠正：官方实现先计算每个 token 的 cosine，
  用 positive branch 的 `softmax(20 * similarity)` 作为共享 token attention，再对
  positive/negative 分支加权汇总并乘 `5`，最终 pair-logit 尺度等效为固定 `100`。
- 已新增可选官方路径：
  - `ddp_similarity_aggregation=paper_attention`；
  - train/eval scale 分离，`paper` 为固定 `100`；
  - `ddp_loss_mode=paper_sum`，等价于官方 pair-softmax BCE 求和后乘 `0.03`；
  - `ddp_optimizer_scope=continual`、`ddp_optimizer_lr=5.9e-3` 和
    `ddp_scheduler_mode=paper_multistep`；
  - `ddp_train_transform=paper`，使用 square resize、Cutout、RandAugment 和 CLIP normalize。
- 官方补充代码使用一个持续 Adam optimizer 和 `[0,20]` MultiStepLR；在当前 PyTorch
  中 scheduler 初始化后实际 LR 为 `5.9e-4`，全局 epoch 20 后为 `5.9e-5`。本项目额外
  清理非当前类别的 Adam state，以严格满足论文“旧类 prompts 冻结”的方法描述，避免
  官方代码中整张 prompt tensor 可能受到历史动量影响。
- 新官方路径已通过服务器 CPU 静态检查、attention/loss 公式等价检查、完整
  forward/backward、当前类梯度 mask、持续 optimizer 旧类不漂移和 scheduler 检查。
  `randaugment==1.0.2` 已加入 requirements，并已安装到服务器 `multilane` 环境。
- 首次启动 official random 3ep 时，`randaugment==1.0.2` 因 NumPy 1.26 删除
  `np.int` 在 DataLoader worker 中退出。`datasets.py` 已增加兼容映射并在服务器实际
  NumPy 1.26.4 环境通过完整 paper transform 测试。
- 三组 official-path 3ep 实验已完成：
  - semantic control + paper attention：`mAP/amAP/OF1/CF1 =
    84.43/90.59/74.54/70.92`；
  - official random：`86.05/91.96/59.05/52.00`；
  - official semantic：`88.03/93.32/37.94/28.77`。
- `paper_attention` 单独替换 pooled CLS 后，较旧 semantic 3ep 提升
  `+0.56 mAP/+4.28 OF1/+0.28 CF1`，证明官方 token attention 有效。
- 完整 official random 进一步将 mAP 提升至 `86.05`，margin gap 从 attention control
  的 `0.104` 提升至 `0.148`。official semantic 达到当前最高 3ep mAP `88.03`，
  距论文 B0-C4 last mAP `90.2` 仅 `2.17`，average mAP 距离 `1.48`。
- official semantic 相对旧 semantic 3ep 的主要 AP 增益包括：
  `chair +26.66`、`car +12.57`、`tvmonitor +11.00`、`pottedplant +9.87`、
  `diningtable +7.02`、`sofa +5.67`。当前主要剩余弱类为 `bottle 50.47` 和
  `chair 61.61`。
- official random/semantic 的固定阈值 F1 低不是排序崩溃，而是 B0-C4 下
  `tau_max=7,gamma=0.2` 过度压缩 confidence。official semantic threshold 0.8
  precision/recall 为 `0.985/0.235`，但同一 score dump 在 threshold 0.6 的
  micro-F1 已达 `0.796`，接近论文 OF1 `0.808`。下一步应基于服务器 checkpoint
  eval-only 复评估 `tau2/tau3`，不重新训练。
- 2026-06-24 已新增两个 official semantic 优化版运行脚本：
  `run_voc_ddp_official_semantic_tau2_3ep.sh` 和
  `run_voc_ddp_official_semantic_tau2_20ep.sh`。两者保持 official semantic recipe
  不变，只将 PCD 改为 `tau_max=2.0,gamma=0.7`，用于先恢复 fixed-threshold 0.8 下
  的 recall/F1，再观察 mAP 是否保持。脚本默认写入
  `./logs/voc_ddp_official_semantic_tau2_g07_*.log` 与
  `./output/voc_ddp_official_semantic_tau2_g07_*`，并开启 `--store_model`、
  `--ddp_score_dump true`。
- VOC B0-C4 official semantic tau2 3ep 已同步并分析：final
  `mAP/amAP/OF1/CF1 = 88.03/93.32/79.44/78.69`，pred/support `8420/7632`，
  micro P/R/F1 `0.757/0.835/0.794`。该结果与 tau7 official semantic 的 mAP 完全一致，
  但 fixed-threshold F1 从 `37.94/28.77` 恢复到 `79.44/78.69`，验证问题主要是
  PCD calibration。当前 3ep 结果已接近论文 VOC B0-C4 OF1 `80.8`，CF1 仍约低 `5` 点。
- VOC B0-C4 official semantic tau2 20ep 已同步并分析：final
  `mAP/amAP/OF1/CF1 = 88.52/93.41/72.78/76.36`。相对同配置 3ep，
  mAP/amAP 提升 `+0.50/+0.09`，raw margin gap 从 `0.1250` 提升到 `0.1411`，
  但 threshold 0.8 下 precision/recall 变为 `0.634/0.854`，出现过预测，OF1 下降
  `6.67` 点。20ep 的 global oracle 位于 threshold `0.9`，F1 `75.84`，说明 tau2
  适合 3ep，但对训练后更大的 margin 偏小；下一步应优先用现有 checkpoint
  eval-only 对照 tau `2.5/3/4`，无需重训。
- 当前 20ep 排名指标距论文 B0-C4 `last mAP 90.2 / average mAP 94.8` 分别为
  `-1.68/-1.39`；CF1 `76.36` 距论文 `76.9` 仅 `-0.54`，OF1 `72.78` 距论文
  `80.8` 仍为 `-8.02`。主要弱类仍是 `bottle 61.96`、`chair 61.45`、
  `sofa 77.13`、`pottedplant 79.00`、`diningtable 82.03`。跨任务下降尤其集中在
  `bottle -29.97 AP`、`chair -14.96`、`bicycle -10.53`、`cow -9.03`，
  表明剩余 mAP 差距还包含旧类在新任务数据分布上的泛化/校准退化。
- 2026-06-24 已将产生当前最佳 B0-C4 20ep tau2 结果的 paper-aligned DDP 实现、
  可复现实验脚本和结果记录提交并推送到
  `origin/feature/clip-taskCLS-posneg-text-head`，主提交为
  `5ac25a8 Align CLIP DDP with official training recipe`。日志、output 和 checkpoint
  未纳入 Git；无关的 `train_c100.sh` 末尾换行变化仍保留在服务器工作区。
- 2026-06-24 从父分支提交 `01c10fc` 创建
  `feature/emotic-ddp-semantic-tau2`，开始将当前最佳 official semantic tau2 20ep
  配置迁移到 Split-EMOTIC B5-C3。EMOTIC semantic prompt 前缀为：
  positive `a photo of a person clearly feeling`，negative
  `a photo of a person not feeling`；具体情感类别名由 DDP 文本编码路径追加。
- EMOTIC 正式脚本为 `run_emotic_ddp_official_semantic_tau2_20ep.sh`，使用
  `num_tasks=8,base_classes=5,epochs=20,batch_size=8`、full image 输入、
  paper attention/loss/optimizer/scheduler/transform、PCD tau2/gamma0.7，并开启
  checkpoint、score dump、class order、逐类 HTML 和 JSON detail report。
- 服务器迁移验证已通过：EMOTIC train/eval 人物样本数为 `16001/7765`，类别数为 26，
  task sizes 为 `[5,3,3,3,3,3,3,3]`；text/visual prompt shapes 分别为
  `(26,2,16,512)` 和 `(26,2,16,768)`。情感正负 prompt seed 不相同，detail report
  smoke 同时生成了同名 HTML/JSON。
- EMOTIC B5-C3 1ep real-data smoke 已在 GPU0 并行启动，tmux 为
  `ddp_emotic_tau2_smoke_gpu0`。smoke 使用完整 official semantic tau2 配置，仅将
  epochs 改为 1；启动后 GPU0 总显存约 `9.4/24.6GB`，本实验进程约 `5.2GB`，
  task0 首个 batch 已正常完成，无 OOM。
- EMOTIC 正式 30ep 配置新增脚本
  `run_emotic_ddp_official_semantic_tau2_30ep.sh`。它与历史
  `emotic_b5c3_alphabetical_valtest_clip_taskCLS_text_bias_lr001563_v1` 对齐
  Split-EMOTIC、字母序 B5-C3、full image、val+test、seed0、224 输入和每 task
  30 epochs。为对齐参考实验 batch256 且控制 DDP 显存，使用 physical batch8 与
  accumulation32，effective batch 为 256；LR/scheduler/loss 保留当前最佳 official
  DDP recipe。
- 修正了 `train_one_epoch` 的 gradient accumulation 边界：从原先第 0 个
  micro-batch 错误 step，改为每满 N 个或 epoch 最后一个 batch 才 step。普通 mean
  loss 按 N 缩放，official DDP `paper_sum` 保留求和梯度，因此 batch8×32 与一次
  batch256 的 summed loss 对齐。accumulation=1 的已有实验行为不变。
- EMOTIC B5-C3 30ep 正式实验已在 GPU0 启动，tmux 为
  `ddp_emotic_tau2_30ep_gpu0`。运行参数确认 accumulation32、pin_mem false 生效；
  task0 epoch1 已正常推进，无 OOM/NaN。启动观察时 GPU0 三个实验合计约
  `15.6/24.6GB`，本正式实验显存峰值约 `4.3GB`。
- EMOTIC B5-C3 official semantic tau2 30ep 已完成并同步：final
  `mAP/amAP/OF1/CF1 = 31.32/37.83/25.93/10.16`。相对历史 taskCLS-text-bias
  为 `+0.13/+0.61/-31.29/-12.59`，相对普通 CLIP patch baseline 为
  `-1.54/-2.05/-21.14/-10.10`。DDP 在多数任务上略高于 taskCLS-text-bias 的
  mAP，但没有超过普通 patch baseline。
- EMOTIC 最终 tau2/threshold0.8 precision/recall 为 `0.754/0.157`，明显过保守；
  同一模型 threshold0.5 的 micro-F1 为 `0.518`，per-class oracle F1 为 `0.364`，
  说明类别级 calibration 问题严重，但校准仍不足以完全追平 taskCLS-bias OF1。
- EMOTIC raw margin 分离远弱于 VOC：final positive/negative margin mean 为
  `0.0075/-0.0210`，gap `0.0285`；仅 `64.6%` 正样本 margin 为正，负样本误为正
  比例 `20.3%`。26 类中有 17 类 positive margin mean 不大于 0，`Sensitivity`
  的 class-wise margin gap 甚至为负。当前主要问题是稀有/细粒度情感判别和类别不平衡，
  不只是 PCD 阈值。
- 运行任何训练前必须先向用户说明完整实验配置并等待确认。

## 2026-09-01 Image-token Adapter layer1 ASL局部搜索结果

- 阶段二8组seed0完整held-out test已经结束并同步；固定layer1/b32/Adapter LR4e-4/
  scale0.1/ReLU，局部比较gamma-neg、gamma-pos和clip。7组为240 epochs、13950 updates、
  skipped0；gamma-pos1在task3由AMP GradScaler跳过11次update，但仍完整产出结果。
- 原ASL `gamma_neg=9.8,gamma_pos=0,clip=0.05`在final mAP`32.5365`、average mAP
  `39.1445`及8个逐task mAP上全部排名第一。第二名gamma-pos1的final mAP为`32.1476`，
  仍低`0.3889`；其他变体低`0.4191--0.8605`。
- gamma-pos0.5改善最终Sadness/Sensitivity/Suffering约`1.02/0.95/0.72 AP`，但其他类别
  损失使final mAP下降`0.5561`；gamma-neg12虽提高F1，final mAP仍下降`0.4191`。
  ASL局部搜索收口，当前冠军参数不变。
- 小结果包SHA-256为
  `c8258d3215747c4dfd7abc30c35c004e6b9196ea230d394e1a8c2ae71f665691`，不含checkpoint。
  详细分析见`output/emotic_track_a_image_token_asl_layer1_asl_local_formal/20260901_182542/analysis.md`。

## 2026-09-01 Image-token Adapter阶段三/四实现

- 新实验分支为`exp/emotic-image-token-stage34`。阶段三新增每个task独立的bottleneck配置，
  阶段四新增Adapter专属weight decay；未指定新参数时保持旧行为。
- 非统一bottleneck使用`adapter_bottleneck_dim=32`作为初始化随机轨迹参考。改变task0容量时，
  task1--7的b32 Adapter仍与uniform b32锚点获得完全相同的初始权重，避免容量与初始化漂移混杂。
- 非统一bottleneck只允许`independent`初始化；`copy_previous`因模块形状不同会在构造时明确拒绝。
  config新增逐task bottleneck与参数量列表，以及Adapter专属weight decay记录。
- 阶段三/四合并为11组seed0完整held-out test：两组task0 b24/b28其余b32，加uniform b32下
  主模型实际LR`0.010/0.0125/0.015`×Adapter weight decay`0/1e-5/1e-4`九组。
  uniform b32/LR0.0125/WD0为共用锚点；固定layer1、Adapter LR4e-4、scale0.1、ReLU、
  ASL 9.8/0/0.05、AMP/TF32 on，无checkpoint。
- 实现已提交推送为`exp/emotic-image-token-stage34@8e56b8a`，服务器独立worktree为
  `/mnt/haoyuan/workspace/multi-lane-main-stage34`。服务器21项单元测试、uniform b32与
  task0-b24两种真实CLIP Adapter-ASL GPU smoke均通过。
- 正式batch为`image_token_asl_layer1_stage34_formal_seed0_20260901_203100`。11组config均记录
  clean`8e56b8a`及正确逐task容量、实际主模型LR和Adapter weight decay；GPU0--2各两组、
  GPU3--7各一组。启动后每卡仍余约19.5--22.0GB，11组均到task0 epoch4以上、84 steps/epoch、
  skipped0，无OOM、非有限值或Traceback。
- 11组随后全部完成240 epochs、13950 updates、skipped0，没有新冠军。uniform b32、实际主模型
  LR0.0125、Adapter WD0精确复现`32.5365/39.1445`并保持final mAP第一。
- 阶段三task0 b24/b28分别把task0提高`0.5923/0.2732`，但final mAP降低`0.5427/0.4997`。
  后续Adapter初始化已与锚点对齐，退化来自task0对selectors/prompts复制轨迹的路径依赖；
  task0-only容量路线停止。
- 阶段四最接近候选为实际主模型LR0.015 + Adapter WD1e-5，final mAP`32.5023`，仅低冠军
  `0.0343`；average mAP/cF1/oF1分别高`0.5252/0.5704/0.1764`。它在task0--6逐项提高，
  仅task7低`0.0343`，成为下一轮唯一值得局部微调的方向。
- 结果小包SHA-256为`bde0e9746985cb74751cc946332b8ada3e823401a7ea5bb1db732def30fcecfd`，
  无checkpoint。详细分析见`output/emotic_track_a_image_token_stage34_formal/20260901_203100/analysis.md`。

## 2026-09-01 全局主模型LR×Adapter WD局部直接test

- 用户因validation与test耗时相近，明确要求将下一轮统一超参数局部网格直接运行完整test；
  所有结果继续标记为exploratory test-tuning，不作为无偏最终评估。
- 新分支`exp/emotic-image-token-global-lr-wd`固定Image-token layer1/b32、Adapter LR4e-4、
  scale0.1/ReLU/independent、主模型BCE + Adapter ASL 9.8/0/0.05、AMP/TF32 on。
- 搜索对所有task完全相同的实际主模型LR`0.014/0.0145/0.015/0.0155`与Adapter WD
  `3e-6/1e-5`八组，增加LR0.0125/WD0同批锚点，共9组seed0完整8-task test，无checkpoint。
- 固定更新预算与全局Adapter正则化暂不并行；它们必须等本批选定统一LR/WD后再逐阶段运行，
  避免优化器与训练预算/方法改动同时变化而无法归因。
- 实现已提交推送为`exp/emotic-image-token-global-lr-wd@4b45dd9`，服务器独立worktree为
  `/mnt/haoyuan/workspace/multi-lane-main-global-lr-wd`，21项单元测试通过。
- batch`image_token_asl_layer1_global_lr_wd_formal_seed0_20260901_224909`已排入tmux
  `image_token_global_lr_wd_20260901_224909`。启动时8卡被其他任务占用、仅余4.5--5.1GB；
  launcher要求8卡连续两次至少12GB空闲后才原子启动9组，因此当前安全等待且未创建训练进程。
- 该batch随后自动启动。8组已完整结束，均为240 epochs、13950 optimizer updates、
  skipped0。原锚点LR0.0125/WD0仍以final mAP`32.5365`暂列第一；最接近候选
  LR0.015/WD1e-5为`32.5023`，仅低`0.0343`，但average mAP/cF1/oF1分别提高
  `0.5252/0.5704/0.1764`。
- LR0.0155/WD1e-5原进程在task6开始时因GPU0被外部进程突然占用而OOM；这是显存资源冲突，
  不是ASL数值故障。已在GPU1从头补跑为`..._lr0155_wd1e5_retry1`，当前进行中。
- 已先同步8组完整结果及全部原始日志到本地；partial archive SHA-256为
  `4be9b24748df8dc32f3a4759b31157b1e44b2384b1e3c690f43b6372234356b4`，不含checkpoint。
  在补跑完成前，9组最终排名仍未封口；所有结果均属于exploratory test-tuning。
- LR0.0155/WD1e-5补跑已完整结束：240 epochs、13950 updates、skipped0，final/average mAP为
  `31.8789/39.2960`，未超过冠军且final排名第8。原锚点LR0.0125/WD0继续以`32.5365`保持第一，
  LR0.015/WD1e-5以`32.5023`保持第二。
- 9组最终小结果包SHA-256为
  `724611f09c4df5501257b92238790cb4309074571828c692eec09862767a2fba`，包含完整JSON、原始日志、
  失败诊断和clean retry日志，不含checkpoint。LR/WD局部搜索正式收口；下一优先级是固定每task
  optimizer updates的全局统一预算实验。

## 2026-09-02 Image-token Adapter训练机制三阶段并行实现

- 新实验分支为`exp/emotic-image-token-training-mechanisms`。用户要求将固定updates、Adapter输出
  正则和learnable residual gate三阶段同批并行；为保持可归因性，阶段二/三均以当前30-epoch
  冠军为锚点，不预先假设阶段一未知的最佳预算。若阶段一产生新预算，只对各阶段赢家补组合确认。
- 阶段一共8组：原30 epochs control，以及所有task统一使用成功optimizer updates
  `900/1200/1500/1800/2100/2400/2700`。update模式循环当前task数据直到精确成功步数，cosine
  scheduler按成功step推进；相同预声明规则用于全部task，不读取未来task难度。
- 阶段二共6组：冻结原结构和30-epoch预算，分别测试normalized Adapter residual ratio与adapted/
  frozen token cosine distance，目标贡献比例为Adapter ASL的`1%/3%/10%`。每task统一先用30个成功
  updates校准量级，再固定该task正则权重；规则、warm-up和目标比例对所有task相同。
- 阶段三共4组：每task独立learnable sigmoid gate，统一初始输出比例
  `0.025/0.05/0.1/0.2`，新task使用相同初始化；旧task gate随Adapter一起冻结，不会被后续task
  的optimizer动量改写。
- 三阶段去重后18组，固定seed0、Image-token layer1/b32、main LR0.0125、Adapter LR4e-4、WD0、
  ReLU/independent、main BCE + Adapter ASL9.8/0/0.05、AMP/TF32 on、完整8-task exploratory test、
  无checkpoint。8卡一次启动，每卡2--3组，启动前要求每卡连续两次至少18GB空闲。
- 本地静态编译、shell语法和diff检查已通过；本地系统Python缺少Torch/NumPy，完整单元测试与
  三种真实CLIP GPU smoke需在服务器`ddp`环境执行后才能启动正式batch。
- 实现提交已推送为`exp/emotic-image-token-training-mechanisms@2cafb04`，服务器独立worktree为
  `/mnt/haoyuan/workspace/multi-lane-main-training-mechanisms`。服务器`ddp`环境50项完整单元测试
  全部通过；control、residual10%、cosine10%与learnable-gate0.1四种真实CLIP AMP/TF32 smoke
  全部通过，trainable参数分别为739130/739130/739130/739131。
- 计划正式batch为`image_token_asl_layer1_training_mechanisms_formal_seed0_20260902_150731`；结果写
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_image_token_training_mechanisms_formal_v0.1/`，
  日志写独立实验worktree的`logs/emotic_track_a_image_token_training_mechanisms_formal/`。
- 验证上下文已follow-up提交为`5505a36`，服务器实验worktree已fast-forward并保持clean。正式batch
  已在tmux`image_token_training_mechanisms_20260902_150731`一次启动18组；全部config记录clean
  `5505a36`且矩阵字段核验正确。
- GPU0/1各3进程、GPU2--7各2进程，启动后每卡约占4.2--6.7GB，仍余17.4--19.9GB，无OOM、
  non-finite或Traceback。control task0前5个cycle的loss/LR/Adapter loss与历史冠军逐项一致。
- 六个正则组均在task0前30个成功updates校准后产生非零固定权重；1%/3%/10%的权重严格成比例，
  首cycle正则loss亦随目标比例单调增加。当前让18组继续运行，不启动其他实验。
- 18组随后全部完成，launcher退出码18/18为0；所有配置status complete、skipped0，无错误日志或
  checkpoint。固定预算组实际总updates精确等于目标×8，其他11组均为13950 updates。
- 三阶段均未超过control`32.5365`。固定updates最佳1800仅`30.8757`（-1.6608）；输出正则最佳
  residual1%为`32.0751`（-0.4614）；learnable gate最佳init0.05为`32.3397`（-0.1969）。
- 固定updates失败的根因是等epoch已经等化每样本曝光；等updates反而让1800步对应task0--7约
  `21/26/129/12/26/45/180/75`次数据遍历，同时欠训练大task3并过度重复小task2/6/7。
- 正则确实压低Adapter扰动，但所有强度均降低final，说明当前residual主要承载有效判别信号；gate0.05
  最终学习到`0.055--0.086`，仍低于固定0.1并损失后期mAP。没有阶段赢家，不运行组合实验。
- 小结果包SHA-256为`fc051087a60a293ae06824396c7981c8cbeaeb9f04a24d0cd1226981a81c003a`，
  不含checkpoint。详细分析见
  `output/emotic_track_a_image_token_training_mechanisms_formal/20260902_150731/analysis.md`。

## 2026-09-02 Image-token Adapter统一epoch搜索

- 用户确认把统一数据暴露作为最后一轮单视图参数优化，固定现有冠军全部结构、loss、优化器与
  预处理，只搜索所有task共同的`epochs/task={18,22,26,30,34,38,42,48}`。该规则不使用task
  编号、未来数据规模或已知难度，符合未知增量任务设定。
- 新分支`exp/emotic-image-token-epoch-search`固定seed0、完整8-task exploratory test、full image、
  CLIP normalization、crop0.05、Image-token layer1/b32/LR4e-4/scale0.1/ReLU/independent、main
  LR0.0125/WD0、main BCE + Adapter ASL9.8/0/0.05、batch64、per-task cosine、AMP/TF32 on、
  no-checkpoint。30 epochs作为同批锚点，只按final mAP排名并用average mAP破平。
- 新增单组epoch runner、8-GPU一组一卡原子launcher和严格汇总器。汇总器要求8组同一clean
  commit/tree、完整task0--7、每task历史长度等于声明epoch、总epochs=`8×epoch`、总updates=
  `465×epoch`、skipped0、协议字段完全一致且无checkpoint；完成后自动生成JSON和Markdown排名。
- 预声明下一步：内部epoch获胜则补其上下3个整数epoch；48获胜则扩展54/60；30保持第一则停止
  epoch搜索并进入scheduler诊断。所有直接test选择继续标记exploratory，最终需paired多seed确认。
- 实现提交`7449b30`已推送。服务器创建clean独立worktree
  `/mnt/haoyuan/workspace/multi-lane-main-epoch-search`并跟踪同名远端分支；服务器ddp环境完整53项
  单元测试通过。真实ViT-B/16 Image-token layer1/b32、Adapter-ASL、AMP/TF32 GPU smoke通过，
  trainable参数739130、初始零残差logit最大差`7.63e-05`且所有梯度有限。
- 验证上下文提交`7091da6`已推送并在服务器实验worktree ff-only同步后启动正式batch
  `image_token_asl_layer1_epoch_search_formal_seed0_20260902_171919`，tmux为
  `image_token_epoch_search_20260902_171919`。启动时8卡均余23.6GB以上，连续两次通过18GB门槛，
  一卡一组原子启动；结果写入`/mnt/haoyuan/workspace/emotic_benchmark_runs/`
  `multi_lane_image_token_epoch_search_formal_v0.1/<batch>`，日志写实验worktree的专用logs目录。
- 8份config全部记录clean`7091da6`且除epoch外固定协议一致。八组task0 cycle1均为84 steps、
  skipped0，loss`0.61478711`、Adapter loss`0.02839343`逐项相同；每组约占2.0GB，无OOM、
  non-finite、RuntimeError或Traceback。让本批继续运行，不启动重复batch。
- 8组随后全部完成，exit code全0、skipped0、无错误或checkpoint，严格自动汇总通过。30 epochs
  精确复现并以final/average mAP`32.5365/39.1445`保持第一；26 epochs为第二，final低`0.1684`，
  虽使average提高`0.0495`，但task5/6/7分别下降`0.0619/0.1539/0.1684`。
- 34和48 epochs相对30 epochs在8个task全部下降，final分别低`0.5990/0.9864`；同时末轮训练loss
  继续下降，证明延长训练主要造成泛化退化而非弥补欠拟合。按预声明规则停止epoch搜索，不补相邻
  整数epoch；下一阶段固定30 epochs进入全局统一scheduler诊断。
- 小结果包SHA-256为`460890c5b44eb2788f2254b333a3d3376e3df6a310cbc18431065537d2632f30`，
  不含checkpoint。详细分析见
  `output/emotic_track_a_image_token_epoch_search_formal/20260902_171919/analysis.md`。

## 2026-09-02 Image-token Adapter统一scheduler搜索

- 新分支`exp/emotic-image-token-scheduler-search`固定30 epochs冠军的全部数据、结构、loss、优化器、
  精度与报告协议，只比较8种对所有task统一且每task重置的scheduler：历史cosine锚点、cosine相对
  min LR 1%/10%、cosine线性warmup 5%/10%、linear、constant、multistep 60%/85%。
- scheduler同时对主模型和Adapter参数组使用同一相对倍率，避免将主模型绝对min LR错误用于Adapter。
  30 epochs下5%/10% warmup向上取整为2/3 epochs；multistep在epoch18/26以gamma0.1衰减。
  历史cosine锚点继续使用原生`CosineAnnealingLR(T_max=30)`，保持旧冠军数学路径不变。
- runner新增scheduler CLI、严格参数校验和完整config元数据；固定update预算仍只允许旧cosine，避免改变
  已有实验语义。新增LR曲线单测、单组正式runner、8-GPU原子launcher和严格汇总器；汇总器除完整
  协议外逐task逐epoch核验主模型/Adapter的当前及下一LR轨迹。
- 本批仍为seed0完整8-task held-out test、AMP/TF32 on、no-checkpoint，final mAP优先、average mAP
  破平，继续标记exploratory。若历史cosine保持第一，停止单视图scheduler路线并转双视图融合。
- 实现提交`58eb233`已推送，服务器新建clean独立worktree
  `/mnt/haoyuan/workspace/multi-lane-main-scheduler-search`。ddp环境完整60项单元测试全部通过；8种
  30-epoch主模型/Adapter LR关键点审计与预期一致。真实ViT-B/16 Image-token layer1/b32、
  Adapter-ASL、AMP/TF32 GPU smoke通过，trainable参数739130且梯度有限。
- 验证提交`7337f96`已推送并在服务器实验worktree ff-only同步。正式batch
  `image_token_asl_layer1_scheduler_search_formal_seed0_20260902_185259`已在tmux
  `image_token_scheduler_search_20260902_185259`一组一卡启动，结果写benchmark外部目录，日志写
  scheduler工作树专用logs目录。
- 8份config均记录clean`7337f96`、30 epochs、冠军固定协议和正确scheduler字段。非warmup六组
  task0 cycle1的loss/Adapter loss均为`0.61478711/0.02839343`且LR0.0125；warmup5%/10%首轮
  LR为`0.00625/0.00416667`。八组均84 steps、skipped0，每卡约2GB，无错误，继续运行。
- 8组随后全部完成并通过严格LR轨迹汇总：每组240 epochs、13950 updates、skipped0、exit code0，
  无错误或checkpoint。历史cosine以final mAP`32.5365`保持第一；multistep第二为`32.3170`，虽使
  average mAP提高`0.4074`，但final低`0.2196`。
- multistep在task0--5均提高`0.3190--1.0186`，到task6/7转为`-0.0747/-0.2196`；epoch18/26
  的强衰减对每epoch只有10/24 batches的小任务过早。constant/min-LR使尾部更新过强并过拟合，warmup
  减少早期有效更新，均明显退化。固定原cosine，按预声明规则结束单视图scheduler搜索并转双视图。
- 小结果包SHA-256为`d9d78f47ebfe5a74d1866a1d8e795043da070fb55a3940b16637803ea88e90c9`，
  不含checkpoint。详细分析见
  `output/emotic_track_a_image_token_scheduler_search_formal/20260902_185259/analysis.md`。
- 2026-09-03按用户确认进入person-only阶段，在新分支`exp/emotic-person-only-layer1`实现
  `--person-crop-margin`并将其传入train/val/test EMOTIC数据集及写入config；默认0保持旧实验兼容，
  本轮计划使用0.15。新增person-only正式脚本，固定当前冠军zero-based layer1/b32/Adapter LR4e-4、
  scale0.1/ReLU/independent、main BCE + Adapter ASL 9.8/0/0.05、main LR0.0125、30 epochs/task、
  per-task cosine eta_min0/no warmup、AMP/TF32、seed0、test reporting、无checkpoint，只改变为
  person crop并采用bbox margin0.15与人体训练crop scale0.70--1.0。实现提交`d0f8e81`已推送；
  服务器独立worktree`/mnt/haoyuan/workspace/multi-lane-main-person-only`已通过63项单测、真实
  EMOTIC数据构建和GPU0真实CLIP Adapter-ASL smoke。正式run
  `person_only_layer1_b32_asl_formal_seed0_20260903_121738`已在GPU0启动，clean commit、config和
  前4个epoch的84 steps/skipped0均核验通过，当前继续运行。
- person-only正式run现已完成并同步：240 epochs、13,950 updates、skipped0、exit0且无错误。
  final/average mAP为`28.7815/35.2444`，相对full冠军下降`3.7550/3.9001`；8个task mAP全部
  下降，最终26类AP也全部下降，task6 Sadness/Sensitivity/Suffering分别下降
  `14.5821/1.1381/11.5128`。当前person-only不能替代full，也没有类别级oracle增益。
- 数据诊断确认目标人物歧义真实存在，但当前人物预处理会破坏人体：test 5,368人物样本来自3,682
  张图，2,923样本属于多人物图；人物框绝对长宽比中位数1.561，54.14%超过1.5、27.96%超过2。
  `Resize(short=256)+CenterCrop(224)`及方形RandomResizedCrop会再次截断细长人物框。下一步若继续
  双视图，应先改为pad-to-square/letterbox保全人体并保存validation逐样本score，再判断融合。
- 本地32KB结果包`output/emotic_track_a_person_only_formal/person_only_layer1_b32_asl_formal_seed0_20260903_121738_results.tar.gz`
  包含4个JSON、日志和analysis，不含checkpoint，SHA-256为
  `15e79e5f9dc3f33500b09d65e115b96e21c85608fd420ba16547d611cc150f6a`。
- 2026-09-03从`f2b9fdf`创建`exp/emotic-dual-view-validation-fusion`，开始修正person视图并建立
  validation-only融合诊断。新增显式`letterbox`模式：bbox margin之后使用CLIP均值居中pad-to-square、
  bicubic resize 224、水平翻转和0.10强度/0.20概率ColorJitter，完全移除person分支的
  RandomResizedCrop；`legacy_crop`默认值保留历史复现。
- EMOTIC数据集新增稳定`split:path#person=index` sample ID。runner新增仅允许validation使用的逐task
  `.npz` score dump，包含sample IDs、seen-class logits和targets；离线融合器严格对齐ID/targets并验证
  dump可重算原指标，然后在全局alpha 0--1、步长0.05上比较logit与probability融合。
- 新增两卡validation脚本：GPU0为完整full冠军锚点，GPU1为letterbox person；两者固定seed0、8 tasks、
  30 epochs/task、per-task cosine eta_min0/no warmup、main LR0.0125、Image-token layer1/b32/LR4e-4、
  scale0.1/ReLU/independent、main BCE + Adapter ASL 9.8/0/0.05、AMP/TF32、无test、无checkpoint。
  Python静态编译、shell语法和diff检查已通过；当前代码尚未提交，服务器实验尚未启动。
- Automatic Upload再次把本轮9个文件写入服务器主工作树；SHA-256逐项与本地一致后已完整备份到
  `/mnt/haoyuan/workspace/git-sync-backup-dual-view-code-8ULK5BSO`并恢复服务器主工作树clean。
- 用户于2026-09-03授予后续实验执行的持续授权：用户已明确要求开始某项实验后，可直接完成实验分支
  commit/push、服务器Git-only独立worktree同步、单测/smoke及已声明的非破坏性实验启动，不再重复
  请求审批。合并main、删除产物、覆盖未提交改动、触碰test-only工作树等仍须单独确认。
- 双视图实现已作为`6ab53c8`推送。服务器独立worktree
  `/mnt/haoyuan/workspace/multi-lane-main-dual-view`保持clean并通过70项完整单测、2,397条真实val样本
  的稳定ID/letterbox/score-dump smoke及真实ViT-B/16 Adapter-ASL GPU smoke。
- validation batch`image_token_layer1_full_person_letterbox_val_seed0_20260903_134720`已在GPU0/1并行
  启动；两份config均为clean`6ab53c8`、seed0完整8-task val-only、score dump开启、checkpoint关闭。
  full与person的task0首轮均84 steps/skipped0，显存及数值状态正常；两run成功结束后launcher自动
  搜索logit/probability全局alpha并生成`fusion_summary.json`。
- 双视图validation已完成并同步。full/person均240 epochs、13,950 updates、skipped0，8份score dump
  的ID/targets逐task完全对齐。full与person final mAP为`42.3799/38.3044`；最佳为probability
  fusion alpha0.20，final/average mAP为`43.3035/50.4283`，相对full提高`0.9236/1.1631`。
- 融合在task0--7均提高mAP，最终26类有21类提高；Sadness/Suffering分别提高`3.3176/2.9992`，
  Sensitivity下降`1.0548`。alpha0.15--0.35均超过full，结果不是单点尖峰。下一步应锁定alpha0.20
  做一次seed0 held-out test，不在test上重新搜索融合权重。
- 本地完整小结果位于`output/emotic_track_a_dual_view_val/20260903_134720/`，另有不含checkpoint的
  1.6MB压缩包；其SHA-256为`c988359a9b572c0799f3b1953beadfc7ccfabafae085d126dab19561748c2d0c`。
- 2026-09-03按用户要求从validation结果提交创建`exp/emotic-dual-view-formal-test`。正式test规则在
  代码中锁定为probability fusion、full权重0.80、person权重0.20、threshold0.5；固定融合程序必须
  读取并验证原validation `fusion_summary.json`，test端没有alpha/mode/threshold搜索入口。
- runner新增显式`evaluation_score_purpose=fixed_test_fusion`门禁，只有该用途才允许held-out test
  score export；输出到独立`test_scores/`。正式脚本固定seed0、8 tasks、冠军训练协议、person
  letterbox、AMP/TF32和no-checkpoint，完成后只计算一次锁定融合并比较`32.53651921448899`冠军。
- 实现提交`c9fa74c`已推送；服务器新建clean独立worktree
  `/mnt/haoyuan/workspace/multi-lane-main-dual-view-formal-test`并通过72项完整单测、固定validation
  selection SHA/无搜索CLI检查和真实ViT-B/16 Adapter-ASL GPU smoke。
- 正式batch`image_token_layer1_full_person_letterbox_formal_test_seed0_20260903_145816`已在等待GPU释放
  后自动完成。两组均240 epochs/13,950 updates/skipped0，退出码全0，无checkpoint/错误；两组非计时
  训练记录与对应validation run逐字段完全相同。固定融合重新计算与已保存结果完全一致。
- full/person/fusion final mAP分别为`32.5365/28.7474/33.2672`；融合average mAP`40.0545`，
  cF1`32.9486`，oF1`49.5948`，forgetting`4.7478`。相对full依次提高final/average/cF1/oF1
  `0.7307/0.9100/0.3729/0.2121`，forgetting轻微恶化`0.0169`。
- 8个task的mAP/cF1/oF1全部提高，final有21/26类AP提高。task6 Sadness/Sensitivity/Suffering
  提高`0.1103/0.1351/4.4223`。新成绩是seed0双分支最佳，不是三种子均值，也不能将收益全归因于Adapter。
- 34份原始结果/NPZ/状态/日志已同步到`output/emotic_track_a_dual_view_formal_test/20260903_145816/`；
  同目录`analysis.md`记录完整审计、曲线与限制。本轮不重跑已完成实验，不使用test搜索新融合参数。

## 2026-09-03 Image-token layer1冠军的seed1/2确认

- 用户要求对当前单视图冠军补跑seed1/2，并同时检查注册MULTI-LANE baseline的seed1/2；存在且
  完整的seed必须直接复用，不能重复训练。
- 历史baseline batch`multi_lane_main_track_a_seed012_20260811_132448`已经包含完整seed0/1/2，
  三种子final mAP分别为`31.3621035/31.3983807/31.1379723`，聚合为
  `31.2994855 ± 0.1410457`，因此baseline不启动任何新run。
- 对服务器`emotic_benchmark_runs`现有165份config进行精确协议匹配后，没有找到冠军配置的
  seed1或seed2完成结果。本次复用seed0 scheduler anchor，使用同一clean commit`7337f96`、
  同一CLIP checkpoint SHA-256 `5806e77c...df416f`，只补跑seed1/2。
- 两组固定完整8-task held-out test、30 epochs/task、batch64、main LR0.0125/WD0、per-task
  cosine eta_min0/no warmup、full image/CLIP normalization/crop0.05、Image-token layer1/b32/
  LR4e-4/scale0.1/ReLU/independent、main BCE + Adapter ASL9.8/0/0.05、AMP/TF32、no-checkpoint。
- batch为`image_token_asl_layer1_formal_seed12_20260903_123014`，seed1/2分别在GPU1/2的tmux
  `multilane_imgtok_l1_s1_20260903_123014`和`multilane_imgtok_l1_s2_20260903_123014`运行；
  GPU0上的person-only保持独立。两份config全字段核验通过，task0前三轮均84 steps、skipped0，
  每卡约2.0GB且loss有限，无OOM或启动异常。
- seed1/2现已完成，exit code均为0；每组240 epochs、13,950 updates、skipped0、完整task0--7，
  配置除seed外一致，日志无OOM/non-finite/Traceback/RuntimeError且没有checkpoint。seed1/2的
  final mAP分别为`32.1347/31.7973`。
- 与既有seed0 `32.5365`聚合后，当前方案三种子final mAP为`32.1562 ± 0.3701`，average mAP
  `38.9260 ± 0.2789`，cF1 `32.3979 ± 0.1642`，oF1 `49.4041 ± 0.0504`，forgetting
  `4.7720 ± 0.0793`。
- 相对注册baseline三种子，final mAP同seed分别提高`+1.1744/+0.7363/+0.6593`，平均提高
  `+0.8567`；average mAP/cF1/oF1分别提高`+0.9274/+0.5867/+0.2949`，forgetting平均改善
  `0.0164`。8个task的平均mAP变化全部为正，说明收益不只来自seed0或某一个task。
- 类别交换仍存在：final Sadness平均提高`+3.8635`，Sensitivity近似持平`+0.0818`，Suffering
  平均下降`-2.7971`且三个seed变化差异较大。整体配置可以作为稳定超过baseline的三种子结果，
  但完整增益同时包含CLIP normalization、crop和Image-token Adapter ASL，不能全归因于Adapter。
- 同步结果、日志、三种子汇总和analysis已保存到
  `output/emotic_track_a_image_token_seed_confirmation_formal/20260903_123014/`；144KB小结果包
  不含checkpoint，SHA-256为`480838060a634d242776a38f698f027cbf1560527e32a24b573f3a9fbe48a330`。

## 2026-09-04：样本级人物可靠性门控

- 静态融合、bbox阈值和类别独立权重搜索已经停止。当前分支开始实现跨task共享的小型MLP，每个
  样本只输出一个Person概率融合权重，结构性限制为`[0.10,0.35]`并正则回固定锚点`0.20`。
- 门控固定使用bbox面积/长宽比/人物数量/多人标记，以及Full/Person两视图的置信度、二元熵和
  概率差异共10维特征。门控不读取类别ID，也不输出类别独立权重。
- 为防止validation标签泄漏，基础Full/Person模型将train按稳定图像组哈希拆成90% fit和10%
  calibration；同图全部人物、两个视图和三个seed使用一致分桶。门控每个task只在当前task的
  calibration标签上顺序训练，不回放旧task样本，validation只负责选择正则强度。
- 计划网格为hidden`{8,16}`×归一化prior strength`{0.1,0.3,1,3}`，固定AdamW LR`1e-3`、
  WD`1e-4`、80 epochs/task、batch64。候选必须在三个seed各自的final validation mAP上不低于
  同批固定0.20锚点；合格后按三种子mean final mAP、mean average mAP排序。
- runner新增calibration score和不含冻结CLIP视觉塔的per-task compact state；只有validation明确
  锁定赢家后，独立导出器才从compact state对test推理，并且最终只评估这一种门控。若无候选通过，
  launcher必须结束且不访问test。
- 实现已提交为`2e352e0`并在服务器独立worktree ff-only同步；97项完整单测、真实EMOTIC同图分组
  划分、真实calibration score dump、真实ViT-B/16 Adapter-ASL AMP/TF32、compact state恢复和
  8-task顺序门控合成smoke全部通过。完整validation可安全启动。
- 唯一batch`learned_reliability_gate_seed012_20260904_021636`已在tmux
  `multilane_learned_gate_20260904_021636`启动，GPU0--5分别运行3 seeds×Full/Person。6份config
  均为clean`65d3ca4`且协议审计通过；task0首轮均76 steps、skipped0，显存安全、无错误。launcher
  将在validation结束后自动执行门控选择，只有通过三种子硬门槛才导出一次锁定test。
- 结果同步后确认：六组基础训练已完成（各240 epochs/12,660 updates/skipped0），但门控入口仅加载
  train geometry，第一次val评估因缺少val sample ID中断。只有h8/prior0.1/seed0/task0状态，没有
  selection或test；不能判断学习型门控有效性。197个原始产物（含48份compact states）已同步并逐文件
  SHA-256匹配，详见`output/emotic_track_a_learned_reliability_gate/20260904_021636/analysis.md`。
- 同批固定0.20融合final validation mAP为42.4101/44.0283/42.8836，均值43.1073±0.8320；相对Full
  配对提高0.7971/0.6679/0.7239。下一步只修train/val元数据路由与集成测试，复用已完成基础模型补跑
  门控；本次分析未启动新训练/test，也未改业务代码。
- 用户随后授权修复并补跑，创建`codex/fix-learned-gate-split-routing`。选择入口显式分离train/val
  geometry并在训练前检查所有ID覆盖；新增不同split的8-task回归测试及validation标签改变不影响
  门控参数的测试。额外记录权重分布和分split的current BCE/mAP诊断，但不改变任何参数或选优门槛。
- 补跑脚本只读取既有六组source scores和compact states，使用新输出目录；不重训基础模型、不覆盖
  失败目录，三种子validation通过后才有条件执行一次锁定test。
- 修复后102项完整测试、真实train/val全部ID覆盖、GPU smoke及保存的Full/Person task7首批64样本
  compact-state恢复概率精确一致检查通过。补跑`learned_gate_split_fix_20260904_113753`在clean
  `2ee06fb`完成原定8候选×3seed×8task，192份gate state与selection哈希通过，原180个source文件不变。
- 无候选合格且所有final val mAP均值均低固定0.20的43.107346；最高h16/prior1.0为43.106145，
  差-0.001201。程序正常跳过test。task6强prior3权重均值近0.20（std0.00041--0.00131）；弱prior0.1
  学到变化但三类AP未稳定迁移。24组task6 calibration BCE均降低，却有17组validation三类mAP下降。
- 新结果202文件同步并逐文件SHA-256一致，报告位于
  `output/emotic_track_a_learned_reliability_gate/20260904_113753/analysis.md`。本轮结束，保留固定融合，
  不扩MLP/新比例、不放宽门槛、不运行test。
# 2026-09-09 固定三视图三种子正式test

- 用户将上一阶段seed1/2 validation计划改为直接运行seed0/1/2 held-out test。规则严格锁定为：
  可靠Face使用Full/Person/Face=`0.64/0.16/0.20`，否则精确回退`0.80/0.20/0`，threshold0.5。
- 不训练Router，不在test搜索权重、阈值或Face质量门槛。复用已有同seed Full/Person正式test
  probability dumps，只补三个seed的100% train Face expert。
- Face test源固定冠军协议：8 tasks×30 epochs、batch64、main LR0.0125、layer1/b32/Adapter LR4e-4/
  scale0.1/ReLU/independent、main BCE+Adapter ASL9.8/0/0.05、AMP/TF32、无checkpoint。
- 本分支新增test Face manifest、固定三视图审计融合器及三GPU launcher。完整说明见
  `docs/fixed_three_view_seed012_test.md`。
