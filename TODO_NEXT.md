## 2026-12-29 动态 GPU 调度

勿重复提交任务。查看 logs/emotic_order/phase2/flexible.log 与 output/emotic_order/phase2/status.json。existing_or_pending 表示等待原训练分支锁，waiting_for_any_gpu 表示等待任一合适的设备。核对各分支 progress.json、队列 errors 及 metrics.csv 八行正式记录。旧 observer.log 的退出仅代表旧调度器退役。

## 2026-12-29 EMOTIC 下午空卡调度

无需重复提交。15:25 时新三组已有 9/24 个分支运行，GPU 0–3 另有任务，GPU 5 正完成 B6-C5 R1。新调度器在该组期间为主队列保留 GPU 0 和当前活动卡，连续两次检查空卡后接续。GPU 5 的训练和特征提取结束后可接入下一组。主队列进入 B6-C5 R2 后由原并行调度器继续。检查 logs/emotic_order/parallel/backfill*.log、各分支 progress.json 及最终 metrics.csv。GPU 0 上的其他任务如持续占用会延后测试，早先的结束时间估算已不可靠。

## 2026-12-29 EMOTIC 并行加速

勿重复启动，勿更新原训练工作树 HEAD。主队列进入 B6-C5 R2 后，调度器将在各卡满足显存、进程和共享内存条件时提前启动 B8-C6 R1/R2。主表中的 pending 可能包含提前训练的组，需同时核对服务器 logs/emotic_order/parallel/controller.log 与各 formal/branches/<分支>/progress.json。主队列读取原生完成标记并进行后处理及 Val/Test 评估。完成后同步剩余日志与结果，汇总三种顺序的逐协议差异。

## 2026-12-28 EMOTIC 第二阶段 · 八卡条件启动

按用户指定的八卡连续空闲 15 分钟条件启用观察器，启动后复核首组进程和首次更新。第一阶段的 pending.json 为静态清单。实际运行状态读 output/emotic_order/phase2/status.json，空闲计时读 logs/emotic_order/phase2/idle.json。组级结果读 output/emotic_order/phase2/metrics.csv。

## 2026-12-28 EMOTIC 随机类别顺序第一阶段完成

第一阶段已完成。八组正式任务记录在 output/emotic_order/pending.json，未提交或设后台轮询。初查每卡空闲约 7.7 GiB，低于原正式队列 8,550 MiB 的启动门槛，原 B8-C6 曾有 10,297 MiB 进程分配峰值。卡空闲后只跑了小样本验证。正式排期后依次安排 B10-C4、B5-C3、B6-C5、B8-C6 各 R1/R2。每组按自身 Validation 封存后评估 Test。两套顺序均在首阶段引入 Engagement，解析 Avg.mAP 时一并说明阶段计分人群变化。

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

本轮完成。向导师汇报时区分来源收益和本图收益。B 比同起点固定高 0.1827 点，但和历史固定 64/16/20（33.1969）及旧折外受限门控（33.2745）的差值区间均跨零。此轮保留已有训练人物，额外全零人物没有参与。 [完整报告](docs/d9_oof_shrink_results_20261207.md)

## 2026-12-06 全 TRAIN 折外 CLS 八任务对照完成

本轮全部交付。折外组同条件 TRAIN 平均比例可作为下一轮强基准。若继续验证按图权重的额外收益，首要对照为同一套折外训练条件下的本图比例、匹配平均与换图。 报告 `docs/d9_full_train_oof_eight_20261205.md`。

## 2026-12-05 Task 0 全 TRAIN 折外 CLS 对照

Task 0 折外方案已超过固定和两套已见门控，可用折外组同条件 TRAIN 均值作为更强对照。在决定扩八任务前，复验折外组的整体收益，并用同条件均值与换图判断逐图逐维是否有额外 mAP 收益。 报告 `docs/d9_full_train_oof_cls_20261205.md`。

## 2026-12-05 全 TRAIN 第二阶段损失八任务对照

八任务换损失已完成，表中固定比例仍是主比较基准。DB Loss 和加权 BCE 可保留为学习组对照。后续若要拆分训练数据暴露与门控输入的问题，可以用按原图折外产生的三路 CLS，和同数量、同结构的第一阶段已见 CLS 对照。 报告 `docs/d9_full_train_loss_eight_20261205.md`。

## 2026-12-05 全 TRAIN 逐图逐维门控的 Task 0 损失对照

本轮三种损失均未同时超过固定比例与同条件换图，保留 Task 0。下一次优先对照已见 CLS 与原图折外 CLS 上的 BCE 和加权 BCE，以检验全 TRAIN 暴露对配比学习的影响。 报告 `docs/d9_full_train_gate_loss_results_20261205.md`。

## 2026-12-04 全 TRAIN 逐图逐维融合加入类别内排序

保留固定比例作当前 mAP 比较基准。全 TRAIN 在当前排序目标下产生训练与评估差异。若继续区分数据暴露与监督目标，重点验证以原图为单位让第一阶段三路提供折外 CLS 的同结构、同损失对照。 报告 `docs/d9_classwise_gate_20261204.md`。

## 2026-12-03 八任务 PCA 输入宽度对照

先核验旧 32 维基准，再拟合宽门控，封存 Validation 后评价 Test，复算并核验同步。 报告 `docs/d9_pca_width_eight_20261203.md`。

## 2026-12-03 三视图图文可靠性八任务

本轮已完成并保留固定比重作主要参照。加三视图 CLIP 相对仅任务分数的 Test 最终差 −0.022 点，95% 原图区间 [−0.061,+0.017]；换图 mAP 也未显示本图优势。后续若继续测试其他图文线索，可复用已归档的按人、按类增权收益和等名额误报对照。 完整报告 `docs/d9_viewclip_eight_20261203.md`。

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

下一步：审查实现后按Git-only同步独立Linux工作树，先运行新增单测与既有相关回归，再check、preflight；同代码/配置/来源通过后才pilot。运行前完整声明配置并核实可用GPU，不改保护的test-only工作树。运行结束同步logs/output回本地分析；本轮仅修改，不启动训练。

## 2026-11-22 补齐融合表格缺失对照

执行代码886467f已通过Git-only部署至远端独立工作树；50项测试、两条训练重放、任务诊断与图级真实smoke均通过，原分支及既有读出逐值重放。补表共21个方法×数据覆盖空项，正式批次即将启动；仍无新正式效果数字。

本批按原协议补缺失：90%同期全局关联/摘要/方向控制、全量与90%最终CLS余弦门控、90%task6可靠性和三任务内容/关联诊断、全量六种图级读出。先预检与分支重放核验，再GPU0/CPU并行；Val/Test分范围报告，源checkpoint保持。不得以早期90%或局部任务成绩填八阶段空格。

## 2026-11-21 双模糊强度与自然训练份额已完成

原A继续保留。已实测较轻168模糊、可靠组自然损失占一半及二者组合；均未同时改善预设Val两项。当前结果只覆盖这些设定，没有提供继续沿减弱模糊方向扩档的依据。下一次假设应基于具体证据传递或视图泛化问题，预先确定对照。

## 2026-11-21 同图全阴性人物融合对照已完成

C、D 未达到原 A 的预定 Val 条件，同图补人两组已完成。保留训练得到的原 A；如继续开展整图选择，先用留出 TRAIN 做同图所有人物共用一个调整动作与逐人可选、同图级常量之间的空间诊断，单列为研究问题。尚未启动。

## 2026-11-20 双模糊融合增加自然图排序的八阶段结果

保留原双模糊 BCE 读出。优先核算原 10% 留出原图中合法可取的当前类全阴性人物，区分当前任务已可访问的同图标注与需要历史数据的情况，再决定是否做同一扩大人群中 BCE 与 BCE 加排序的配对验证。task0 也有损失，新增负例只能检验一项原因。

## 2026-11-20 可靠 Face 人群清晰度八阶段正式结果

已完成原随机等步数 90% 的可靠 Face 清晰度四格对照，保留双扰动。若继续提升学习比例，下一项候选是保持三路、留出人群及双扰动 BCE 一致，仅在自然 TRAIN 预测上增加按类比较正负人物的排序监督，并与该 BCE 对照。尚未启动。

## 2026-11-20 等步数模型的自然图与清晰度配对消融

第1项已完成，记录清晰度版本对两 split 的额外影响。本轮只保留组平均 A，对人物适配和换人验证尚无新增结果。 详见 docs/d9_matched_natural_a_20261120.md。

## 2026-11-20 Face 预算候选完成并锁定决定

Face 预算候选未通过预先定义的 Validation 比较。单轨迹 Face 缩预算训练不启动。现阶段正式参照仍为等步数 A，Test 33.0601／40.1808。 详见 docs/d9_face_budget_probe_20261120.md。

## 2026-11-19 90% 原图等步数训练

GPU0 会话 d9_equal_updates_20261119 运行中，已同步task0 第4轮快照。完成后同步正式 comparison 与 paired_A 的 val/test 结果。同模型对照及全量参照决定下一轮。

完成 GPU 双任务真实数据预检，启动唯一正式等步数组。优先报告 Full、三路固定及 A 在两 split 的最终和阶段平均；依据剩余差距决定是否需要尝试提前回填。

## 2026-11-19 可靠组三路比例拆分已完成

后续优先分清Full的训练覆盖与有效步数。先在同一90%原图上逐任务对齐全TRAIN有效更新数和学习率日程，再比较Full和固定融合。若需全量训练，预定临时留出、早回填和曝光配平。仍以受保护全TRAIN 33.2019／40.2847为绝对参照。

## 2026-11-19 TRAIN 组间偏移的八阶段验证完成

本轮组间常数偏移在 Val/Test 所有阶段均使配对 A 的排序下降，不采用这版偏移。下一步回到可靠 Face 三路内部，先区分 Face 份额和剩余 Full／Person 比例的贡献，并同时看可靠组和全人群；保留原 A、同底座固定及全 TRAIN 独立参照。

## 2026-11-19 分人群替换融合比例的全人群评估完成

两种单侧学习比例均未达到同分支固定的 Test 最终及阶段平均。建议先锁定现有两套学习比例，在 TRAIN 内检验一项仅影响两组相对排序的组间分数偏移，同时核对组内指标；可靠组内部泛化问题是另一处实验问题。保留受保护全 TRAIN 的独立绝对参照。

## 2026-11-19 清晰度配对平均融合的完整八阶段对照

本轮清晰度配对 A 未达到同一90%分支的两项 Test 固定基线。建议先在已有缓存上仅替换可靠 Face 三路比例或仅替换不可靠 Face 两路比例，观察全人群排序，再考虑修改融合目标。B/C 继续沿用此前 Validation 判断；全 TRAIN 绝对参照保留。

## 2026-11-19 已见与留出 TRAIN 配对实验完成

同均值逐人 B/C 在 Validation 未超过留出 A，本次不推进两种人物模块的八任务训练。若继续研究可学习平均比例，先对同一90%底座区分自然 TRAIN 留出 A 与本轮清晰度配对 A 在八阶段全体已见人物排序上的影响，并单列 task0 与可靠 Face 人群；保留受保护全 TRAIN 基准作为独立目标。

## 2026-11-19 同一人物辅助证据质量实验完成

本版配对监督没有达到预定 Validation 门槛，不扩八任务。继续保留第9层 Cross-view Attention 和学习最终融合的目标。先核对如何用 TRAIN 估计可迁移的平均视图份额，再把逐人纠正放回同源固定融合对照。

## 2026-11-19 Full 下界与辅助分配完成

当前有界辅助分配未通过预定条件，不扩八任务。保留原固定读出，用同条件无交互对照和同 checkpoint 屏蔽连接验证 Frozen Forward 的贡献。

## 2026-11-19 全 TRAIN 分支意见不一致诊断完成

Validation 未达到预设推进条件，Test 三个任务各自也低于同源固定读出。暂停本版样本级最终比例的八任务扩展，论文工作回到 Frozen Forward 跨视图交互，用同源固定读出和匹配基线衡量 Person／Face 得到的增益。

## 2026-11-19 全 TRAIN Sadness 排名归因

以受保护全 TRAIN 同源固定读出作正式主对照。下一项若继续，优先在当前可用 TRAIN 识别并控制辅助分支高分、实际为该类阴性的困难人物，保留正确正例的补充作用；按固定读出比较，不能只与拟合弱化的组常量 A 比。

## 2026-11-19 中间特征可靠性监督三任务验证

该版可靠性监督未达到预定 Validation 条件，未启动八任务训练。现保留受保护固定读出。后续若改融合监督，优先验证对单类正例的预测能力及相对 Full 的补充收益，同时保留同分支组均值与错配人物对照。

## 2026-11-19 CARAN 式四组八阶段完成

当前人物逐类读出在同一seed的八个阶段均低于逐类常量和人物任务共享。保留固定融合，若继续人物路线，优先区分逐类平均比例漂移与人物权重波动的影响，并固定同一组均值比较本人和同组错配。

## 2026-11-19 八任务任务平均融合已完成

A在完整Test未达到同分支固定或全TRAIN基准。保留固定读出；如需定位可靠性，可用现有预测分别只替换可靠组、只替换不可靠组，在全人群评估跨组排序。

## 2026-11-19 人物比例收缩诊断完成

优先在按任务可用的 TRAIN 人物上从等权学习 A，用同一组三路与固定读出做八阶段 Val/Test 配对；另对照原受保护全 TRAIN 的 Test 33.2019/40.2847。D 的小幅人物调整在本轮未通过预设条件。

## 2026-11-19 第10层人物融合诊断完成

留住从TRAIN估计的A中心。D与C在task6提高，但人物偏移总体损伤新人物排序，尤其task6。可先在TRAIN内部按原图评估所有任务共用的偏移收缩，并保留保持本人内容仅交换消息对照；只有达到预设样本级证据后再扩八任务。

## 2026-11-18 全 TRAIN 样本级 ASL

等待两套原读出与全 TRAIN ASL 的八阶段训练、Validation、Test、100次置换以及全 TRAIN 逐项重放。正式汇总 comparison_with_full_asl.json 将包含全量及留出两对 ASL−BCE 差值。结束后同步远程正式结果再判断两个 mAP 是否达到同轨迹固定读出。

## 2026-11-18 样本级融合与 ASL 对照

两条正式轨迹均已启动，结束后核对全 TRAIN 八任务原分支及固定输出重放、各门控每任务 300 次更新，比较中间与末层、90/10 中间 ASL 与 BCE。Validation 和 Test 均报告本人权重、同组均值、同组置换及两项 mAP，同时列同轨迹固定和全 TRAIN 固定参照。

## 三动作价值诊断完成（seed1）

可以进入task0/3/6小读出，检验当前任务中间关联能否在新人物上预测两个带符号的动作收益；保留组常量/同组错配，并复查真实动作mAP。当前研究成绩仍用受保护固定组。 见 docs/d9_three_action_results_20261118.md。

## 2026-11-18 三动作只读价值诊断

核对固定重放，比较本人选动作、统一动作及置换后的两split。根据读出空间决定是否值得执行小探针。

## 2026-11-18 受保护第9层人物方向监督已在 GPU0 启动

结束后先核对8任务逐人重放与各300次门控更新，再比较 B/C 选人 AUC、本人/组均值/100次置换和 A/B/C 排序，单列中性起步的 center 与 center_b。Validation 和 Test 分别报告最终及阶段平均。 结果批次 output/d9_direction/seed1_20261118/。

## 2026-11-18 第9层人物辅助收益监督

检查真实 smoke 的梯度与重放，随后自动训练8任务。按既定顺序查看方向识别、本人／均值／置换、中心有无人物调整，最终同批报告 Val/Test。 见 docs/d9_direction_protocol_20261118.md。

## 2026-11-17 三路受保护、三种门控同期学习已启动

正式训练结束后核对历阶段分支状态、更新预算及固定融合逐人输出，再比较任务常量、第9层关联、第10层摘要的本人／同群置换／组均值以及两 split 的两项 mAP。参照为受保护固定组 Test 33.2019／40.2847。 结果批次 output/d9_protected_gates/seed1_20261117/。

## 2026-11-17 同轨迹四读出实验

检查真实两任务快测、分支与固定 logits 重放；八阶段 Validation/Test 同时报本人、组均值及置换结果。 见 docs/d9_protected_gates_protocol_20261117.md。

## 2026-11-17 三视图固定比例保护对照在 GPU0 启动

等八阶段两 split 正式结果，检查 Person、融合减 Full、固定比例强基线。第二阶段候选为截断两条融合梯度的同期训练，再比较中间三视图内容、关联统计和任务常量。 结果 output/d9_protected_fixed/seed1_20261117/fixed。

## 2026-11-17 固定读出下保护三分支的对照

先比较 Person 单路与融合减自身 Full，再决定是否在分支受保护的同轨迹上比较任务级、关联量和三视图内容门控。 详见 docs/d9_protected_fusion_20261117.md。

## 2026-11-16 第9层中间关联预测最终 logits 比例，正式启动

从三组各自 evaluation/{val,test}/result.json 比较八阶段最终和阶段平均，以及可靠／不可靠人群、权重置换和同模型换回固定比例。完成后将正式结果与日志同步到本地。 分支 exp/d9-person-relation-logit-20261116，输出 output/d9_relation_logit/seed1_20261116/。

## 2026-11-16 第9层关联驱动最终融合比例

验收可靠性屏蔽、同任务梯度和旧任务冻结；运行三组并比较同流程固定、任务级和样本级结果，检查同群比例置换。 见 docs/d9_relation_logit_protocol_20261116.md。

## 2026-11-14 第15轮TRAIN交叉预测、融合目标与原图比例对照完成

80/20目前支持作为覆盖折中。八任务最少类别的留出正例在70/80/90%分支条件下32/22/11；在固定80%分支下，嵌套10%→20%训练融合改善折外AP与Test，Val相反。正式比例优劣仍需受控从头训练，未启动。保留原全TRAIN固定为正式参照；15+15候选代码已准备但本轮条件未通过。 见docs/r1_early_fusion_results_20261114.md。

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

## 2026-11-11 执行第二轮TRAIN内部80/20

首轮已完成且未胜固定，执行第二轮原图80/20从头训练三路，保留原30epoch/同批5读出，GPU0按smoke显存准入并行。先完整回归、两任务2更新三路训练、P/F preflight及两任务融合/双splitsmoke；通过再启动完整8任务，不用旧全TRAIN专家冒充留出未见模型，不用Val梯度或全Val重拟合。锁定后自动Test，零跳步为门禁。

## 2026-11-11 待完成TRAIN-only第一轮

Git-only同步codex/r1-train-only-fusion-20261111，远程跑7新单测及历史融合回归、task0/1十步缓存与真实图像smoke；通过后GPU0原固定/等权/TRAIN Smooth-AP完整八阶段Val/Test。检查fit_split=train、验证集/Test不改参数、16份原固定逐值重放、旧融合参数冻结、checkpoint及源SHA。报告首轮后决定80/20分支重训，当前不可称该阶段已启动。

## 2026-11-10 Frozen9 可微温度对照结论

本轮低温固定与退火均达到原固定和硬 AP 网格的 Val/Test 双指标，保留简单的固定低温作为可微参照。退火优势不足以单独归因。后续若扩，需同源跨 seed 配对复验并关注 task1/2，逐类温度本轮未执行。

## 2026-11-10 Frozen9 Smooth-AP 温度验证

完成同批八阶段 Validation/Test 和历史组重放，比较固定低温与退火。以最终及阶段平均真实 mAP 判断对原 Smooth-AP、固定比例、硬 AP 的差距，并同步 `output/r1_frozen9_temperature_fusion/seed1_20261110/` 和日志。

## 2026-11-10 Frozen9 两参数融合后续

保留无原比例锚点的 task0 硬 AP 共享比例作为优先复验候选。seed1 的 Val 和 Test 两项均超过原固定，幅度较小，Test task1/2 仍下降；10% 有界 Test 阶段均值仍更高。若扩展，先做同源跨 seed 配对复验再考虑人物级偏移。前缀与 Smooth-AP 不晋级为当前主方案。

## 2026-11-10 Frozen9 两参数融合计划

执行四组八阶段 Validation/Test，核对固定与有界控制精确重放、各折独立、task0 冻结和前缀旧类锁定。完成后核验 `output/r1_frozen9_shared_fusion/seed1_20261110/` 与同名日志，按原三折双指标规则比较，核查 Test 是否达到固定配比。

## 2026-11-10 Frozen9 可学习融合结论

四组梯度拟合均已完成。同一轮 Validation/Test 未支持用本版无锚点任务级或样本级融合替换固定配比。10% 有界 BCE 仍保留为学习型参照，其拟合结果在各任务相同。若未来再查样本路由，保留同目标任务级和自身均值两项控制，避免把目标下降或个体权重波动解释为整体 mAP 提高。

## 2026-11-10 Frozen9 融合反向传播

通过三项融合回归及 task0/6/7 真实归档预检后，运行四组同批八阶段 Validation/Test。对照历史固定、自由 BCE、10% 有界 BCE、直接 AP；优先检查同粒度的目标收益及动态相对同目标任务常量、组均值的净收益。同步并核验 `output/r1_frozen9_fusion_backprop/seed1_20261110/` 和同名 `logs/`。

## 2026-11-08 第9层证据边消融

- 回归与原checkpoint只读真实预检通过后，运行完整8阶段两split四组证据mask。
- 51项回归已通过，目录初始化故障已修，保留首次失败日志并经Git-only更新重启。
- 随后Full-only P/F真实训练预检，GPU0/1并行正式训练并自动Val/Test，完成后真实前向四组，核对D组原33.1770/40.2083与每条来源重放。产物output/r1_frozen9_edges/seed1_20261108。

## 2026-11-07 非对称验证与控制

- 运行R1既有42项及新增5项回归。四条真实前向预检必须逐值重放，12条训练预检检查零跳步/有限梯度及8路峰值。
- 全部通过后在GPU0/1自动运行完整验证和控制，等待output/r1_asymmetric_verify/20261107/asymmetric_paired_results.json，报告同seed配对差和开关条件贡献。

## 2026-11-07 指定四seed的第9/10层对照

- 运行既有R1回归并确认20路预检通过，再按GPU0/1容量启动正式路径。
- 等待output/r1_patch_seed_search/20261107下八组完整Val/Test、零跳步记录和patch_seed_search_results.json。Full按seed共享，分别报告各层排名和统计。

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

## 2026-11-01 最新优先：R1基础上的CrossViT

1. 完成测试与Git-only独立worktree部署，不改原主树或test-only。
2. 9个短smoke通过后，启动GPU0三路native历史重放，补完整Validation/Test与可恢复checkpoint。
3. 逐任务及融合重放失败立即停止交互队列；通过后自动运行Attention/Pool各三分支。
4. 对比同seed1原R1（32.9575/40.1154），明确概率主读出/logit次读出，不与33.0119三seed均值直接配对。
5. 同步日志/预测/状态并分析完整8task，尚不合main。协议见 docs/r1_anchored_crossvit_20261101.md。

# 下一步任务

## 当前执行：固定R1三种子正式test（2026-09-09）

1. 提交推送当前分支；安全处理Automatic Upload后，在服务器新建独立worktree，不触碰test-only。
2. 在服务器ddp环境运行完整单测；生成独立train/val/test Face manifest，确认test完整且无重复匹配。
3. 运行真实Face test dataset/score-dump smoke和Image-token Adapter GPU smoke。
4. smoke通过后用三张空闲GPU并行seed0/1/2 Face正式test；复用已有同seed Full/Person test dumps。
5. 三组完成后自动只计算一次锁定R1。最终报告三种子final mAP mean±sample std、逐seed相对同seed
   Full+Person差值及方向一致性；禁止根据test结果改变权重或质量门槛。


## 当前优先：结束当前Router，验证固定R1稳定性（2026-09-09）

1. R1中心公平性修正已完成：固定R1、最佳R2、最佳R3 final val mAP为
   `42.7974/42.6804/42.6322`；动态Router正式停止，不补R2/R3 seed1/2、不运行Router test。
2. 不再扩大hidden、增加类别独立权重或搜索prior。动态路线只有在构造image-group cross-fitting的
   out-of-fold专家预测、显著增加无泄漏训练样本后才允许重启。
3. 若当前目标优先追求mAP，下一批应把R1作为固定三路候选：复用20260904已有seed1/2 Full/Person
   90/10 sources，只补seed1/2 Face 90/10 sources；锁定可靠Face权重0.20，不训练Router、不搜索权重。
4. 只有R1相对同seed R0在seed0/1/2方向一致，才进入100% fit的锁定三种子正式test准备；否则保留
   Full+Person，不继续Face静态融合。

## 已完成：三视图样本级Router validation（2026-09-09）

1. Face endpoint阶段已通过：固定beta0.20在完整seed0 val将FP final mAP从43.3035提高到43.5812，
   8个task均改善；当前不运行test，也不继续搜索静态比例。
2. `codex/three-view-router-validation`已实现、提交并Git-only同步；服务器146项完整单测、真实数据
   对齐、冻结CLIP描述符GPU smoke和Face source GPU smoke均通过。统一90% fit/10% image-group
   calibration；复用已有20260904 seed0 Full/Person source，只补同协议Face source。
3. 同一批专家比较R0固定FP、R1固定Face beta0.20、R2质量/三路预测统计软路由、R3加入低维视觉
   描述；R2/R3各只比较prior `{0,0.1,1}`，task独立hidden16、masked softmax、无效Face权重0。
4. task6 calibration只有51条：禁止扩大router、类别独立权重或直接用validation标签训练。报告
   calibration/validation gap、权重分布、逐task及质量分组。
5. 只有R3同时超过R1与R2才宣称动态视觉路由有效；再补seed1/2 validation，锁定后一次test。
6. 两GPU seed0完整validation批次`three_view_router_seed0_20260909_163655`已完成；Face source、
   描述符和修复后CPU Router均成功，全程未运行test。
7. 结果已同步：R3超过R2约0.0033但低R1约0.1268，不满足advance；按规则不补seed1/2、不test，
   也不扩大Router。只保留上节所述R1中心公平性修正。

## 已完成：Face endpoint seed0 validation（2026-09-09）

1. `codex/face-endpoint-validation`已实现并Git-only同步服务器独立worktree；142项完整单测、真实
   manifest/transform/score-dump检查与task0 GPU smoke全部通过。
2. Face expert已在GPU0完成：seed0、8 tasks、30 epochs/task、batch64、
   layer1/b32/LR4e-4/scale0.1/ReLU/independent、main BCE+Adapter ASL9.8/0/0.05、AMP/TF32。
3. 已复用既有Full/Person validation scores完成固定FP与可靠Face beta
   `{0,0.05,0.10,0.20}`比较；beta0.20胜出并允许进入动态三路Router，全程未读取test。

## 当前优先：2026-09-08三视图动态路由计划

本节覆盖以下历史“下一步”条目。详细计划：`docs/full_person_face_dynamic_routing_plan_20260908.md`。

1. 阶段0已全部完成：train/val覆盖率84.98%/86.32%，全部task/类别正例非零；完整产物、200张
   train抽检和真实Face→冻结CLIP GPU smoke均通过并同步。
2. 下一步新建`codex/face-endpoint-validation`：训练时只用有效且非歧义Face，Face loss mask；
   短边>=24且分数>=0.6才参与初始融合，其余完整回退既有Full0.8/Person0.2。
3. seed0完整8-task validation比较FP锚点与FPH beta `{0,0.05,0.10,0.20}`，不读取test、不搜索Face
   层数；只有完整样本池final validation mAP超过FP才进入动态三路路由。
4. 再做同协议固定三路、统计软路由、语义软路由；胜出后追加稀疏路由。保留calibration小样本限制。
5. 证据支持后统一task独立三路特征融合，完成辅助监督/Face消融、多seed及一次锁定test。
6. 停止共享Person CLS/query-only方向；原四组Person residual不自动启动。阶段0不读取test、不训练模型。

## 2026-09-07：补Full + 初始Person crop

1. 提交推送`exp/emotic-initial-person-fusion-control`的固定对照入口；服务器审计全部worktree并创建
   新clean独立worktree，禁止触碰`multi-lane-main-test-only`。
2. 服务器ddp环境的完整单测和真实EMOTIC legacy Person transform检查已通过。
   GPU当前繁忙；等待一张卡连续两次满足used<=2GB且util<=10%后自动运行Adapter GPU
   smoke，任一失败则不启动正式test。
3. 只训练seed0初始Person分支：8 tasks×30 epochs、13,950 updates目标、skipped0、无checkpoint。
   复用已有Full scores，固定probability 0.80/0.20一次，不在test搜索权重或阈值。
4. 完成后同步config/task metrics/history/summary、8份test scores、融合JSON和日志；比较初始Person
   与letterbox Person的独立指标，以及两者分别与同一Full融合的final/average mAP、cF1/oF1。

以上全部完成。结论是保留letterbox Person：初始Person固定融合`33.1429`虽比Full高
`0.6064`，但低于letterbox融合`33.2672`，且后者在8个task均领先。不在test上为初始
Person重新调alpha。下一个结构实验优先使用letterbox Person value/deep-feature residual。

## 2026-09-06 2×2完成后的执行优先级

1. 当前2×2已完成并同步：`32.5365/31.6826/30.5018/30.2505`。不补seed1/2，不继续搜索
   target-aware crop或query-only Person patches的层数、hidden、scale、LR。
2. 下次业务修改先修空Person mask fail-closed并补回归；真实train频率为0，因此只作正确性修复。
   同时记录有效patch数、Person残差范数及不同Selector注意力相似性，防止融合退化为共享常数偏移。
3. 固定legacy crop与冠军Image-token Adapter，运行fresh disabled、layer1 Person value residual、
   frozen deep Person CLS residual、task-adapted deep Person lane residual四组seed0完整8-task validation。
4. 按final mAP优先、average及task5--7辅助，不恢复逐类别硬门槛。只有超过同批disabled的赢家才进入
   下一步；不要以2×2的正交互`+0.6027`作为成功依据，因为绝对指标四组均未改善。
5. 对赢家再做当前task Person辅助BCE、等计算量ROI/Full内容残差对照；随后补seed1/2 validation，
   结构和参数锁定后仅做一次test。若三种内容写入均不胜，保留外部0.8/0.2固定融合并结束统一融合路线。

## 2026-09-06分析后的优先级（方案，未执行）

1. 等待当前2×2完整结果；01:52约task0 epoch14--15，不能提前定赢家。
2. 下一次修改优先修复空Person patch mask输出未归零，统计padding/裁剪回退；补固定ID旧类预测
   漂移评估。旧head在当前loss/Adam/WD0下并非持续被新任务梯度改变。
3. 先4组seed0完整val：Full锚点、修正query-only、同层Person summary value残差、深层Person
   特征残差。保持冠军Adapter，默认legacy crop；target-aware需val复核后才能替换。
4. 赢家再补ROI等预算对照及当前任务辅助监督/蒸馏，之后seed1/2与锁定test。
5. 详细参数、证据和协议边界见`docs/person_fusion_next_experiments_20260906.md`。以下为历史状态。

## 当前：selector-specific Person patches 2×2（2026-09-06）

- 新分支`codex/selector-specific-person-patches`已完成代码：`legacy/target_aware Full crop ×
  disabled/person_patches`四组，Person patch条件固定zero-based layer1。
- Person有效内容由14×14 mask定义，letterbox padding在attention softmax前屏蔽；每个Selector
  单独读取同深度冻结Person patches，task独立末层零初始化MLP只修改查询，不写回Full tokens。
- target-aware train在可行时保证bbox完整并随机取场景范围；eval在Resize256后选择包含目标的224区域，
  超大目标使用最大保留裁剪。legacy Full路径保持原像素/RNG。
- 固定实验：EMOTIC/seed0/100%train/8 tasks/30ep/task/batch64/main LR0.0125/cosine；Image-token
  layer1/b32/LR4e-4/scale0.1/ReLU/independent；主BCE+Adapter ASL9.8/0/0.05；AMP/TF32；无checkpoint。
- 因val/test训练耗时相同，用户要求直接test。本轮是结构探索，不依据test继续搜索crop/条件层/MLP参数。
- 本地与服务器127项全测、服务器真实EMOTIC transform smoke及两种GPU smoke均通过；运行源码
  固定`f1ada22`。用户确认可叠加后，四组已在GPU0--3启动并进入task0，tmux为
  `multilane_selector_patch_2x2_test_20260906`；首轮均84 updates/skipped0且显存仍余约9GB。
- 下一步等待四组各完成240 epochs/13,950 successful updates/0 skipped和8份test score，随后只同步
  JSON/NPZ/日志等必要小文件（无checkpoint），对2×2做主效应与交互分析。
- 完成后比较四组final/average/task5--7 mAP和逐task曲线，分离target-aware主效应、patch主效应与交互；
  只有person_patches超过同crop disabled且最好结果超过32.5365，才补seed1/2。

## 当前：Person-conditioned Selector代码实现（2026-09-05）

- 已按用户要求创建`codex/person-conditioned-selector`并实现第一版。
- 四模式disabled/bbox/person/bbox_person，条件hidden32/scale0.1/LR4e-4，仅layer1；
  冻结CLIP Person CLS、每任务独立查询MLP，原Image-token Adapter主模型BCE+ASL路由保持。
- 已添加成对输入/框坐标和可见性、零初始化与RNG隔离、旧任务冻结、优化器与score通路测试。
- 本地完整123项CPU回归通过，新增13项；Python编译、Shell语法与入口参数解析通过。
- 服务器123项、真实数据和三条件GPU smoke通过；代码固定`a8a759f`。四组seed0完整8-task
  test已在GPU0--3启动，tmux`multilane_person_conditioned_test_20260905`，批次
  `person_conditioned_selector_test_20260905`；现已全部完成并同步，240ep/13,950 updates/0 skipped。
- 实验入口为`scripts/emotic/run_multilane_track_a_person_conditioned_val.sh`；Git-only独立
  worktree、完整单测、真实配对数据和GPU smoke已经完成。
- 因val/test完整训练耗时基本相同，按用户明确要求，检查后GPU0--3并行四组seed0完整8-task test；
  对照条件化Full独立表现及原0.8/0.2 probability融合。该test标记为结构探索。
  fixed layer1/b32/LR4e-4、30ep、原100%train；不混入90%fit门控协议。
- 选择final val mAP优先，其次average/task5–7；逐类/F1/forgetting作解释，不恢复旧否决门槛。
  有效候选再补seed1/2。以下2026-09-04段落保留为历史结果。
- 本轮结果：disabled32.5365；bbox32.0791（-0.4575）；person31.1695（-1.3670）；
  bbox_person31.3557（-1.1808）。固定0.8/0.2外部Person融合也均低于原33.2672。
- 不再调整本版shared-delta的hidden/LR/scale。下一结构先实现target-aware Full crop并为其跑
  disabled锚点；再用Person有效patch summary按selector产生独立查询增量，回到seed0完整val。
  若仍不超过同批disabled及现有Full+Person val锚点，停止Person-guided Selector路线。

## 已完成：严格同seed Full第二次训练（2026-09-04）

- 用户已要求对标同seed双视图32.8263±0.4025；真实重训Full seed0/1/2，各自与原Full同global seed、
  同参数、同source提交。不能直接复制同一预测，也不擅自引入不同初始化/增强seed。
- 完整单测和原source Adapter GPU smoke后，在GPU0/1/2启动三组完整8-task正式test。
- 完成后自动汇总0.8/0.2同seed Full+Full并对照旧Full+Person，审计概率差异及除耗时外的训练轨迹。
- 同seed同视图可能退化为重复模型；需要按实际结果报告，不承诺集成增益。此前循环seed对照仍保留。
- 不搜索test权重、配对或新参数，不启动Person条件Selector。
- 批次`same_seed_full_full_test_20260904_122941`已在GPU0/1/2运行，tmux
  `multilane_same_seed_full_full_122941`。110项单测及两版GPU smoke通过，config与原Full完全相同。
- 三组已完整结束且自动汇总成功；240epochs/13950updates/skipped0、99项source哈希均通过。
  结果及日志已同步：同seed Full+Full32.1562±0.3701，全部task预测及训练轨迹（除耗时）精确重复。
  同seed Full+Person32.8263±0.4025；本轮仅验证重复性，不能作为独立随机集成无效的反证。
- 下一阶段建议（未启动）：停止重复Full与权重网格；最小Person条件Selector，seed0完整8-task val，
  比较原固定融合、bbox条件和Person内容条件；固定原100%训练数据/Adapter/ASL/优化协议及输出权重。
  有效候选再补seed1/2，锁定后一次test。报告成本，检验零初始化等价与旧task条件模块冻结。

## 当前执行：Full+Full固定正式test对照（2026-09-04）

- 用户已要求执行。复用三种子完整test scores，新增独立入口；完整单测通过后仅CPU离线评估。
- Full_s+Full_next与Full_s+Person_next使用相同next=(1,2,0)、固定0.8/0.2和阈值0.5。
- 核对原Full、Person、同seed融合锚点，报告final/average mAP、8-task曲线、F1、forgetting和来源哈希。
- 不重训、不搜索test、不启动Person-guided Selector；循环配对不视为独立重复显著性检验。
- 输出与日志：`output/emotic_track_a_ensemble_control_test/`及`logs/`；结果同步后分析。
- 以下旧任务描述按历史记录阅读，不代表仍待执行。
- 本项已完成：107项全测通过；Full+Full正式test32.6551±0.2622，匹配辅助seed Full+Person
  32.7957±0.2378，净增益0.1406且三个配对/24个task均正。完整结果已同步并哈希校验。
- 保留固定双视图，不再依据本次test搜索权重或seed配对；下一结构方向仍为待确认的Person条件Selector，
  本轮没有启动该方向或任何新训练。循环配对共享模型，不对三组数值做独立重复显著性结论。

最后一次更新：2026-09-04。

## 当前最高优先级：实现统计修复并启动固定权重validation归因对照

- 用户已授权执行前两步骤；新分支`exp/emotic-fusion-numerics-ensemble-control`保留上轮未提交结果记录。
- 当前实现：schema2保存实际评估probabilities与batch元数据；schema1按原eval_batch_size重建；
  fixed test/validation离线anchor都严格核验全部指标与逐类AP，不增大容差。
- 新对照固定0.8/0.2 probability/threshold0.5，比较full_s+full_next与full_s+person_next，
  next为(1,2,0)，另报告full_s+person_s。循环配对复用模型，统计只做描述，不当作独立重复显著性检验。
- 待提交同步后完成完整单测、已有score数值回归、真实data/score smoke与GPU smoke；通过后
  GPU0/1运行seed1 full/person，GPU2/3运行seed2 full/person的完整8-task validation；复用seed0。
- 配置不变：30 epochs/task、batch64/main LR0.0125、cosine/min0/no warmup、Image-token
  layer1/b32/LR4e-4/scale0.1/ReLU/independent、BCE+Adapter ASL9.8/0/0.05、AMP/TF32 on。
- 新launcher不会搜索alpha、读取test或自动启动test；完成后生成固定对照ensemble_comparison.json。
- 已补旧seed0 schema1缺少score-purpose元数据的受限兼容；首轮86项单测及三种子历史固定结果回归
  已通过，需在新增兼容回归测试后重跑全量检查并完成剩余smoke，再启动。
- 最终87项单测、历史结果回归、seed0 val复现、真实data/schema2 score smoke与Adapter GPU smoke
  全通过。clean`ebf49a2`上已启动batch`fixed_ensemble_control_val_seed12_20260903_191515`，
  4组在GPU0--3并行；本地日志镜像位于`output/emotic_track_a_ensemble_control/20260903_191515/`。
- 四份运行config已核对与seed0训练参数一致；初始task0均84 steps/skipped0且无OOM/数值异常。
- 下一步等待四组完成及自动固定对照汇总；核验每组240 epochs/13950 updates/skipped0、schema2
  probabilities与指标完全一致后同步。关注matched auxiliary person-minus-full的final/average mAP，
  同时报告同seed生产方案，不把共享模型的循环配对当作独立种子显著性检验。不自动开启test。
- 四组训练已成功但初次汇总路径失败：新runner保存`val_scores/`、汇总器读取旧
  `validation_scores/`。修复需同时支持新旧且拒绝二义目录，补测试后直接重跑现有scores汇总，
  不重训、不改权重；原launcher exit1必须保留并单独记录恢复汇总。
- 修复`343ddca`已完成并通过88项完整单测；恢复汇总成功。matched auxiliary对照显示Full+Person
  相对Full+Full的final/average mAP平均提高`0.3281/0.4616`，三个配对和24个seed×task mAP均为正。
  统计修复与等计算量归因两步到此完成；不启动新的正式test。
- 下一阶段优先复用已有validation scores和样本ID，补bbox面积/长宽比/多人物metadata诊断，并以
  全局person权重0.20为锚点设计强约束的类别/框质量感知门控。只允许跨三个seed方向一致的少量偏移，
  先在validation锁定规则；锁定后才做一次held-out test评估，禁止在test继续搜索。
- 若低参数门控不能稳定超过固定0.20，再实现person CLS/patch summary辅助selector的单模型结构；
  保留full-image视觉主干，并与双模型方案按相同推理计算量报告，不回到person-only替代路线。
- 当前已进入上述门控阶段：新分支`exp/emotic-constrained-gated-fusion`实现全局alpha 0--1步长0.01、
  bbox面积/长宽比/单多人固定分层、三seed一致类别/质量方向和9个小delta组合。下一步提交推送后在
  新服务器worktree运行完整单测；再执行一次validation选择，先落盘不可变选择JSON，然后只计算该
  锁定规则的一次三种子test。输出不得包含test候选表或权重搜索。
- 本阶段已完成：全局validation赢家为Person0.25；受限门控base0.20/class+0.05/quality±0.025
  进一步通过三seed门槛。锁定test为`32.8380 ± 0.4002`，仅比固定0.20高`0.0117`，不再细搜
  静态权重或bbox阈值。
- 下一阶段建议实现train/calibration监督的共享样本级可靠性MLP：输入bbox几何、两视图置信度/熵/
  disagreement，输出一个限制在0.10--0.35的Person权重并正则到0.20。禁止按test或未来task定规则，
  三种子validation锁定正则后只做一次test；若仍无实质增益，再转Person token辅助selector结构。

## 已完成的三种子正式结果与本轮来源

1. 锁定probability融合full0.80/person0.20已完成正式test：final mAP`33.2672`，超过同批full
   `32.5365`共`0.7307`。8个task mAP/F1均提高，当前不需要重跑seed0。
2. 结果、test scores、日志与固定融合摘要已同步本地，完整性和哈希核验通过；详见
   `output/emotic_track_a_dual_view_formal_test/20260903_145816/analysis.md`。
3. 用户已要求固定现有结构、训练与融合规则补seed1/2配对确认，不再使用test调alpha/mode/threshold。
   已核查171份config：旧full seed1/2没有逐样本scores/checkpoint，不能复用融合；person尚无结果。
   新分支`exp/emotic-dual-view-seed12`参数化seed并编排GPU0/1的seed1 full/person及GPU2/3的seed2。
   实现`d2442ee`已推送并建立独立clean工作树；75项完整单测和GPU smoke通过，四个训练进程
   已在batch`dual_view_locked_formal_seed12_20260903_174938`启动，config除seed/Git外与seed0完全一致。
4. 论文结论区分seed0最佳与三种子均值，计入双模型双视图计算成本。若做方法归因，考虑后续等计算量
   full+full集成对照，不能把双视图收益全部归因于Adapter或letterbox。
5. 四组训练现已完整成功；原自动融合因sigmoid全表/batch64的float32差异触发anchor严格校验而失败。
   已通过原batch64精确重建指标并保持锁定融合路径不变，离线完成seed0/1/2汇总，未放宽容差或重训。
   70个结果文件已同步并校验；汇总位于该batch本地`analysis_recovery/formal_seed_summary.json`。
6. 当前正式报告：融合`32.8263 ± 0.4025`，full`32.1562 ± 0.3701`，配对提高
   `+0.6701 ± 0.0670`；三个seed全部8-task mAP均改善。forgetting平均`+0.0519`，仍略差。
7. 下一次开发先修复通用离线anchor重建并加浮点并列分数回归测试；未来score dump保存实际probabilities。
   本次仅产物分析恢复，业务源码尚未修复，不应原样重跑launcher或覆盖历史失败记录。
8. 下一轮实验建议固定0.8/0.2在validation比较等预算full+full和full+person；可复用seed0两视图val，
   补seed1/2两视图四组val，配对辅助seed一致以控制集成随机性。随后按框质量/遮挡/人物大小诊断，
   再考虑轻量person-guided Selector。以上仅计划，尚未开始，不继续扩容Adapter或在test调参。
9. final validation mAP优先，average/task5--7其次；类别AP/F1/forgetting仅作为解释指标，不恢复
   用户已经撤销的逐类硬否决门槛。注意双模型计算成本及仅三种子的统计局限。

## 历史记录：阶段二ASL局部8组正式test（已完成）

1. layer1已以正式seed0 final mAP`32.5365`超过layer8旧冠军`32.4193`，差值`+0.1172`；
   average mAP、cF1、oF1和forgetting也全部改善，8个task mAP均未下降。当前最优配置只把
   Adapter zero-based层索引从8改为1，其余保持原冠军参数。
2. 首批15组已经全部完成且skipped0。layer1局部网格最高仅b32/LR3e-4的`32.1281`；
   single7 FP32为`31.7931`，均未超过当前冠军。
3. 归一化多层最高为`[1,2]` b16/scale0.05的`32.3233`，低冠军`0.2132`；已有`[1,2]`
   b32/scale0.05仅`31.7764`，说明该组合扩大容量明显不利。
4. 追加5组每层b32上界正式test已全部完成并同步。最高`[1,4]` b32/s0.05仅`32.2213`；
   其余为`31.6235--32.0605`，没有配置超过`32.5365`。
5. 20组统一结论已经满足停止条件：固定single1 b32/LR4e-4/scale0.1，停止所有多层、
   bottleneck和Adapter LR扩张。下一步只能转ASL局部微调或稳定性复核。
6. 首批15组已经独立同步并分析，结果包SHA-256为
   `b6eb43e335ec0031f36d022ac701ff80aba0f78c29be27af393e906221169cbb`；无需再次下载。待追加5组
   已另包同步，SHA-256为`72995ac436e75d0f9d51eff3da2c0c1c0823cbc8051b47c4b13d3b7e8eb37698`。
7. 阶段一`image_token_asl_layer1_lr_scale_formal_seed0_20260901_171236`已完成并同步。同批
   LR4e-4/scale0.1精确复现`32.5365`并保持第一；次优LR5e-4/scale0.075为`32.3851`，
   LR6e-4不占优，因此不补7e-4。
8. 阶段二`image_token_asl_layer1_asl_local_formal_seed0_20260901_182542`已启动：固定layer1/
   b32/LR4e-4/scale0.1，运行ASL锚点、gamma-neg8/12、clip0.0375/0.075及gamma-pos
   0.25/0.5/1.0共8组正式test，GPU0--7各一组、无checkpoint。
9. 阶段二只按完整运行后的final mAP判断是否超过`32.5365`；若gamma-pos边界1.0成为冠军，
   再考虑向1.5扩展，否则ASL局部搜索收口。average mAP、F1和类别AP只用于解释。

## 已完成：容量/LR局部正式搜索

1. 用户已将目标改为尽快最大化正式test final mAP，允许个别类别下降。按final/average
   validation mAP选出b16/LR4e-4和b64/LR4e-4两个候选；原类别/F1/forgetting
   硬门槛仅保留为观察指标。
2. 两组seed0完整8-task held-out test已于2026-08-31 00:35在GPU0/1并行启动并完成，batch为
   `image_token_asl_capacity_formal_seed0_20260831_003546`。两组固定layer8、LR4e-4、scale0.1、
   ReLU、independent、主模型BCE + Adapter ASL 9.8/0/0.05、FP32且TF32 off。
3. b16/b64均完成240 epochs、13950 updates、skipped0，无OOM、NaN或写盘异常。final mAP
   分别为`32.0269/31.3193`，均未超过历史b32冠军`32.4193`；b16明显优于b64。
4. 结果包已同步本地并通过SHA-256校验，不含checkpoint。历史冠军的数值模式为
   `AMP=true, TF32=true`，新两组为`AMP=false, TF32=false`，容量与精度模式同时改变。
5. 用户已确认同时并行执行两阶段。b16/LR4e-4的AMP/TF32-on正式test与以b32/LR4e-4为
   基线的scale`{0.025,0.05,0.1,0.2}` × activation`{ReLU,GELU}` 8组validation已一次启动。
6. 新批次`20260831_114209`已完成并同步。b16 AMP/TF32-on正式test final mAP为
   `31.3796`，低于历史b32冠军`1.0397`；不再保留b16为正式候选。
7. 8组scale×activation中5组完整成功；`0.1/GELU`、`0.2/ReLU`、`0.2/GELU`在task3因
   非有限logits失败。有效结果中原`0.1/ReLU`在final、average和task5--7平均mAP三项均第一，
   final mAP为`42.6673`；停止scale和activation搜索。
8. 用户考虑validation与test耗时接近后，明确授权跳过validation，直接将bottleneck
   `{24,28,32,40}` × Adapter LR`{3e-4,4e-4}` 8组放入seed0完整held-out test。
9. 批次`image_token_asl_local_capacity_lr_amp_formal_seed0_20260831_124751`已全部完成并同步；
   8组均240 epochs、13950 updates、skipped0，无OOM、NaN或写盘异常。
10. 没有新冠军：同批b32/LR4e-4精确复现`32.4193`并仍排名第一。最接近的b24/LR3e-4
    为`32.2492`，低`0.1702`；它的average mAP高`0.2668`，但task6类别组均AP低`3.5030`。
11. 统一容量/LR搜索已基本收口。若层位置正式test无新冠军，下一步二选一：保持
    b32/LR4e-4进入ASL局部微调；或实现task-dependent Adapter，task0--5候选b24/LR3e-4、
    task6--7保留b32/LR4e-4。
12. 已经用户批准删除8个明确失败/中止实验checkpoint，释放约6.48 GiB；无进一步
   删除授权。若需使非root `df` 恢复可用空间，必须另行列出已完成实验的可归档
   checkpoint并再次获得用户批准。

## 已完成：ASL gamma 搜索收口

1. FP32稳定版13组已全部完成并严格核验，同commit、240 epochs、13950 updates、skipped0且无
   数值错误。结果没有eligible winner：12个ASL的final cF1全部下降、forgetting全部恶化；
   `gn9.8/clip0.05`虽final mAP提高`0.425109`，但Sadness下降`2.088062`、cF1下降
   `0.635873`。按规则停止gamma-neg/clip扩边界，不进入gamma-pos，不启动test。
2. 当前稳定loss基线保留FP32 Image-token joint-BCE；结构搜索仍保留同层Adapter-BCE对照，
   并将9.8/0/0.05 Adapter-ASL作为主要候选，但不会放宽Sadness/Suffering门槛。

## 已完成：Image-token Adapter × ASL seed0 正式对照

1. 原Image-token BCE与`model_asl/adapter_asl/both_asl`四组均已完成；每组240 epochs、
   13950 updates、skipped0、exit code0，运行配置clean且除loss路由外完全对齐。
2. 四组final mAP为`31.676786/30.462064/32.419329/32.199410`。当前探索性最优是
   `model BCE + Adapter ASL`，相对Image-token BCE提高`0.742543`；task6/7分别提高
   `0.735797/0.742543`，task6 Sadness与Suffering同时提高`7.524682/8.239046`。
3. 不采用主模型ASL：`model_asl/both_asl`的final oRecall接近100%，oF1相对BCE下降
   `20.004362/19.356518`，表明gamma-neg9.8导致固定阈值校准坍塌。
4. 四组24个JSON/日志小文件已无checkpoint打包并同步到本地；压缩包SHA-256为
   `60cb61ebe7f64d639f351821834c95539bad149ad0abe6e1d3f4796a2d8df884`，详细分析见本地
   `output/emotic_track_a_image_token_loss_routing_formal/image_token_bce_asl_seed0_results_20260813/comparison_analysis.md`。
5. 当前没有活动的本轮实验，不启动新训练。由于本轮只有seed0且已直接观察held-out test，
   不继续基于该test调gamma、阈值、层数或容量。若要确认Adapter-ASL，应另行预注册未用于本轮
   选择的validation/独立复现实验，再决定是否补seed，而不是把本次`+0.7425`当作显著结论。

## 已收口：Task-lane Transformer Adapter 阶段 0

0. `exp/emotic-adapter-position-diagnostics` 的实现提交 `5766860` 已推送并同步；服务器20/20
   单测及GPU2/3/4 zero-based layer5/8/11 Adapter smoke均通过。loss二选一已完成：current-only
   的task6/7 mAP下降`0.757291/0.645109`，task6新类均值下降`4.452897`，Suffering下降
   `13.552041`；第二阶段已固定legacy并在GPU2/3/4/7启动normalization `none/clip` × crop
   minimum `0.05/0.50`的2×2 seed0完整8-task val-only对照已完成。crop0.50在8个task均退化；
   clip+crop0.05使task6/final mAP提升`0.134184/0.211756`、task6三类均值提升`0.484693`，
   因此第三阶段已固定`legacy_full_zero + clip normalization + crop(0.05,1.0)`并在GPU2/3/4
   启动的independent layer5/8/11均已完成。三层task6新类均值分别下降
   `0.525884/1.296133/8.770622`，Suffering分别下降`0.528539/2.105999/14.799475`；没有一层
   通过四项条件。按预定规则停止task-lane Adapter路线，不进行多层或容量扩张；下一方法方向
   需在用户确认新假设后另开分支，不再用当前正式test反复调参。
   每一步均只用seed0完整8-task validation，不能并行跳过前置选择。

   当前保留基线：Adapter disabled、`legacy_full_zero`、CLIP normalization、crop
   `(0.05,1.0)`。当前没有活动诊断实验；下一步不是继续调Adapter层数/容量，而是先提出能直接
   改善后期新类获取、稀有类排序或类别不平衡的新机制，再经用户确认后另建分支。

1. 阶段 0 主实现 `531f3f3` 已提交推送，本地和服务器主工作树已同步；test-only worktree
   未触碰。
2. 服务器 8/8 单元测试、原基线 GPU smoke 和 Adapter GPU smoke 均已通过；Adapter
   bottleneck64 单层每任务参数为 `99136`，当前总可训练参数为 `788314`。
3. 用户确认完整配置后，seed0 task0 val screen 已在 GPU 1/2/3/4 启动：layer11、ReLU、
   scale0.1，组合 bottleneck `32/64` 与 Adapter LR `1e-4/4e-4`。四组均已完成，b64/lr4e-4
   以 `59.697275` 胜出，相对 seed0 基线提升 `+2.358121`；不读取 test。
4. b64/lr4e-4 task0 seed1/2 在停止信号前已正常完成，val mAP 为
   `59.329355/56.178599`，均高于各自基线；按老师意见不再增加 task0 多 seed 确认。
5. b128/lr4e-4 seed0 val mAP `56.824802`，比 b64 低 `2.872474`，已淘汰；正式配置固定为
   b64/lr4e-4。
6. 完整 8-task seed0/1/2 正式实验已在 GPU1/2/3 启动，run ID
   `multi_lane_task_lane_adapter_b64_lr4e4_seed012_20260811_160927`。三组均已完成并通过
   240 epochs/8 tasks/skipped0/exit code0 检查；五项均值为
   `31.128461/31.994054/48.878881/38.599579/4.869595`。
7. 当前 Adapter 相对基线的五项变化为
   `-0.171025/+0.182944/-0.230322/+0.601003/+0.081138`。下一步先分析逐 task/逐类曲线，
   重点解释 average mAP 提升但 final mAP 和 forgetting 变差；在找到后期退化原因前不合并
   main，也不盲目扩大 Adapter。
8. 无 checkpoint 的17文件包已下载并解压到本地；正式三种子结果与诊断已写入上下文。
9. RNG隔离与 `copy_previous` Adapter warm-start 已由提交 `313618c` 推送并同步；默认
   `independent` 保留上一轮可复现性。服务器10/10单元测试与GPU1 Adapter smoke通过，
   smoke可训练参数 `788314`、初始logits最大差 `9.1552734375e-05`；未启动训练。
10. seed0完整8-task val-only warm-start已在GPU1完成：b64/lr4e-4、layer11/ReLU/scale0.1，
    run ID为 `task_lane_adapter_full_val_seed0_b64_lr0.0004_copy_previous_20260811_174404`。
    GPU2 clean disabled配对对照 `multi_lane_disabled_full_val_seed0_paired_clean_20260811_174847`
    同样完成。task6/7 mAP下降 `0.334822/0.448594`，task6 Sadness/Suffering AP下降
    `8.788894/10.703310`，三项继续条件全部失败；停止继续堆叠task-lane Adapter容量，不跑
    新的test调参。分析脚本提交 `3d7c5aa` 已同步且服务器13/13测试通过。下一步应转向
    非task-lane容量扩张方向，先由用户确认新的方法假设。

## 已完成：当前仓库 Track-A 三种子复现

1. 已完成复现实现提交推送、服务器同步、4/4 单元测试、checkpoint/输出零误差核验和
   GPU smoke；test-only worktree 保持原状。
2. 正式三种子实验、结果汇总、无 checkpoint 归档、SSH 下载和本地解压均已完成；五项
   mean/std 与注册结果完全一致。
3. 如需进一步审计，检查本地 `output/emotic_track_a/<run_id>/synced_files/` 中的逐 task
   指标、逐 epoch 历史和四个日志；服务器 checkpoint 继续保留，不同步到本地。
4. 后续方法改动已进入独立 Adapter 实验分支，当前复现分支保持冻结。

## Git 迁移后续

- 本地和服务器主工作树已共同跟踪 `origin/fix/independent-git-worktrees`，当前基线为
  `feature/clip-vit-b16@0b59138`。
- 迁移文档和 `.gitignore` 已纳入 `fix/independent-git-worktrees`；后续两端同步该分支时
  继续坚持本地 push、服务器 `git pull --ff-only` 的流程。
- PyCharm Automatic Upload 保持关闭；确认部署配置永久排除 `.git/` 后，SFTP 也仅用于
  数据、日志、输出和 checkpoint 等未纳入 Git 的产物。
- test-only worktree 保持未提交状态，后续应在其现有分支中单独审查并保护两处代码修改、
  两个运行脚本和数据集符号链接，不与主工作树迁移提交混合。
- 如需恢复迁移前 DDP 或 test-only 工作，优先从安全分支、命名 stash 或备份 patch 创建
  专用恢复分支；不要在当前工作树直接 `stash pop`，也不要使用硬重置。

## 最高优先级

0. 验证并运行 EMOTIC B5-C3 CLIP patch baseline 的纯 test 重训。

   - 服务器额外 worktree 分支：`fix/emotic-test-only-clip-vit-b16`；主工作树当前为
     `fix/independent-git-worktrees`，不要混用两者的未提交内容。
   - 入口：`run_emotic_b5c3_clip_vit_b16_patch_test_only_30ep.sh`。
   - 保持历史训练配置，只将 eval split 从 `val+test` 改为 `test`，并保存 checkpoint。
   - 启动前检查 GPU 状态；不得停止或改动服务器上其他用户的实验。
   - 完成后同步 log 和 output 下的 detail HTML/JSON；checkpoint 较大，可留在服务器。
   - 对已有 checkpoint 的其他模型，使用 eval-only 纯 test，不重复训练。
   - 已在独立 worktree 分支 `fix/emotic-test-only-clip-vit-b16` 的 GPU1/tmux
     `emotic_clip_b16_testonly_30ep` 启动；等待 8 tasks 全部完成后核对 checkpoint、
     HTML/JSON，并与历史 val+test 指标逐类比较。
   - B5-C3 已完成；下一步核验/同步产物并分析纯 test 与 val+test 的指标差异。
   - joint-training upper bound 纯 test 已在 GPU0/tmux `emotic_upper_testonly_gpu0`
     启动；完成后同样核验 checkpoint、HTML/JSON，并计算新的 incremental-to-upper-bound
     gap。

1. 在 `feature/emotic-ddp-semantic-tau2` 验证并运行 EMOTIC B5-C3 迁移实验。

   - parser、数据集类别数/任务划分、情感 prompt、静态编译和模型/报告 smoke 已完成。
   - 正式配置：Split-EMOTIC、full image、B5-C3、20ep、batch8、
     official semantic paper recipe、PCD tau2/gamma0.7。
   - 正式入口：`run_emotic_ddp_official_semantic_tau2_20ep.sh`。
   - 预期产物：训练日志、checkpoint、8 个 task 的 score dump、class order JSON、
     per-class/task HTML 和 JSON。
   - 1ep real-data smoke 已通过 `ddp_emotic_tau2_smoke_gpu0` 在 GPU0 启动；
     当前无 OOM，完成后检查 NaN、8-task 流程和产物完整性。
   - smoke 通过后，再向用户汇报完整配置并确认是否启动正式 20ep 训练。
   - 用户已确认将正式协议改为与历史 EMOTIC 对照一致的 30 epochs/task；正式脚本为
     `run_emotic_ddp_official_semantic_tau2_30ep.sh`，计划在 GPU0 的
     `ddp_emotic_tau2_30ep_gpu0` 运行。batch 使用 8×32 accumulation 等效 256。
   - 正式 30ep 已启动并稳定进入 task0；后续等待 1ep smoke 和正式实验完成，
     同步 log/output 后分析 mAP、amAP、OF1、CF1、margin 与逐类指标。
   - smoke 和正式 30ep 已完成。下一步先用服务器 30ep checkpoint 做 eval-only
     PCD sweep：`pcd off/tau1.0/tau1.25/tau1.5/tau2.0`，固定 threshold0.8；
     同时保留 threshold0.5 作为诊断。该步骤只改善 calibration，不改变 mAP。
   - ranking/margin 的下一轮短对照优先级：
     1. 每 task 重置 paper scheduler/LR，验证后续情感 prompts 是否因持续 scheduler
        在 task1 后降到 `5.9e-5` 而欠拟合；
     2. 保持 full image 主流，增加 full+person-crop 双视图/特征融合诊断；已有纯
        person-crop baseline mAP `30.75`，不支持直接改成 crop-only；
     3. 针对 rare classes 对照 class-balanced loss 或 positive reweighting，这属于
        EMOTIC extension，需与严格 DDP recipe 分开报告。
   - 重点观察 class-wise margin 近零或反向的类别：
     `Embarrassment/Sensitivity/Disquietment/Doubt/Surprise/Esteem/Yearning`。

1. 当前已完成 margin-first 代码改动，下一步应先验证这些改动是否真的扩大正负 margin。

   已实现：

   - 新增 `--ddp_text_init random|same|semantic`，默认 `random` 保持旧实验可复现。
   - 新增 `--ddp_positive_text_template` 与 `--ddp_negative_text_template`，`semantic` 初始化时用模板前缀分别 seed positive/negative learnable text prompts。
   - 新增 per-class 和 overall margin 分解诊断：正样本 margin 分布、负样本 margin 分布、`margin_gap_mean`、正/负样本 raw `ddp_prob` 大于 0.5/0.6 的比例。

   下一步实验优先级：

   - 先用 VOC B0-C4 跑 3 epoch：`random` control vs `semantic` text init。已完成。
   - 两组都使用当前最佳结构：`pooled_cls + prompted + clip + CLIP normalize + tau3/gamma0.7`。
   - 结果：`semantic` final mAP/OF1/CF1 为 `83.87/70.26/70.64`，优于 `random` 的 `82.34/66.73/67.89`。
   - 但 `semantic` 没有提高 `margin_gap_mean`；final gap 从 `random=0.1688` 降到 `semantic=0.1356`，两组 `pos_ddp_prob_gt_0_6` / `neg_ddp_prob_gt_0_6` 都为 0。
   - 因此 semantic init 暂时作为更好的主配置候选，但它没有解决 raw margin 尺度不足；下一步继续做 text-only/visual-only branch ablation。已完成。

   branch ablation 结果：

   - `semantic 20ep`: `84.27/70.54/72.57`，当前最高 mAP。
   - `text_frozen 3ep`: `82.32/71.16/72.77`，当前最高 OF1/CF1，说明固定 semantic text anchors、主要训练 visual prompts 是下一条重点路线。
   - `visual_frozen 3ep`: `82.47/68.77/69.78`，低于 text_frozen，说明 visual prompts 对 fixed-threshold F1 更关键。
   - `positive-only 3ep`: `81.25/70.99/71.58`，更偏 precision。
   - `negative-only 3ep`: `81.38/68.41/72.41`，更容易过预测。

   最新验证：

   - `semantic text frozen 20ep` 已完成，final `80.84/68.22/71.30`，较 3ep 全面退化；
     predicted positives 墠到 `10475`，主要问题是 precision 下降和过预测。
   - `semantic positive-only 20ep` 已完成，final `83.06/70.09/72.61`；
     mAP/CF1 较 3ep 提升，但 OF1 下降，且没有超过 full semantic 20ep 主线。
   - seed1 复验显示 full semantic 3ep 高度稳定，text-frozen 3ep 的高 F1 有明显随机性。

   下一步优先级更新：

   - full semantic text+visual prompts 恢复为默认主线。
   - 先用已有 full semantic/text-frozen/positive-only 20ep checkpoint 做 eval-only
     threshold/PCD sweep，确认 calibration 可恢复的上限。
   - 做训练调度短对照：优先比较 `3/5/10/20 epoch` 或降低 prompt LR，重点监控
     predicted positives、precision、recall 和 `bicycle/chair/bottle/car`。
   - 对照论文官方实现核对 optimizer、实际 prompt LR、scheduler/warmup、visual prompt
     初始化、text prompt 是否更新，以及论文约 `0.49M` 参数统计口径。
   - 已确认当前实现没有实际使用 `warmup_epochs/warmup_lr/min_lr`，只使用裸
     `CosineAnnealingLR(T_max=epochs)`；下一轮修改前应先查明论文官方调度，并补成
     可切换配置，保留当前行为用于 control。
   - mAP 优化以 class-wise ranking 为目标，优先观察
     `chair/bottle/tvmonitor/pottedplant/diningtable/sofa/car` 的 AP；
     threshold/PCD sweep 主要改善 F1/calibration，不能作为提升 mAP 的主手段。
   - 如果严格论文配置核对后 raw margin 仍不足，再考虑 margin regularizer；
     该项必须标记为 DDP extension。

   官方 supplementary 核对后的修正：

   - 官方实现没有 warmup，也不是 raw margin train；它使用
     `paper_attention + fixed scale 100 + summed binary-softmax BCE * 0.03`。
   - 官方 optimizer/scheduler 路径已实现为可选配置：
     `continual Adam(lr=5.9e-3) + MultiStepLR([0,20], gamma=0.1)`。
   - 官方数据增强路径已实现；服务器正式运行前需安装
     `randaugment==1.0.2`。
   - `randaugment==1.0.2` 已安装；NumPy 1.26 的 `np.int` 兼容问题已修复并验证。

   下一轮三组短实验应按单变量逻辑组织：

   - A：当前 full semantic control，只把 aggregation 改成 `paper_attention`，
     判断官方 token attention 是否直接提高困难类别 AP。
   - B：完整官方 recipe，使用 random class-specific text prompts、
     paper loss/optimizer/scheduler/transform 和官方 PCD。
   - C：完整官方 recipe + semantic text init，判断 semantic 初始化是否仍能在
     官方 aggregation 下提供额外收益。

   三组首先跑 3 epoch 做结构筛选，重点比较 last/average mAP 以及
   `chair/bottle/tvmonitor/pottedplant/diningtable/sofa/car` 的 AP；选出候选后再跑
   20 epoch。raw train 只作为后续诊断，不进入论文复现主表。

   三组已完成，当前结论：

   - `official semantic 3ep` 是明确主候选：last/average mAP `88.03/93.32`。
   - 按用户当前要求，优先直接跑优化版 official semantic：
     `run_voc_ddp_official_semantic_tau2_3ep.sh`，随后立刻运行
     `run_voc_ddp_official_semantic_tau2_20ep.sh`。
   - 该优化版保留 official semantic recipe，只把 PCD 改为
     `tau_max=2.0,gamma=0.7`，保持主指标 threshold 0.8。
   - 根据 score dump，tau2 最接近当前 threshold0.6 的 oracle 决策边界；预计主要恢复
     recall，同时尽量保持 official semantic 的高 mAP。
   - 如果 3ep 出现明显过预测，再补 `tau2.5/gamma0.7` 或 `tau3/gamma0.7`。
   - tau2 3ep 已完成，final `mAP/amAP/OF1/CF1=88.03/93.32/79.44/78.69`；
     主阈值 0.8 已是 global oracle threshold，说明当前无需先补 tau2.5/tau3。
   - tau2 20ep 已完成，final `mAP/amAP/OF1/CF1=88.52/93.41/72.78/76.36`。
     ranking 较 3ep 小幅提高，但 tau2 在 20ep 出现过预测；global oracle threshold
     移到 `0.9`。
   - 下一步第一优先级不是重训，而是基于 20ep checkpoint 做 eval-only
     `tau_max=2.5/3/4, gamma=0.7` 对照，固定 threshold 0.8，选择 precision/recall
     更平衡的 PCD。该实验只改变校准，不会改变 mAP。
   - mAP 优化随后聚焦跨任务退化最严重的 `bottle/chair/bicycle/cow`。先从 score dump
     分解这些类在后续任务中的正负样本 margin 漂移，再决定是否需要类别级 PCD、
     current-task hard-negative 采样或 replay；后两项属于 DDP extension，不能混入
     严格论文复现主结果。
   - 为严格论文对照，仍需单独完成 official random-init 20ep B0-C4；semantic init
     是当前增强版本，不能代替官方默认初始化的复现结果。
   - 当前最佳 tau2 20ep 实现及脚本已通过提交 `5ac25a8` 推送到远端功能分支；
     后续实验应以该提交为基线，避免混入服务器工作区的无关修改。

1. 增加严格 DDP probability / score calibration 诊断，先回答当前 gap 是结构问题还是评估/校准问题。

   背景：

   - `pooled_cls + prompted + raw cosine` 3 epoch final mAP 为 `81.71`，但在项目主阈值 `sigmoid(logits)>0.8` 下 OF1/CF1 为 0。
   - 这说明排序能力和固定阈值 F1 已明显解耦，继续只看 scaled logits 的 F1 不足以判断 DDP 结构是否正确。

   已实现：

   - `clip_ddp` forward/diagnostics 保留 `s_pos`、`s_neg`、`margin=s_pos-s_neg`、`ddp_prob=sigmoid(margin/tau)`、`scaled_logit=logit_scale*margin/tau`。
   - 新增 `--ddp_eval_score_mode logits|probability`，其中 probability 模式直接对 `ddp_prob` 阈值化，不再额外 sigmoid。
   - 新增 dense threshold sweep `0.1 ... 0.9`，并输出 global oracle threshold 和 per-class oracle F1 诊断。
   - 新增 `--ddp_score_dump true`，保存每个 task 的 `y_true/eval_score/s_pos/s_neg/margin/ddp_prob/scaled_logit/class_ids`。
   - 新增 VOC task class order / seen class order 日志，核对论文 lexicographic protocol。
   - 新增 `--clip_normalize_input true`，使用 CLIP mean/std，并可与当前 no-normalize/ImageNet normalize 对照。

   待运行：

   - 服务器静态检查和 parser smoke。已完成。
   - 用已有 checkpoint 做 eval-only：同一模型分别跑 `logits` 与 `probability` score mode。已完成。
   - 开启 score dump，分析 oracle threshold 下 F1 是否接近论文。已完成初步分析：strict probability 不改善 F1，raw margin 尺度过小。
   - CLIP normalize 3 epoch 对照已完成，结果显著优于 no-normalize。

   当前下一步：

   - 跑 VOC B0-C4 20 epoch 主候选：`pooled_cls + prompted + clip + CLIP normalize + tau3/gamma0.7`，保存 checkpoint。已完成，final mAP/OF1/CF1 为 `82.95/67.32/68.90`。
   - 当前最高优先级改为 margin-first 排查：先跑短实验比较 `ddp_text_init=random` 与 `semantic`，同时用新 margin summary report 读取 per-class positive/negative margin gap。
   - 增加 margin summary report：per-class positive/negative margin 分布、margin gap、raw probability 分布和过阈值比例。已完成代码实现，等待服务器检查和短实验验证。
   - 然后做 text/visual/polarity prompt ablation，判断 margin 拉不开来自 text prompt、visual prompt 还是 negative branch。
   - semantic positive/negative text initialization 已完成代码实现；如果仍不足，再考虑 margin regularizer，并明确标为 DDP extension。

2. 使用已补齐的 DDP 诊断/复评估能力，先完成 checkpoint 复评估再启动下一批长实验。

   目标：让同一个 checkpoint 反复评估不同 PCD 参数、aggregation 和阈值诊断，避免每改一个 `tau_max/gamma` 都重新训练 20 epoch。

   当前实现进度：

   - 已增加 DDP eval diagnostic 输出：每个 task 记录 `predicted_positive/support`、micro precision、micro recall、score/logit 的均值、分位数、正负样本分布。
   - 已让 detail report 增加 score 分布和 overall diagnostic 字段，方便判断是排序问题、校准问题还是阈值问题。
   - 已增加 checkpoint 复评估入口：读取 `--store_model` 保存的 `checkpoints.pth`，只跑 validation/test，不重新训练。
   - 已保持论文主指标使用项目默认 `sigmoid(logits) > 0.8`，诊断模式额外打印不同阈值下的 precision/recall/F1 曲线；诊断结果不作为论文对齐主表。
   - 后续所有 20 epoch 论文协议实验默认加 `--store_model`，保证训练完成后可重评估 PCD。

   已验证：

   - 已完成服务器 `multilane` 环境静态检查。
   - 已用 VOC B0-C4 3 epoch + checkpoint 复评估验证 `--eval --eval_checkpoint`。

3. 先做 DDP 结构级修正/核对，再继续长实验。

   最高优先级修改顺序：

   已完成：

   - 已增加 `ddp_logit_scale_mode`，支持 `none` 与 `clip`，把严格 DDP 的 raw cosine binary-softmax logit 和当前项目阈值兼容的 scaled logit 分开记录。
   - 已增加 visual prompt strict pre-norm 开关 `ddp_prompt_norm_mode=prompted`：先拼接 `[P; x]`，再对完整序列做 `block.norm1` 和 attention，attention 输出后切掉 prompt tokens。
   - 已增加更贴近论文抽象的 CLIP pooled visual feature 命名路径 `ddp_similarity_aggregation=pooled_cls`，即用 prompted CLS/pooled representation 与 text feature 直接 cosine。
   - 已将 `patch_mean`、`patch_max`、`cls_plus_patch_max`、`topk_mean` 加为实现级 visual evidence aggregation 诊断项，不再把它们表述为论文明确要求。
   - 已增加 prompt 训练分支开关：`ddp_train_text_prompts`、`ddp_train_visual_prompts`、`ddp_prompt_polarity`，用于解释当前 `0.819M` learnable params 与论文 VOC `0.49M` 统计不一致的问题。

   已完成结构对照：

   - `pooled_cls + prompted + raw cosine` 3 epoch final mAP/OF1/CF1：`81.71/0.00/0.00`。排序能力较好，但 raw cosine 在项目固定 `sigmoid(logits)>0.8` 主指标下预测正类为 0。
   - `pooled_cls + prompted + CLIP logit_scale` 3 epoch final mAP/OF1/CF1：`79.86/61.55/62.97`。
   - `cls + legacy + CLIP logit_scale` control 3 epoch final mAP/OF1/CF1：`77.10/61.55/64.16`。
   - 结论：`pooled_cls + prompted + clip` 是新的 20 epoch 候选；`raw cosine` 只作为论文公式/排序诊断，不作为当前固定阈值主配置。

   待做：

   - 启动 VOC B0-C4 20 epoch：`pooled_cls + prompted + clip + tau3/gamma0.7`，并保存 checkpoint。
   - 完成后用 eval-only 复评估 `tau2.5/tau3/tau3.5` 和必要的 threshold sweep。

4. 基于 VOC B0-C4 20 epoch 最佳 checkpoint 做 eval-only 校准。

   当前最佳 checkpoint：

   ```text
   ./output/voc_ddp_b0c4_cls_tau3_g07_20ep/checkpoints.pth
   ```

   当前最佳结果：

   ```text
   VOC B0-C4, cls aggregation, tau3/gamma0.7, 20 epoch
   final mAP 79.7877, amAP 87.3884, oF1 65.7037, cF1 64.7468
   pred/support 8568/7632, micro P/R/F1 0.621/0.697/0.657
   ```

   下一步先不重训，直接复评估同一个 checkpoint：

   - `ddp_pcd=false`，确认 20 epoch 后关闭 PCD 是否仍误报过多。
   - `ddp_tau_max=2.0, ddp_gamma=0.7`，看能否追回一些 recall 且不明显牺牲 precision。
   - `ddp_tau_max=2.5, ddp_gamma=0.7`，在 tau2 与 tau3 中间找固定阈值下的最优点。
   - 必要时再评估 `ddp_tau_max=3.5, ddp_gamma=0.7`，验证 tau3 附近是否已经过了峰值。

   已完成背景：

   - `tau_max=3.0,gamma=0.7` 3 epoch final：mAP 76.1613，oF1 64.2071，cF1 62.1797。
   - 同 checkpoint `ddp_pcd=false` final：mAP 76.1609，oF1 55.9951，cF1 59.0601。
   - 同 checkpoint PCD sweep：tau2/gamma0.7 final oF1/cF1 62.98/63.15，tau5/gamma0.5 final 46.40/45.95，tau7/gamma0.2 final 20.34/23.77。
   - 3 epoch aggregation 对照显示 `cls` 优于 `mean/max`；20 epoch `cls + tau3/gamma0.7` 已成为当前 B0-C4 最佳。

   当前结论：

   - `tau_max=3.0,gamma=0.7` 目前仍是主配置。
   - 20 epoch 后模型比 3 epoch 更保守，tau2/tau2.5 可能改善 recall，需要用 eval-only 快速验证。
   - `tau_max=5.0,gamma=0.5` 和 `tau_max=7.0,gamma=0.2` 明显偏保守，暂停使用。

5. 复评估和结构修正后启动 VOC B10-C2 论文协议实验。

   ```text
   dataset: Split-VOC
   protocol: B10-C2, num_tasks=6, base_classes=10
   epochs: 20
   aggregation: pooled_cls
   prompt_norm_mode: prompted
   logit_scale_mode: clip
   PCD: 先使用 B0-C4 复评估后最优 tau/gamma；若无更优则用 tau3/gamma0.7
   store_model: true
   ```

   如果 GPU0 显存 OOM，按用户要求等待，不继续调整或触碰其他人的任务。

6. 评估 visual similarity aggregation。

   当前默认 `ddp_similarity_aggregation=mean`，可能稀释 class-specific visual signal。已按同一 PCD 配置比较：

   - `mean`
   - `max`
   - `cls`

   结果：

   - `mean` final mAP/oF1/cF1：76.16/64.21/62.18。
   - `max` final mAP/oF1/cF1：71.66/59.63/59.11。
   - `cls` final mAP/oF1/cF1：77.77/64.05/63.88。

   已完成：

   - 已完成 `cls` checkpoint 的 PCD 复评估：tau2/gamma0.7、tau5/gamma0.5、tau7/gamma0.2。
   - 固定阈值 0.8 下，`cls + tau3/gamma0.7` 当前最好。
   - 已用 `cls + tau3/gamma0.7` 跑完 VOC B0-C4 20 epoch，并开启 `--store_model`。

   后续如继续拉近论文差距，再考虑结构级改动：

   - 对照 DDP 原文检查 text prompt 初始化、positive/negative class name 模板和 class token 位置。
   - 检查 visual prompt 输出聚合是否应使用原始 CLS、prompt-conditioned CLS 或 token pooling 的特定组合。
   - 分析旧类冻结后不同 task 的 prompt score drift，尤其 chair/diningtable/sofa/pottedplant 等类别。

7. 在真实 EMOTIC batch 上做 smoke 前，向用户确认完整实验配置。

   建议初始配置：

   ```text
   dataset: Split-EMOTIC
   backbone: clip_vit_b16_patch
   head_mode: clip_ddp
   ddp_prompt_length: 16
   ddp_prompt_layers: 5
   ddp_pcd: true
   ddp_tau_max: 3.0
   ddp_gamma: 0.7
   ddp_similarity_aggregation: mean
   ddp_class_chunk_size: 4
   output: ./output/emotic_clip_ddp_smoke
   log: ./logs/emotic_clip_ddp_smoke.log
   ```

8. EMOTIC smoke 通过后，再决定是否推送当前 DDP v1/PCD 本地提交。

## 已完成检查

- 服务器 `multilane` 环境静态检查通过；新增 DDP logit scale 修正后需要重新运行。
- `head_mode=clip_ddp` 与 `ddp_*` 参数解析通过。
- 结构实例化检查通过：仅 `ddp_text_prompts` 和 `ddp_visual_prompts` 可训练，optimizer 参数组 weight decay 为 `0.0`。
- dummy forward/backward smoke 通过：训练 `tau=1.0`，eval PCD `tau=3.0`，task0 只有 class `[0,1]` prompts 有梯度，切到 task1 后可训练 mask 为 `[2,3]`。
- VOC smoke 已暴露 CF1/OF1 全 0 的阈值尺度问题，已修正 DDP final logit 为 `CLIP logit_scale * (s_pos - s_neg) / tau`；重新运行 `voc_clip_ddp_smoke_scale` 后 final mAP/OF1/CF1 为 71.52/64.06/62.12。

## 后续对照实验

- `clip_ddp` + PCD on/off。
- `ddp_similarity_aggregation` 的 `mean`、`max`、`cls` 对比。
- `tau_max/gamma` 使用 COCO 风格和 VOC 风格的对照。
- 与已有 `clip_vit_b16_patch`、`clip_taskCLS_text`、SigLIP-style global scale 结果对比。

## 推送前检查

- 服务器 `git status --short --branch`。
- `git diff --stat`。
- Python 语法检查。
- forward smoke 和梯度冻结检查。
- 更新 `PROJECT_CONTEXT.md`、`WORK_LOG.md`、`TODO_NEXT.md`。
- 经用户确认后再考虑 push 到远端。

当前状态：已于 2026-06-24 将 `19417f1 Add DDP semantic prompt diagnostics`
推送至 `origin/feature/clip-taskCLS-posneg-text-head`。后续仍需完成论文实现细节核对和
VOC 对照实验，不应在现阶段合并到 `main`。

## 2026-09-01 当前Image-token Adapter下一步

1. 阶段二ASL局部8组正式test已完成；原9.8/0/0.05锚点以final mAP`32.5365`保持第一，
   且8个task mAP逐项第一。停止gamma-neg、gamma-pos和clip扩展。
2. 下一批将阶段三和阶段四合并并行：阶段三比较uniform b32与task0 b24/b28、其余task b32
   的按任务bottleneck；阶段四在uniform b32上联合比较主模型实际LR
   `{0.010,0.0125,0.015}`与Adapter专属weight decay`{0,1e-5,1e-4}`。
3. 两阶段共用原配置作为同批锚点，去重后共11组；固定layer1、Adapter LR4e-4、scale0.1、
   ReLU、ASL 9.8/0/0.05、AMP/TF32 on、seed0完整8-task test、无checkpoint。
4. 实现前需新建实验分支，增加per-task bottleneck和Adapter-only weight decay CLI、单元测试、
   GPU smoke。提交推送与服务器Git同步仍需用户明确确认；当前没有启动阶段三/四。
5. 用户现已确认运行阶段三/四；实现和11组launcher已经完成静态检查。下一步提交推送实验分支，
   服务器fetch并新建/切换独立实验worktree，运行完整单元测试和代表性task0-b24 GPU smoke。
6. 测试通过后启动batch `image_token_asl_layer1_stage34_formal_seed0_<timestamp>`。启动核验必须确认
   11份config逐字段正确、GPU0--2双进程仍有安全余量、所有组epoch1 skipped0且无非有限值。
7. 上述检查已完成，正式batch为`..._20260901_203100`，当前11组均正常运行。完成后按final mAP
   排名，并分别回答：task0小容量是否超过uniform b32；主模型LR与Adapter weight decay是否存在
   稳定交互；只有超过`32.5365`的配置才成为新冠军。
8. 11组已完成并同步；没有超过`32.5365`。停止task0 b24/b28。下一批若继续，固定其他结构，
   运行实际主模型LR`{0.014,0.0145,0.015,0.0155}`×Adapter WD`{3e-6,1e-5}`八组，仍以同批
   `0.0125/WD0`作锚点；只有final mAP超过锚点才升级冠军。
9. 用户纠正未知未来任务约束后，取消task-dependent LR建议。下一阶段改为9组全局统一参数
    直接test：LR`{0.014,0.0145,0.015,0.0155}`×WD`{3e-6,1e-5}`加原冠军锚点。
10. 该批完成后只选择统一全局配置。随后才进入固定optimizer update预算实验；任何动态规则
    必须对所有task使用同一预定义公式，不能按已知task编号或test难度手调。
11. 9组launcher已在服务器安全等待GPU释放，当前没有训练进程。自动启动后需核对9份config、
    GPU0双进程余量、epoch1的84 steps/skipped0以及错误日志；等待期间不要重复启动第二批。
12. 8组已完整结束并同步；第9组LR0.0155/WD1e-5因外部显存占用失败后已在GPU1从头安全补跑。
    等补跑产生完整`seed_summary.json`后，补同步该run及日志，验证240 epochs、13950 updates、
    skipped0，再生成9组最终排名与正式小结果包。
13. 当前临时结论是锚点`32.5365`仍领先，LR0.015/WD1e-5以`32.5023`接近且average mAP/F1更好。
    在第9组完成前不启动固定更新预算或一致性正则实验，避免并行阶段混淆结论。
14. 第9组已完成，final mAP`31.8789`，9组均未超过`32.5365`；全局LR×Adapter WD搜索停止。
15. 下一阶段固定冠军LR0.0125/WD0以及既有Image-token Adapter结构，新增按optimizer updates终止和
    按updates调度cosine的入口。使用同一预声明预算作用于全部task，不读取未来task难度。
16. 计划8组为原30-epoch control，加每task updates`900/1200/1500/1800/2100/2400/2700`。
    实现后先补单元测试和GPU smoke；按照当前用户要求，正式对比直接运行seed0完整8-task test，
    继续标记exploratory。只有final mAP超过`32.5365`才升级冠军。
17. 用户要求三个机制阶段并行一次跑完。实现已完成：阶段一8组；阶段二residual/cosine各
    `1%/3%/10%`共6组；阶段三learnable gate init`0.025/0.05/0.1/0.2`共4组，总计18组。
18. 下一步提交推送`exp/emotic-image-token-training-mechanisms`，服务器审计全部worktree后创建新的
    clean独立worktree；Automatic Upload写入primary的副本必须逐文件备份并恢复，不触碰test-only。
19. 在服务器`ddp`环境运行完整单元测试，再分别运行control、10% residual regularization、
    learnable gate0.1三种真实CLIP AMP/TF32-on GPU smoke。任何梯度非有限、旧gate变化或update预算
    不精确都必须先修复，不能启动正式实验。
20. 测试通过后启动18组batch。启动核验包括18份config全部记录clean同一commit、control精确保持
    epochs模式、7个预算值正确、6个正则配置含30-update calibration、4个gate配置各多8个总参数，
    每卡2--3进程仍有安全显存、首轮无OOM/non-finite/skipped。
21. 服务器50项单元测试和四种真实CLIP GPU smoke已全部通过。下一步将本次验证上下文commit推送并让
    独立实验worktree`git pull --ff-only`，然后启动batch
    `image_token_asl_layer1_training_mechanisms_formal_seed0_20260902_150731`。
22. 18组已全部安全启动且配置/显存/首轮数值核验通过。当前只需等待完成；不要重复启动、不修改运行
    worktree。结束后验证18份complete summary、各预算组总updates=`目标×8`、epoch组13950 updates、
    skipped0和无错误，再打包同步小结果。
23. 分析时分阶段排名：阶段一先比较final mAP并以average mAP破平；阶段二分别判断residual/cosine；
    阶段三同时报告final mAP和8个learned gate终值。若不同阶段各有赢家，再只补一组赢家组合确认。
24. 18组已完成并同步；三阶段均未超过`32.5365`，因此取消组合确认。固定updates、Adapter输出正则、
    learnable gate三条路线停止，继续保留原30-epoch/fixed-scale0.1/no-reg冠军。
25. 若继续优化，优先使用对所有task统一的exposure-based epoch/scheduler或仅依据当前task validation的
    同一early-stop规则，不按task编号或未来难度手调。正式论文结论前必须锁定配置并做paired 3 seeds；
    已查看test的所有seed0结果仍标记exploratory。
26. 用户已确认先执行统一epoch搜索。新分支`exp/emotic-image-token-epoch-search`实现8组
    `18/22/26/30/34/38/42/48` epochs一组一卡launcher、固定冠军单组runner和严格自动汇总器。
27. 提交前运行Python编译、两个shell语法、epoch汇总器单测与完整现有测试；提交推送后必须审计服务器
    所有worktree，并使用新的clean独立worktree，不能直接污染primary或test-only。
28. 服务器测试通过后启动8组batch。核对每组config仅epochs不同、8份clean同commit/tree、AMP/TF32
    on、no-checkpoint；首轮应分别形成对应run目录且task0 skipped0，无OOM/non-finite错误。
29. 完成后只按final test mAP排名、average mAP破平。内部赢家补上下3个整数epoch；48赢家补54/60；
    30保持第一则停止epoch调参并转scheduler。所有本批结果继续标记exploratory test-tuning。
30. 实现`7449b30`已推送，服务器独立worktree clean；53项完整单元测试和代表性真实CLIP
    Adapter-ASL AMP/TF32 smoke均通过。下一步提交推送本次验证上下文、服务器ff-only更新后立即启动
    8组正式batch，并核验8份config、首轮steps/skipped与显存。
31. 正式batch`..._20260902_171919`已一组一卡启动，8份clean config和task0首轮随机轨迹/84 steps/
    skipped0已核验，显存与错误扫描正常。当前只等待完成，不重复启动；结束后运行严格汇总器，并只
    同步JSON、manifest、launcher status与日志的小结果包，不同步checkpoint。
32. 8组已全部完成并同步。30 epochs以final mAP`32.5365`保持第一；26 epochs虽把average提高
    `0.0495`，但final低`0.1684`且task5--7均下降。34以上训练loss继续下降而test全面退化，停止
    epoch搜索，不补相邻整数epoch。
33. 下一阶段固定30 epochs和其余冠军参数，只实现对所有task相同的scheduler网格；仍以同批30-epoch
    current cosine为锚点。scheduler若不能稳定超过`32.5365`，结束单视图参数搜索并开始
    full image + person crop双视图低参数融合诊断。
34. 阶段B代码已实现：8组为cosine anchor、相对min1%/10%、warmup5%/10%、linear、constant和
    multistep18/26 gamma0.1；主模型和Adapter共享相对LR曲线，历史anchor路径保持原样。
35. 下一步提交推送`exp/emotic-image-token-scheduler-search`，服务器审计worktree并创建新的clean
    scheduler工作树；运行完整单元测试和scheduler LR轨迹/GPU smoke，通过后8卡一组一卡启动。
36. 启动核验必须检查8份config仅scheduler字段不同、共同clean commit、30 epochs/13950 updates目标、
    task0首轮LR符合预期且skipped0。完成后按final mAP/average mAP排名，不因单类变化否决。
37. 实现`58eb233`已推送，服务器scheduler工作树clean；60项完整测试、8种LR轨迹审计和真实CLIP
    Adapter-ASL AMP/TF32 smoke均通过。下一步提交本次验证记录、服务器ff-only同步后立即8卡启动，
    并核验8份config及各自首轮/关键epoch LR。
38. 正式batch`..._20260902_185259`已一组一卡启动；8份clean config、首轮LR/loss/84 steps/
    skipped0和显存均核验通过。当前只等待完成，不重复启动；结束后严格核验240 epochs、13950 updates、
    全LR轨迹和错误日志，再打包同步JSON/日志且不含checkpoint。
39. 8组已全部完成并同步。原cosine以`32.5365`保持第一；multistep虽把average提高`0.4074`，但
    task6/7回落使final低`0.2196`。其余scheduler final低`0.2867--0.9827`，阶段B无冠军。
40. 固定原30-epoch per-task cosine并关闭单视图scheduler路线。下一阶段开始full image + person crop
    双视图低参数融合；第一轮必须含full冠军锚点、同协议person-only、固定logit融合、归一化feature
    融合和全局标量gate，并保持所有task使用同一规则。
41. `exp/emotic-person-only-layer1`已实现person-only第一步：bbox margin0.15、person训练crop
    scale0.70--1.0，其他参数严格复现layer1冠军，正式test且不保存checkpoint。`d0f8e81`已推送，
    服务器63项单测、真实数据检查和GPU smoke均通过；run`..._20260903_121738`已在GPU0稳定启动。
42. 等待person-only完成后同步config/task_metrics/training_history/seed_summary和日志，不同步checkpoint；
    对比full冠军的完整8-task、逐类AP及错误互补性。只有person分支与full确有互补，才实现validation
    score dump和全局标量logit/probability融合，不直接从person-only单项高低推断融合是否有效。
43. person-only已完成：final mAP`28.7815`，低full冠军`3.7550`；8个task与最终26类全部负增益，
    当前版本停止。若继续双视图，下一步先实现body-preserving pad-to-square/letterbox、稳定sample ID和
    validation score dump；同批运行full anchor与校正person分支，validation融合不超过full则结束路线。
44. `exp/emotic-dual-view-validation-fusion`已实现letterbox person transform、稳定ID、validation NPZ
    score dump、全局logit/probability alpha融合器和两卡启动脚本。用户已确认直接commit/push；下一步
    在服务器新独立worktree运行完整单测、真实数据/score dump smoke和GPU smoke，全部通过后GPU0/1
    并行运行full/person完整8-task validation并自动离线融合，禁止读取test。
45. 自2026-09-03起，用户已明确要求开始的实验，其实验分支commit/push、服务器Git-only独立worktree
    同步、单测/smoke和已声明的非破坏性实验启动不再重复审批；main合并、删除数据、覆盖未提交改动或
    触碰test-only工作树仍必须单独确认。
46. 双视图validation已完成并同步：两组均240 epochs、13,950 updates、skipped0，score dump完整且
    对齐，无checkpoint/错误。probability alpha0.20的final mAP`43.3035`比full `42.3799`高`0.9236`，
    并在8个task上全部提高，因此通过进入正式test的预声明门槛。
47. 已完成锁定配置的seed0完整8-task held-out test：full/person训练配置不变，只应用probability
    alpha0.20和threshold0.5。final mAP`33.2672`超过旧单视图冠军`32.5365`；不在test继续搜索参数。
48. 固定test实现`c9fa74c`已推送；服务器新clean工作树的72项单测、固定选择SHA/无搜索CLI检查及
    真实Adapter GPU smoke全部通过。
49. 正式batch`image_token_layer1_full_person_letterbox_formal_test_seed0_20260903_145816`已自动完成；
    等待器正常退出，所有GPU现空闲。两组和固定融合产物齐全，不重跑、不再启动第二批seed0。
50. 两份config均为clean`c9fa74c`、reporting=test、score purpose固定、无checkpoint；240 epochs/
    13,950 updates/skipped0核验通过。固定规则复算与`fixed_test_fusion_summary.json`完全一致。
44. Image-token冠军seed1/2已完成并与既有seed0汇总：final mAP `32.1562 ± 0.3701`，相对注册
    baseline平均提高`0.8567`且三个配对seed均为正。结果已同步、哈希核对并打包；本配置到此锁定，
    不再依据seed1/2调参。论文报告时同时给出三种子均值/标准差，并说明此前seed0 test探索的边界。
45. 完成样本级人物可靠性门控实现审查和回归测试；禁止继续搜索静态alpha、bbox阈值或类别独立权重。
46. 提交推送当前实验分支；Automatic Upload若污染服务器primary，先逐文件哈希、备份并恢复，随后
    只在独立`multi-lane-main-constrained-gated-fusion` worktree执行ff-only同步，禁止触碰test-only。
47. 服务器先运行完整单测，再做真实EMOTIC图像组calibration划分/score dump smoke、compact state
    restore与真实CLIP Image-token Adapter GPU smoke；任一失败则不启动完整实验。
48. 测试通过后用GPU0--5并行3 seeds×Full/Person共6组完整8-task validation source。固定基础协议为
    30 epochs/task、main LR0.0125、layer1/b32/Adapter LR4e-4/scale0.1/ReLU/independent、主BCE+
    Adapter ASL9.8/0/0.05、AMP/TF32；train图像组90% fit/10% calibration，无完整checkpoint。
49. 只在calibration训练8个共享门控候选，并在三种子validation选择prior；必须每个seed不低于同批
    固定0.20 final mAP才可锁定。若不满足，记录拒绝并停止，test保持未访问。
50. 若validation锁定赢家，使用per-task compact states对三个seed的Full/Person test各导出一次概率，
    只评估锁定赢家一次。同步JSON/NPZ/日志和compact states，不同步冻结CLIP或完整checkpoint。
51. `2e352e0`的97项单测和全部预运行smoke已经通过。下一步提交推送本次验证记录并让实验worktree
    ff-only更新，然后检查GPU0--5连续空闲两次，启动唯一一批learned reliability gate实验。
52. batch`learned_reliability_gate_seed012_20260904_021636`已正常启动且6份config/首轮通过审计。
    当前只等待，不重复启动、不修改运行worktree。完成后先核验6×240 epochs、每task calibration/
    val score与compact state、skipped0和错误日志，再读取validation selection；未通过门槛不得test。
53. 已结束但非全流程成功：六组source训练完整，门控因train-only geometry缺少val ID中断，test未执行。
    原始产物已同步且哈希一致；固定融合final val均值43.1073，比同批Full高0.7296。不要重训基础模型。
54. 待修：显式分离train/val几何输入，预检ID覆盖；增加不同split ID且禁止test访问的端到端测试。
    然后用新目录补原定8候选×3 seeds门控validation。当前仅完成结果分析，业务修复/补跑尚未执行。
55. 用户已授权补跑，修复分支`codex/fix-learned-gate-split-routing`已实现分split几何路由与5项回归
    检查。先提交推送、服务器新建clean独立worktree并跑完整测试，再用resume脚本只补门控阶段。
56. 补跑后报告8候选三seed完整曲线；尤其task6/7校准与validation的相对固定0.20增益，以及权重std/
    分位数/锚点距离。近常数标记仅作诊断，不新增否决门槛；通过既有规则才执行锁定test。
57. 修复及补跑已完成，102项单测/真实split覆盖/GPU smoke/保存compact的val概率精确恢复通过。
    20260904_113753八候选均不合格，最高均值43.106145低固定43.107346，按原规则未运行test。
    本轮停止，不继续扩大MLP、不放宽门槛。结果/192份gate states/日志已同步并通过哈希审计。
58. 若未来继续研究，另立阶段处理小样本calibration泛化和当前task更新对旧类排序的影响；当前保留
    固定Full0.80/Person0.20。不将未胜出的门控或validation指标描述为正式test新冠军。
