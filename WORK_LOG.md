## 2026-12-29 动态 GPU 调度

19:00 核实原队列在 GPU 0 空等且无子进程，暂停旧调度进程。GPU 7 执行 B6-C5 R1 测试并通过封存、预测及人数校验，Val Last/Avg 48.99/55.03，Test 37.47/43.06。19:01–19:02 在 6、7 号卡补入 B6-C5 R2 fold1/2 和 B8-C6 R2 fold1。

13 个不同的调度单测通过，复核五组既有结果后，19:07:26 仅结束仍处于暂停状态的旧等待进程，已运行的训练与产物保持不动。新主队列识别 12 个既有分支，三组各自推进。五组指标和新增日志已同步到本地 output/emotic_order/phase2/ 和 logs/emotic_order/ 下的 flexible_snapshot_20261229_1907。

## 2026-12-29 EMOTIC 下午空卡调度

15:11 核查，B10-C4 与 B5-C3 的 R1/R2 全部完成。核验 B5-C3 封存、逐阶段预测、人数及指标，R1 Val 45.20/53.40、Test 35.71/42.69，R2 Val 46.88/52.14、Test 35.72/40.01，依次为 Last/Avg。B6-C5 R1 fold4 曾于 11:47 第 2 阶段第 22 轮 FP32 重算时显存溢出，原队列于 14:43 恢复，同轮更新成功，15:25 已进入第 4 阶段。

服务器 8 项调度测试通过。15:25 连续采样 25 次，GPU 4/6/7 的平均利用率分别为 95.8%、99.1%、94.2%，峰值显存 20394/20444/20372 MiB。三组各自的 fold3、fold5、fold6 均运行中，已检查共 35 个新轮次，更新数与计划一致，无跳步或 FP32 重试。四组指标与 B5-C3 日志同步至本地 output/emotic_order/phase2/ 和 logs/emotic_order/ 的 backfill_snapshot_20261229_1525 子目录。

## 2026-12-29 EMOTIC 并行加速

09:53 CST 核查共八组，B10-C4 R1/R2 完成。Val Last/Avg、Test Last/Avg 分别为 R1 48.37/54.52、37.77/43.18，R2 48.89/52.69、37.59/40.79。已核验验证封存和预测结果，逐阶段统计已同步至本地 output/emotic_order/phase2/B10-C4-order-results.csv。

B5-C3 R1/R2 和 B6-C5 R1 正在并行训练。调度测试 3 项通过。单组 32 次与三组 92 次采样的八卡平均利用率约为 30% 与 80%，三组时每卡显存通常约 20 GiB。比较单组基线第 2–7 轮与并行稳定后的每分支最近一轮，八卡合计更新速率由 11.27 增至 21.56 次/秒，约 1.91 倍。已核查 153 条轮次记录，未出现跳步或 FP32 重试。此测量仅涵盖视觉训练。

## 2026-12-28 EMOTIC 第二阶段 · 八卡条件启动

2026-12-28 21:39:38 +0800 启动服务器 tmux 会话 emotic_order_phase2，监测八卡。增加正式执行器和调度测试，按独立任务并行拟合 CPU 参考及门控，双重校验 Validation 封存后才读取 Test。 7 项观察器及队列测试、5 项顺序和折分配测试、9 项历史参考通路测试通过。四种协议的正式入口均在构建模型前验证参数。历史归档的验证封存和结果文件摘要核对通过。

## 2026-12-28 EMOTIC 随机类别顺序第一阶段完成

d940b88 的四项单元测试和一项回归测试通过。初次核查发现 Test 全部框与计分目标人数不同，fa9194e 分开比对原始框、可靠性与计分标签。字母序 22 阶段、154 折次及随机 44 阶段、308 折次通过。最小随机任务 827 人，六折训练最少 704 人，内层五折拟合最少 585 人。8df585e 完成八组实际标签与文本输入核查，22535e5 完成 88 次真实图片读取检查。以上均为 CPU 核查。21:26 复查 GPU 释放后，eb7f971 在 GPU 7 跑 B10-C4 R1 fold0 五阶段单轮视觉验证，批大小 4，99 次更新，跳步与重试均为 0，峰值 1,289.8 MiB。模型、优化器、调度器重载和旧分类头核查通过。两端 output/emotic_order、logs/emotic_order 共 81 个文件 SHA-256 一致。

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

预检、正式八阶段及四份正式独立复核完成。固定起点、A 已见自由、B 折外自由、C 已见 25%、D 折外 25% 的最终 Test mAP 依次为 32.9942、29.9101、33.1769、32.3559、33.1252。Task 6 全零者高分人数为 1,681、2,616、875、1,973、1,460。使用 f787821，130 份输出和日志两端 SHA-256 一致。 [完整报告](docs/d9_oof_shrink_results_20261207.md)

## 2026-12-06 全 TRAIN 折外 CLS 八任务对照完成

运行 `3442ad2`。17 项单测和八阶段真实预检通过。五折复用 Task 0，合计续训 57,150 步，均未触发 FP32 重试；正式完成八阶段 Validation 封存与 Test。固定与全量已见逐人分数逐值复现。独立复算 672 组存盘预测和 120 份主端点换图，351 个归档文件已回传并验证 SHA-256。 报告 `docs/d9_full_train_oof_eight_20261205.md`。

## 2026-12-05 Task 0 全 TRAIN 折外 CLS 对照

正式第一阶段 `48e6da0`，第二阶段评估 `aa55011`。GPU0–4 每折 30 轮、2,520 步，无 FP32 重试。16 项单测和五折端到端预检通过。Validation 封存后评估 Test，同一 Task 0 CLS 的固定和历史 BCE 分数逐值复现。独立复算 84 组存盘预测和 120 份主端点换图，188 个产物 SHA-256 校验通过。 报告 `docs/d9_full_train_oof_cls_20261205.md`。

## 2026-12-05 全 TRAIN 第二阶段损失八任务对照

独立分支 `exp/d9-full-train-loss-eight`，正式运行提交 `1795338`。12 项单测、Task 0 真实预检、48 个拟合、Validation 封存与 Test 都已完成。固定和 BCE 八阶段归档分数逐值复现，240 份换图预测独立复算。200 个结果和日志回传并逐个校验 SHA-256。 报告 `docs/d9_full_train_loss_eight_20261205.md`。

## 2026-12-05 全 TRAIN 逐图逐维门控的 Task 0 损失对照

六组同初值和 100 步训练，BCE 参数逐项重放，四项专项测试、真实预检、Validation 封存、Test 和独立复算通过。58 个产物与日志已同步并核验 SHA-256。 报告 `docs/d9_full_train_gate_loss_results_20261205.md`。

## 2026-12-04 全 TRAIN 逐图逐维融合加入类别内排序

八阶段每组全批 100 步，BCE 参数逐项复现。三项单测、Task 0 烟测、Validation 封存、Test 与独立复算均完成。三张原图像素推理抽检通过，64 个产物和日志已同步回本地并核对 SHA-256。 报告 `docs/d9_classwise_gate_20261204.md`。

## 2026-12-03 八任务 PCA 输入宽度对照

已从 86146f3 创建独立分支 codex/d9-pca-width-eight，复用既有全 TRAIN 缓存。增加可复现拟合、累计评估、换图及独立重放。 报告 `docs/d9_pca_width_eight_20261203.md`。

## 2026-12-03 三视图图文可靠性八任务

分支 codex/d9-viewclip-eight，主实验 3f31bd8，换图诊断 6953695。8 项专项、2 项回归及真实预检通过；八阶段 Val 封存后 Test、20 次匹配换图、400 次原图配对重采样及逐人重放均完成。正式与预检 135 份产物和日志已同步本地并核验 SHA-256。 完整报告 `docs/d9_viewclip_eight_20261203.md`。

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

读取用户附件并核对历史训练时序和来源。早期全局关联/摘要门控不能用最终缓存拟合冒充同步训练；最终CLS余弦相似度此前确实未做。已检查本地和远端worktree及保护树状态；建立独立实验分支准备补表，不覆盖原工作树改动。当前无新增效果数字。

## 2026-11-21 双模糊强度与自然训练份额已完成

exp/d9-blur-dose，运行提交b3a817e。GPU0将原2934个任务人次提取为168辅助清晰度版本，原自然及112首批输出准确重放。五项单元测试、两任务小跑、八阶段Val/Test与独立AP核验通过。26份产物与日志SHA-256一致。

## 2026-11-21 同图全阴性人物融合对照已完成

exp/d9-same-image-neg（运行 018a5fa）GPU0 已为 368 个新增人次提取当期 Frozen9 三路预测。CPU 使用同一训练预算完成 C、D；五项回归、前两任务真实小跑、Val 选择及八阶段 Test 通过。26 份日志与结果本地 SHA-256 校验通过。四组全部逐类 AP 独立复算最大误差 4.27×10⁻¹⁴ 以内。

## 2026-11-20 双模糊融合增加自然图排序的八阶段结果

Linux 分支 exp/d9-natural-rank，运行提交 024c541。4 项回归、真数据小跑和两组评估完毕，8 个任务留出 TRAIN 拟合 AP 均提高，Val/Test 阶段平均均回落。独立复算各人群逐阶段逐类 AP，最大误差 4.27×10⁻¹⁴。10 份结果及日志已同步校验。

## 2026-11-20 可靠 Face 人群清晰度八阶段正式结果

exp/d9-reliable-blur 在 Linux CPU 上按 76cc964 运行。四项单元测试、task0 真实小跑、八阶段 Val 封存与 Test 均通过。无可靠 Face 的分数逐值重放。独立复算 32 组比例及两套逐类 AP，11 份日志与产物同步并校验。

## 2026-11-20 等步数模型的自然图与清晰度配对消融

独立分支 exp/d9-matched-natural-a 在服务器用CPU完成八任务同底座自然A与配对A对照。逐阶段逐类重放正式固定及配对，Validation封存后评Test。七份输出和日志校验通过。 详见 docs/d9_matched_natural_a_20261120.md。

## 2026-11-20 Face 预算候选完成并锁定决定

独立分支 exp/d9-face-budget-probe 在服务器 CPU 上完成拟合和 Val→封存→Test。八个任务的两个来源 A、受控读出均重放，3 项测试通过，8 份结果与日志同步本地并核验。 详见 docs/d9_face_budget_probe_20261120.md。

## 2026-11-19 90% 原图等步数训练

远程 16 项回归和双任务 GPU 预检通过。正式第1轮核验 4,795 位分支人物、5,353 次展示、84 次更新、末批41、零跳步、批内无重复。558 位留出人物未进分支。启动时12份工件的本地与远程 SHA-256 一致。

在独立 exp/d9-holdout-equal-updates 分支接入均衡补采样、逐轮预算及学习率核验、按任务封存 A、八阶段同人群评价。远程核心采样与预算 5 项回归通过。

## 2026-11-19 可靠组三路比例拆分已完成

exp/d9-reliable-parts-20261119，协议68f0653、评估1e39bbd。完成可靠组三路分配的2×2、Val封存及Test；两个回归通过，10份文件逐一核验。复核受保护全TRAIN与90%轨迹13,950和12,570次更新及两split单路结果。

## 2026-11-19 TRAIN 组间偏移的八阶段验证完成

exp/d9-group-offset-20261119，预定协议 c64deb6，运行 aa332b7。复用八任务封存的清晰度配对 A 与同人群自然 TRAIN 预测，从零求解跨 Face 状态的每任务常数。8个偏移独立数值复算一致。训练、Validation与Test分阶段锁定，5项回归通过，两项历史读出逐阶段重放，13份日志与产物已同步本地并逐文件核验。结果 output/d9_group_offset/seed1_20261119。

## 2026-11-19 分人群替换融合比例的全人群评估完成

exp/d9-face-group-swap-20261119 协议 dbb6b57，运行代码8681bb2。CPU 对四种只读融合方案完成8阶段 Validation／Test，2项回归通过；固定、完整 A 及替换后的子群得分严格重放。10份产物已同步本地并逐文件核验。结果 output/d9_face_group_swap/seed1_20261119。

## 2026-11-19 清晰度配对平均融合的完整八阶段对照

exp/d9-paired-a-eight-20261119，预定协议4af7d93，运行209c0a7。GPU0预检，复用三任务补齐五任务共1,319条留出TRAIN任务内人物记录。8任务的两套A在CPU拟合，同一评估缓存重放固定与自然A，Validation封存后评估Test。3项回归通过，31份产物同步本地并逐份核验。结果 output/d9_paired_a_eight/seed1_20261119。

## 2026-11-19 已见与留出 TRAIN 配对实验完成

在 exp/d9-matched-source-20261119 上锁定协议并执行 GPU0 配对前向与 CPU 学习和评价，运行代码 0bbbfa2。完成8项回归、按原图匹配、两组各3任务前向、A源对照、同均值 B/C、自然 Validation 和锁定 Test。4阶段正常退出，70份文件逐一核对 SHA-256 后同步。报告 docs/d9_matched_source_20261119.md，结果 output/d9_matched_source/seed1_20261119。

## 2026-11-19 同一人物辅助证据质量实验完成

实验分支 exp/d9-paired-quality-20261119，执行提交174f838。GPU0 完成自然重放和两种配对 TRAIN 前向，修正预检中的 Face 掩码类型后12项单测和64人预检通过。Validation 封存后完成自然 Test，45份输出日志同步本地且散列一致。

## 2026-11-19 Full 下界与辅助分配完成

分支 exp/d9-aux-budget-20261119，执行版本 860388f。9项单测与64人真实预检通过，两组逐人 Full 份额完全一致。Validation 封存后完成 Test，23份结果与日志已同步且逐文件核验一致。

## 2026-11-19 全 TRAIN 分支意见不一致诊断完成

实验分支 exp/d9-disagreement-20261119，执行版本 2089a0c。GPU0 重提 task0/3 特征，复用 task6，七项测试及真实数据预检通过，Validation 封存后再评估 Test。五阶段完成，51个日志与结果已同步并逐文件核对 SHA-256。见 output/d9_disagreement/seed1_20261119。

## 2026-11-19 全 TRAIN Sadness 排名归因

实验分支 exp/d9-sadness-ranking-20261119、执行代码 2b646e6。GPU0 重提取全 TRAIN task6 特征，627名训练人物拟合低维读出并锁定，原分支未更新。两种分支来源均完成 Validation/Test、逐人排序与分路归因，五项回归、真实预检通过，41份结果与日志同步本地且散列逐一一致。见 docs/d9_sadness_ranking_20261119.md。

## 2026-11-19 中间特征可靠性监督三任务验证

实验分支 exp/d9-tcp-20261119，阶段一执行版本 a07843d、阶段二 7dc659f。服务器完成5项单测、真实 task6 预检、三任务 Validation 锁定与 Test。九份缓存核验通过，32个输出和日志已同步本地并逐文件核验。完整结果见 docs/d9_tcp_20261119.md。

## 2026-11-19 CARAN 式四组八阶段完成

exp/d9-caran-eight-20261119 运行版本92b3483。本地与服务器逐项核验101个文件，24份正式模型前向缓存、四组拟合、Validation/Test及错配归因完成，16项回归通过。结果见 docs/d9_caran_eight_20261119.md。

## 2026-11-19 八任务任务平均融合已完成

完成实验分支 exp/d9-a-eight-20261119，执行版本8c8cc83，GPU0补取五个任务TRAIN预测，八套比例封存，10项回归、两个split固定/等权和此前三个当前头均重放。33个产物及日志已同步并逐文件核验。详见 docs/d9_a_eight_20261119.md。

## 2026-11-19 人物比例收缩诊断完成

实验代码 ad23c69。CPU 三折重学 A/D，扫描101个候选后依次封存 TRAIN 与 Validation，完成 Test。11项回归与 task6 真实三折通过，9份输出与3份日志同步并逐文件核验。结果在 output/d9_shrink/seed1_20261119。

## 2026-11-19 第10层人物融合诊断完成

独立实验分支 exp/d9-task10-probe-20261118，运行版本 861b33b。GPU0完成0/3/6正式特征提取、归档重放、局部消息关闭检查、TRAIN拟合与Validation锁定后的Test；30项回归通过。正式与预检JSON、日志已同步本地并逐文件校验，原checkpoint未改。详细结果与限度见 docs/d9_task10_probe_20261118.md。

## 2026-11-18 全 TRAIN 样本级 ASL

50 项远程回归、两个真实小任务训练及 Validation/Test 通过，固定分支每任务203个张量、两 split 固定输出精确重放，跨运行预检汇总已同步并核对哈希。新进程会话 d9_full_train_asl_20261118，运行版本 d84dde5。正式 task0 前两轮约131/134秒，20次融合更新、零跳步；全 TRAIN BCE 与 ASL 的 task0 人群文件哈希相同。

## 2026-11-18 样本级融合与 ASL 对照

远程通过 48 项回归及两任务真实数据训练、Validation 和 Test 预检，全 TRAIN 预检分支与历史固定参照通过重放。GPU0 会话 d9_sample_fusion_20261118 并行启动正式八任务。初次同步的 task0 快照中，全 TRAIN 完成第 1 轮、永久 90/10 完成第 3 轮，各自当轮零跳步。ASL 已完成 30 次更新。预检总表已同步本地并核对 SHA-256。批次 output/d9_sample_fusion/seed1_20261118。

## 三动作价值诊断完成（seed1）

基于 seed1 的16份预测完成CPU复算、100次同群动作置换、组统一与Validation锁定对照；本地归档3份结果JSON和日志已与服务器核对。 见 docs/d9_three_action_results_20261118.md。

## 2026-11-18 三动作只读价值诊断

CPU 入口 scripts/emotic/d9_three_actions.py；seed1八阶段，Full 向一个有效辅助视图转移5个百分点或保持固定。

## 2026-11-18 受保护第9层人物方向监督已在 GPU0 启动

实验分支 exp/d9-direction-20261118。修复确定性CUDA单人掩码后，29项D9回归和3项置换回归通过，两个真实小任务各203个分支状态张量、两split固定输出逐值重放。GPU0正式tmux d9_direction_20261118 已完成task0至少3轮，各门控30次更新。小样本日志、归因及正式进度快照已同步本地。 结果批次 output/d9_direction/seed1_20261118/。

## 2026-11-18 第9层人物辅助收益监督

新实验分支 exp/d9-direction-20261118，实现第9层线性读出、有限转移方向标签及匹配置换、每任务300步和配对评估。进入服务器回归与真实预检。 见 docs/d9_direction_protocol_20261118.md。

## 2026-11-17 三路受保护、三种门控同期学习已启动

实验分支 exp/d9-protected-gates-20261117 已通过 13 项回归。两任务 smoke 各核对 203 个分支状态张量及两个 split 的逐人输出。GPU0 tmux d9_protected_gates_20261117 正式训练已完成 task0 前5轮，零跳步、门控有非零梯度。日志与小样本重放结果已同步到本地主工作区。训练实现 4869254。 结果批次 output/d9_protected_gates/seed1_20261117/。

## 2026-11-17 同轨迹四读出实验

新实验基于 54e167d；一次分支前向，旁路读取中间表示，门控单独更新，复用历史保护模型作核对。 见 docs/d9_protected_gates_protocol_20261117.md。

## 2026-11-17 三视图固定比例保护对照在 GPU0 启动

7 项测试、两任务真实训练和 Val/Test 快测通过。正式 task0 的 5,353 人清单哈希及两个 Face 掩码人数匹配原 fixed；前 3 轮 252 次更新，零跳步。 结果 output/d9_protected_fixed/seed1_20261117/fixed。

## 2026-11-17 固定读出下保护三分支的对照

新增 fixed_protected 的训练开关与两路反传回归测试；首轮只跑一组，从头训练并评估两个 split。 详见 docs/d9_protected_fusion_20261117.md。

## 2026-11-16 第9层中间关联预测最终 logits 比例，正式启动

GPU0 同时启动 fixed、person，GPU1 启动 static。两任务小样本训练和 Validation／Test 已完成，不可靠 Face 权重严格为零。两独立进程复核了确定性策略修复，task0／1 的三路和融合参数逐值一致。 分支 exp/d9-person-relation-logit-20261116，输出 output/d9_relation_logit/seed1_20261116/。

## 2026-11-16 第9层关联驱动最终融合比例

实现同一人物三视图载入、第 9 层关联到最终 logits 的比例学习和联合训练／评估。快测和正式训练分目录记录。 见 docs/d9_relation_logit_protocol_20261116.md。

## 2026-11-14 第15轮TRAIN交叉预测、融合目标与原图比例对照完成

实现第15轮三路共享解码分片导出、按原图OOF检验、同预算类别排序对照、70/80/90覆盖审计和10%/20%同分支样本量比较。35项测试通过；双卡八阶段Val/Test完成；历史e30与固定logits和指标精确重放。取回49份产物并核验。输出output/r1_early_fusion/seed1_20261114、logs同名目录，源状态不变。 见docs/r1_early_fusion_results_20261114.md。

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

## 2026-11-11 80/20对照开发

远程67回归通过。三路2任务2更新smoke均exit0/零跳步，P/F旧函数保护、梯度及8路径显存检查通过。首个融合smoke因TRAIN前64人再分20%后无可排序类别而拒绝；保留失败产物，TRAIN融合预检改完整当前任务人群，Val/Test仍64。新增仅smoke的finish-only入口，复用原已通过训练部分，在新fusion_preflight02目录重跑融合，避免改变训练预算或覆盖失败记录。

第一轮完整输出已同步本地。因同TRAIN排序学习未通过Val门槛，按计划新建独立分支，实现TRAIN原图留出显式入口、R1 calibration证据输入、已见/未见拟合与自动双split评估。新增3项原图/任务一致性及命令协议测试；继承7项融合梯度/冻结测试。尚未启动新分支训练，待Git-only远程回归和三路真实smoke。

## 2026-11-11 TRAIN-only第一轮开发

远程17项回归通过。首次smoke的TRAIN拟合、Val/Test缓存评估均通过，真实图像Person task0重放差0.015625；发现新融合入口关闭TF32而原图像导出set_seed(1,True)。预检图像部分恢复原数值协议，结束后恢复融合侧FP32/TF32-off。保留原失败日志/产物，修复后用新smoke02目录复验，正式尚未启动。

独立worktree从851406d创建codex/r1-train-only-fusion-20261111。新增融合nn.Module、TRAIN专用拟合/锁定后双split评估入口和7项单测，保留历史入口。源缓存task0–7共29580条记录、GPU0空闲。主树/test-only状态已检查并保留。Python编译及diff格式检查通过；本地缺torch，数值回归将在远程独立worktree运行，通过后自动smoke和正式评估。

## 2026-11-10 Frozen9 Smooth-AP 温度实验完成

分支 `exp/r1-frozen9-temperature-fusion-20261110`，运行提交 `9ef3acd`。16 项回归和 task0/1 真数据预检通过，原固定 16 阶段逐值重放，固定、10% 有界、硬 AP 和原 .5 反传的历史权重与各折/合并 Val、Test 指标精确一致。新权重只在 task0 拟合，按折/完整 Val 分别锁定和复用。9 份输出及 4 份日志同步并逐文件 SHA-256 核验，位于 `output/r1_frozen9_temperature_fusion/seed1_20261110/` 和同名 `logs/`。

## 2026-11-10 Frozen9 Smooth-AP 温度实现

新增 `scripts/emotic/run_r1_frozen9_temperature_fusion.py`，复用共享融合的原图三折和锁定 Test。Smooth-AP 支持传入温度，保留既有默认。回归检查温度边界、梯度和首任务校准锁定，记录拟合硬 mAP 与优化轨迹。逐类温度留待温度消融结果后评估。

## 2026-11-10 Frozen9 两参数共享融合完成

实验提交 `7be461a`，分支 `exp/r1-frozen9-shared-fusion-20261110`，GPU0 反传、CPU 硬 AP。13 项回归及 task0/1 的真实三折预检通过。原固定 16 阶段预测逐值重放，历史固定和有界结果在各 Val 折、合并 OOF 和 Test 精确重放。完整 Val 重拟合后锁定权重再评 Test。9 份输出及 4 份日志已同步至本地 `output/r1_frozen9_shared_fusion/seed1_20261110/` 和同名 `logs/`，逐文件 SHA-256 一致。

## 2026-11-10 Frozen9 两参数融合实现

新增 `scripts/emotic/run_r1_frozen9_shared_fusion.py`，复用原图三折、历史 mAP 与锁定 Test 路径。Smooth-AP 采用 GPU0 FP32 Adam LR 0.02、300 步、温度 0.5，按任务等权平均，前缀组使用上次参数初始化。硬 AP 全域两维步长 0.025，CPU 共 1681 组，以等权初始化距离打破并列。当前只读使用 Frozen9 EMOTIC seed1 八阶段归档。

## 2026-11-10 Frozen9 融合反向传播完成

独立分支 `exp/r1-frozen9-fusion-backprop-20261110`，实验提交 `2c28764`，在 GPU0 完成。9 项测试及 task0/6/7 真实预检通过。此前首次 CUDA 预检因零输入 Linear 失败，改为任务级偏置广播后重跑。Validation 各折、合并 OOF 与 Test 中四项历史控制精确复现，原固定融合 16 个阶段预测逐值一致。权重在完整 Val 拟合后锁定，未用 Test 调参。7 份输出和 5 份日志已同步主项目的 `output/r1_frozen9_fusion_backprop/seed1_20261110/` 和同名 `logs/`，逐文件 SHA-256 一致。

## 2026-11-10 Frozen9 融合反向传播实现

新增 `scripts/emotic/run_r1_frozen9_fusion_backprop.py`，扩展现有跨折和锁定评估入口以保存逐人物门控。首次 CUDA 预检发现 torch 2.0 的零列 Linear 输出维数不兼容，任务级改为直接广播可学习偏置。回归覆盖分块 Smooth-AP 梯度、等权初始化、不可用 Face 和旧任务类别隔离。输入为已归档 Frozen9 logits，原三路模型保持冻结。配置与首轮方案一致，GPU0 执行任务 0/6/7 预检后评估八阶段 Validation/Test。

## 2026-11-08 第9层证据边消融实现

从eb6851f创建exp/r1-frozen9-edges-20261108。FrozenR1Receiver新增all/full证据策略，在softmax前mask非Full外部视图，旧config默认all，参数/RNG/槽位一致。runner与checkpoint加载记录该设置。新增完整四组前向、源重放、只读后训练的编排及mask/梯度/初始化回归。保留全部旧checkpoint和预测。

51项回归通过。首次启动因测试日志父目录已存在而提前退出，输出根目录仍为空。修复入口允许复用日志父目录和空输出目录，非空实验输出仍拒绝覆盖，保留首次失败日志后重新启动。

## 2026-11-07 非对称归因与同seed控制实现

从b7d8464创建exp/r1-asymmetric-verify-20261107。新增r1_asymmetric_forward.py与run_r1_asymmetric_verify.py，批次级三路前向、原输出重放、同权重开关和12条配对控制。评估线程限制扩展至原生及Pool R1路径，并在训练前恢复。新增输入映射、原融合算术、开关隔离、ID重放和线程恢复回归。

## 2026-11-07 指定四seed的双层位编排

从8019c9d创建exp/r1-patch-seed-search-20261107，保留已有模型接口和训练随机流。新增20路径调度/8组融合入口，四seed原生Full在两层共享，结果按Val阶段平均预选及四项排名。单独工作树，Git-only同步，启动前运行原R1回归与20路真实预检。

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

## 2026-11-01：将CrossViT实验重新锚定历史独立R1（实现阶段）

核对历史三seed预测与源配置：固定R1=33.0119±0.3038，seed1=32.9575/40.1154；源代码为sigmoid概率融合。上一联合分支实验改变融合loss、scale和读出，不能替代此参照。从acf4634新建独立worktree/分支 codex/r1-anchored-crossvit-20261101，保留其他dirty工作树。新增原生重放、CLS-agent Attention、同输入Pool和显存/共享内存自动队列。原生监督、各视图增强和Face过滤不变，其他视图仅提供确定性冻结patch证据；每epoch保存完整恢复状态。增加原函数、RNG、梯度覆盖、mask、旧任务保护、恢复及CUDA AMP测试。当前本地编译/diff检查通过，远程测试和实验尚未启动。完整方案见 docs/r1_anchored_crossvit_20261101.md。

# 工作日志

## 2026-09-09：完成R1中心Router公平性修正

- `5675a3b`把valid prior严格对齐固定R1`[0.64,0.16,0.20]`，invalid prior不变；测试显式锁定
  两个向量。Automatic Upload文件逐哈希备份后服务器主树恢复clean，实验worktree ff-only同步；
  147项完整单测通过。
- 复用`three_view_router_seed0_20260909_163655`的三专家scores/descriptors，仅CPU重跑6候选；
  新输出`router_selection_r1_centered`，exit0、无test。52个新增状态/结果/日志已同步，组合
  SHA-256 `67edc6d...ee2e1`两端一致。
- 修正后R1/R2/R3 final val mAP为`42.7974/42.6804/42.6322`；R2/R3仍由prior1胜出，R3
  低R1 `0.1652`且低R2 `0.0482`。R2/R3可靠Face权重已约0.20，故失败不再能归因于prior中心。
- 按停止规则结束当前per-task calibration Router：不运行动态Router seed1/2或test，不扩hidden、
  类别独立权重或prior网格。若继续动态方向，必须先以image-group cross-fitting增加out-of-fold
  训练样本；若优先mAP，可将R1固定三路作为独立候选补seed1/2 validation。

## 2026-09-09：同步并分析三视图Router validation

- Face 90/10 source完整完成240 epochs、9,930 updates、0 skipped、耗时1,509.7秒；来源
  `9b5d08c`且clean，8份val/calibration scores与compact states齐全。描述符覆盖calibration
  1,532条、val 2,397条，可靠Face为924/1,460。
- 自动Router首次因无脸manifest的`face_detection_score=null`触发TypeError；专家训练与描述符均
  未受影响。`16c0b87`将nullable尺寸/分数fail-closed为0并补真实格式回归，服务器147项完整单测
  通过；保留失败记录，只复用现有产物重跑CPU Router，三项exit code现均为0，test未访问。
- final val mAP：R0 `42.4101`、R1 `42.7974`、最佳R2/prior1 `42.6674`、最佳R3/prior1
  `42.6707`。R1对R0的8-task mAP均正；R3对R1的8-task mAP均负，决策为不进seed1/2、不test。
- 弱prior使R2/R3 final最低降至41.55/41.39且forgetting升至1.71/1.74。task6仅51条
  calibration，R3无prior虽降低calibration BCE，却提高validation BCE并大幅降低mAP，确认过拟合。
- 当前动态Router正则中心Face0.10与固定赢家Face0.20不一致；强prior赢家在可靠Face上的平均权重只
  约0.095--0.151。下一步先做一次R1中心公平修正，保持所有容量/特征/网格不变并只跑CPU；若仍
  失败则停止当前per-task Router，不扩大网络。
- 85个非compact文件共2.8MB同步至
  `output/emotic_track_a_three_view_router/20260909_163655/`，result/control/logs组合哈希均精确匹配；
  34MB compact checkpoints未下载。完整分析见该目录`analysis.md`。

## 2026-09-09：实现三视图样本级Router validation

- 创建`codex/three-view-router-validation`；Face runner允许锁定的0或0.10 calibration fraction，
  90/10训练仍在DataLoader前过滤无效/歧义Face，calibration保留完整ID池用于三路对齐。
- 新增冻结CLIP低维视觉描述导出：仅train calibration和val，输出Full–Person、Full–Face、
  Person–Face三个余弦；无效Face相关值归零并记录mask，不导出test。
- 新增seed0三路Router：R0固定FP、R1可靠Face beta0.20、R2质量/预测统计、R3追加3维视觉余弦；
  task独立hidden16、masked softmax、Face无效权重0、prior仅0/0.1/1，calibration当前类BCE。
- 新增两GPU安全等待批次入口，可并行补训Face 90/10 source和导出描述符，随后CPU完成6个Router
  候选。实现`906ac10`及断言形状修正`ada5bf1`已推送，服务器独立worktree同步clean。
- 服务器ddp环境146项完整单测通过。真实train/val Full/Person/Face稳定ID和target逐条对齐；稳定
  image-group 90/10索引可复现。GPU0冻结CLIP描述符smoke覆盖2条可靠、2条不可靠Face，三个余弦
  全部有限，后两条Face相关余弦严格为0。
- Face source task0两步GPU smoke完成，2 updates/0 skipped。5,353条eligible中499条隔离为
  calibration，fit侧1,152条无效/歧义Face在DataLoader前剔除，3,702条参与loss；完整val与
  calibration probability v2、compact task state均成功写出。首次自定义smoke的tee目录未预建，
  只导致临时日志tee返回非零，训练产物完整且复核通过；正式launcher会预建日志目录，不受影响。
- 验收记录以`9b5d08c`推送并ff-only同步。正式batch
  `three_view_router_seed0_20260909_163655`已在tmux
  `multilane_three_view_router_seed0_20260909`启动：GPU0补训Face 90/10 source，GPU1并行导出
  三视图描述符。安全门控等待两次连续空闲后启动；task0前三轮各58 updates、skipped0，GPU显存
  充足且日志无错误。两个子进程均成功后才允许CPU Router选择；本批禁止test。

## 2026-09-09：同步并分析Face endpoint validation

- seed0 Face expert完成8 tasks×30 epochs、10,980 updates、0 skipped，用时1,637秒；运行来源
  `285f3e1`、dirty=false、validation-only、无checkpoint。
- launcher自动完成8-task来源/概率/ID/target审计。beta0/0.05/0.10/0.20 final mAP依次为
  `43.3035/43.4777/43.5468/43.5812`；beta0.20相对FP提高0.2777，average提高0.3226，
  但cF1/oF1分别下降0.7834/0.0796，forgetting恶化0.0048。
- task0--7 mAP全部改善；最终26类18升8降。task6 Sadness/Suffering分别+0.2465/+0.4792，
  Sensitivity -0.0877。可靠Face覆盖最终val 1,460/2,397=60.91%。
- 可靠子集mAP提高0.5250，不可靠子集前后完全相等；Face-only明显弱于FP，结论为Face提供互补
  排序信号。18个JSON/NPZ/log/状态产物已同步本地，SHA-256逐项一致，无checkpoint。
- 下一步进入`codex/three-view-router-validation`。复用已有90/10 seed0 Full/Person source，补训
  同分桶Face source，再比较R0/R1/R2/R3；不扩静态beta、不读test。

## 2026-09-09：实现Face endpoint validation

- 在新分支`codex/face-endpoint-validation`增加Face manifest输入、完整人体之外的Face letterbox
  transform及Face expert训练入口。
- loss-bearing train view严格过滤为有效且非歧义Face；内部val同样过滤，最终score dump保留完整
  validation池并使用稳定ID。无效Face占位输入不能参与loss或最终融合。
- 离线融合锁定FP=`0.8F+0.2P`与beta `{0,0.05,0.10,0.20}`；只有可靠Face才改变FP，其他样本
  精确回退。增加manifest SHA、来源配置、8-task score复现和ID/target对齐检查及可靠子集诊断。
- 新增单GPU安全排队脚本。本地语法/diff检查通过；服务器独立worktree固定`56fcf4f`，142项完整
  单测通过。真实数据检查确认train 16,001中12,442条、val 2,397中1,861条满足loss mask，
  其中1,460条val满足严格融合质量线。
- GPU0 task0 1-epoch smoke完成64 updates、0 skipped，实际probability v2 score覆盖完整2,285条；
  与历史Full/Person task0 scores真实对齐后，1,382条可靠Face可改变输出，903条不可靠样本与FP
  逐元素完全相等。无checkpoint、未读取test，可启动seed0完整validation。
- 验收记录提交`285f3e1`后，服务器worktree fast-forward并保持clean；GPU0启动seed0完整8-task
  validation，tmux `multilane_face_endpoint_val_seed0_20260909`，批次
  `face_endpoint_val_seed0_20260909_1320`。task0前5 epochs均64 updates/skipped0；launcher将在训练
  完成后自动执行固定beta融合，任何训练或来源审计失败都会使批次失败而不会启动其他实验。

## 2026-09-09：完成阶段0 Face GPU smoke

- 安全等待器在GPU0连续两次达到空闲条件后执行，退出码0，tmux正常结束；未抢占繁忙GPU。
- 从完整train manifest选取4个非歧义有效Face，覆盖原始短边4.7365、29.0143、47.7905、
  994.2052px；letterbox和CLIP normalization后输入`[4,3,224,224]`，冻结ViT-B/16输出
  `[4,512]`，输入与特征均有限。checkpoint SHA-256与冠军协议一致。
- smoke JSON、日志和状态已同步本地，三文件SHA-256逐项一致；没有训练、反向或test访问。
- 阶段0全部验收完成。下一步允许创建Face endpoint validation分支，但继续禁止直接正式test。

## 2026-09-08：实现阶段0 Face检测与匹配审计

- 创建`codex/face-manifest`；新增`face_manifest.py`、服务器运行脚本、协议文档和6项合成回归。
- 冻结并只加载InsightFace SCRFD检测ONNX，不加载身份embedding；manifest记录权重SHA-256、依赖版本、
  阈值、输入尺寸和CPU provider。同图只检测一次，JSONL逐图刷新并支持断点续跑。
- 目标人物匹配要求脸中心位于body bbox且至少50%包含，再结合检测分数、相对头部位置与面积评分，
  对同图多人/多脸执行全局一对一分配；额外记录候选冲突、前两名分差和歧义风险。
- 审计输出覆盖率、原始脸尺寸分位数、小脸计数、多人有效率/歧义、8个task及每个当前类有效正例；
  固定抽样200个train目标，优先覆盖歧义、多人、失败和小脸。无脸严格标记无效，不以整图回退。
- macOS系统Python缺Pillow，Python语法、shell语法和diff检查通过；完整单测及真实数据smoke转到服务器
  专用环境执行。本阶段不读test、不训练模型。
- 新增真实manifest Face crop到冻结CLIP的GPU smoke及安全等待器；要求任一卡连续两次满足空闲显存
  `>=6GB`、利用率`<=10%`才做4样本前向，输出有限性与形状审计，不进行反向或训练。
- 服务器独立worktree在clean `611d970`完成135项单测和8图真实smoke；随后全量处理train 12,915
  与val 1,705张图，形成16,001/2,397条目标manifest，未读取test且`training_started=false`。
- train/val有效Face为13,598/2,069（84.98%/86.32%）；歧义风险1,156/208，一对一重复分配为0。
  有效脸短边中位数36.50/36.67px，约40%小于32px。task6三类有效正例train为229/274/161，
  val为106/99/91；全部26类均非零。
- 200张train分层抽检已同步并审阅；清晰单人匹配可靠，风险集中在重叠body框、群体照、背景/媒体脸，
  以及低分辨率。结论通过阶段1 validation条件，但后续必须mask歧义并使用尺寸/分数质量条件。
- 完整70MB产物与日志已同步本地，19文件SHA-256清单逐项一致。GPU当时8卡均高负载，`4ff7652`
  的4样本Face→冻结CLIP smoke按6GB/10%连续两次规则安全排队，并于次日通过。

## 2026-09-08：制定Full–Person–Face动态路由实施计划

- 按用户要求新增详细Markdown实施方案并同步三份上下文；保留原未跟踪实验总结文件。
- 收敛为Face数据审计、Face互补性、离线软/稀疏路由、统一任务特征融合、多seed锁定评估五阶段。
- 记录旧门控51条task6 calibration限制，90%/100%训练数据对照边界、旧task路由冻结、缺脸严格
  回退、全量评估及三路计算成本。给出拟新增代码工作包和下一次具体执行清单。
- 方案采用先验证新增信息再验证机制的顺序；未修改业务代码、创建实验分支、提交推送或启动训练。

## 2026-09-07：实现初始Person固定融合复测入口

- 创建`exp/emotic-initial-person-fusion-control`。目标是补齐初始Person-only因未保存scores/checkpoint
  而无法与Full融合的历史缺口，不改动已锁定的融合规则。
- 新增初始Person正式score脚本：legacy crop、margin0.15、train crop0.70--1.0、eval
  Resize256+CenterCrop224、无ColorJitter；其余训练配置与现有Full/letterbox Person冠军一致。
- 新增专用固定融合器：强制验证初始Person transform和完整test来源，读取原validation锁定文件，
  只评估probability Full0.80/Person0.20一次；允许复用不同历史clean commit的Full source但逐项核对
  全部共同协议字段，并记录两端commit。
- 新增单GPU训练后自动融合launcher及2项回归。macOS系统Python缺numpy，已完成Python编译、Shell
  语法和diff静态检查；完整单测、真实数据与GPU smoke待服务器执行，尚未启动训练。

## 2026-09-07：初始Person对照服务器预检

- commit `44ad8ed`已在独立服务器worktree运行129项完整单测，全部通过；
  Automatic Upload的同哈希文件已备份，primary恢复clean，test-only未修改。
- 真实EMOTIC train/test分别检16,001/5,368条，旧版Person流程实际为`bbox+0.15 margin`后
  train `RandomResizedCrop(224, 0.70--1.0)`、test `Resize256+CenterCrop224`；抽样张量尺寸与数值均正常。
- 当时8张GPU均有20--22GB显存占用，不叠加训练。新增单卡安全等待器，要求连续两次
  显存占用不高于2GB、利用率不高于10%，随后先GPU smoke再启动正式test。

## 2026-09-07：同步并分析Full + 初始Person固定融合

- 等待器在GPU0空闲后完成Adapter-ASL smoke和唯一seed0完整8-task test；后台退出码0。
- 初始Person训练240 epochs/13,950 updates/skipped0，clean commit `825f058`，无checkpoint、
  OOM、非有限loss或中断。8份test scores完整并被融合器反算验证。
- initial Person-only final/average mAP为`28.7815/35.2444`，历史final结果精确复现；
  Full+initial Person固定probability0.8/0.2为`33.1429/39.7620`，相对Full提高`0.6064/0.6175`。
- letterbox融合仍为`33.2672/40.0545`，在8个task均超过initial融合，final/average分别高
  `0.1243/0.2925`。initial Person独立final虽高`0.0341`，但average低`0.9803`，说明融合取决于
  与Full的误差互补和概率标定，不是Person-only单一final mAP。
- 已同步融合JSON、训练JSON、8份NPZ和4份日志，本地/服务器逐文件SHA一致，无checkpoint。
  3.5MB小结果包SHA-256为`284c52896c77983070725cfce6df32c2fe45fcaacccc722878e3889ef5a814ba`。

## 2026-09-06：同步并分析selector patch 2×2

- 服务器四组均完整结束：各240 epochs/13,950 successful updates/0 skipped，task0--7与日志完成标记
  齐全，无OOM/non-finite/训练中断。
- 同步四组JSON、8-task NPZ scores和日志共52文件；本地/服务器逐文件SHA一致，manifest aggregate
  `0cc78d2b1f78ada2d59b3403daf630cc128fce82668f4215b00dbfc9286b4670`。
- final mAP：legacy-disabled32.5365、legacy-patches31.6826、target-disabled30.5018、
  target-patches30.2505。patch在legacy/target下分别下降0.8540/0.2513；target-aware在
  disabled/patch下分别下降2.0348/1.4321。
- legacy patch只有task0略升，task1--7全降；最终5类升21类降，task6 Suffering下降4.8180。
  固定外部0.8/0.2 Person融合也无法挽救新端点，原LD+Person仍以33.2672保持seed0双视图最佳。
- 数据审计：target-aware将test bbox可见率0.8032→0.9778但改变71.89%裁剪位置；train有9.87%
  full-image fallback。它训练loss更低但test更差，当前判断为上下文/构图或分布泛化问题。
- 真实16,001条train记录的Person有效patch最少28、空mask0；已知空mask bug仍需修复但不是本轮原因。
- 更新结果报告、方案文档和三份上下文文档；本轮只同步/分析，没有修改业务代码、提交或启动新实验。

## 2026-09-06：审计下一阶段方向（未启动新实验）

- 读取当前模型/transform/loss、历史实验结果及CocoER本地源码；服务器快照四组约task0 epoch14--15。
- 合成复核：旧head梯度与一步更新均0；all-false patch mask在非零bias下错误产生0.1条件残差，
  极细长crop可能生成空mask。未修改正在训练的实现，真实触发率仍待统计。
- 历史disabled预测对齐：task0同ID到task7 mAP只差-0.0291；样本池3142→5368后五类AP下降
  16.4204。修正“共享head持续更新导致遗忘”的过度推断；固定ID对照与标准指标都应保留。
- 新增方案文档：先完成2×2和必要修复，再4组val比较Full/query/Person value residual/深层特征
  residual。后续只给赢家补ROI、辅助监督、合法同task蒸馏及多seed。没有承诺特定mAP收益。
- 三份上下文文档同步更新；本轮未提交推送，也未改动运行中的服务器独立worktree。

## 2026-09-06：target-aware crop × selector-specific Person patches 2×2

- 从结果已提交的`455617a`创建`codex/selector-specific-person-patches`，未修改main。
- Full新增target-aware train/eval裁剪：有效目标可容纳时完整保留bbox并随机保留场景；无法容纳时
  使用最大保留策略。legacy路径的像素和外部PyTorch RNG轨迹保持不变。
- Person letterbox新增14×14内容mask；新`person_patches`条件在layer1读取同深度冻结patch tokens，
  每个Selector单独注意Person内容，再由每task独立零输出MLP产生query residual。padding不进入softmax。
- runner/config/compact score重建/GPU smoke接入新模式与裁剪元数据；脚本支持四组并行：
  legacy/target-aware × disabled/person_patches。固定冠军训练协议，seed0、完整8-task、直接test、无checkpoint。
- 新测试覆盖target-aware目标保留、padding mask、selector-specific差异/屏蔽不变性、冻结Person路径；
  本地完整127项单测、Python编译、Shell语法、CLI参数解析及diff检查通过。
- 实现提交`5166a54`并推送。Automatic Upload写入的13个文件逐SHA与本地一致，已备份到
  `/mnt/haoyuan/workspace/git-sync-backup-selector-specific-person-patches-20260906-preworktree`并
  恢复服务器primary clean；新独立worktree固定同一commit，test-only未改。
- 服务器127项全测通过。真实EMOTIC batch smoke中legacy条件有效率93.75%、target-aware为100%，
  Person有效patch平均74.11%，形状/有限值检查通过。8张GPU仍各有约12.6--13.8GB未知任务占用。
- 新增安全等待脚本：检测到任意4张卡显存占用<=2GB且利用率<=10%后，先跑disabled与
  person_patches GPU smoke，通过才自动4卡启动2×2；避免当前叠加造成OOM。
- 用户确认现有显卡余量允许叠加，故不再等待空闲。第二提交`f1ada22`已推送并ff-only同步实验
  worktree；本轮4个Automatic Upload文件逐SHA一致，备份于
  `/mnt/haoyuan/workspace/git-sync-backup-selector-specific-person-patches-20260906-scheduler`，primary clean。
- GPU0上disabled/person_patches两种真实CLIP smoke通过，trainable参数739130/789082，条件零初始化
  最大差0/9.9182e-5，Adapter最大差均4.5776e-5；AMP容差、梯度路由和冻结检查全部通过。
- tmux`multilane_selector_patch_2x2_test_20260906`已在GPU0--3启动四组seed0 test。四份config齐全，
  每组task0 cycle1为84 updates/skipped0；显存总占用约14.7--15.2GB/24GB，无早期OOM或非有限错误。

## 2026-09-05：Person-conditioned Full Selector第一版

- 用户要求开始方向一代码修改并新开分支；创建`codex/person-conditioned-selector`，基于
  `3f8327a`，原3份未提交实验完成记录原样保留。
- 新增任务隔离Selector条件MLP与成对Full/Person transform；改动EMOTIC、模型、runner、
  compact模型重建和GPU smoke。条件只改查询，保持原Drop & Replace残差语义。
- 四模式disabled/bbox/person/bbox_person；仅layer1、hidden32、scale0.1；新增参数BCE/LR4e-4，
  Adapter继续ASL；Person最终CLS来自冻结CLIP，无额外监督模型。每任务独立零输出初始化。
- 配对保留稳定人物ID，框跟随Full裁剪/resize/翻转，Person完整letterbox并共享flip；
  全不可见/无效目标关闭增量，人物jitter隔离RNG。训练历史增加目标可见比例和条件LR。
- 新增13项回归，首轮定位并修复lane block参数接入问题后全部通过；完整123项CPU回归通过。
  本地原环境无torch，因此在临时隔离venv安装torch/torchvision验证合成数据，不修改项目依赖。
  最终123项CPU回归全部通过（torch2.14/torchvision0.29）；Python3.9编译、Shell语法、
  runner/smoke参数解析与git diff检查通过。真实CLIP/GPU/EMOTIC验证仍待服务器，未启动真实实验。
- 新增val-only脚本及`docs/person_conditioned_selector.md`。本轮未提交推送或服务器同步；
  已知Automatic Upload异常应在下一次Git-only同步前核对，test-only工作树未操作。
- 用户随后要求Git-only同步、服务器检查后运行四组seed0；因两种split训练时间相同，授权直接test。
  脚本已支持REPORTING_SPLIT并自动设置score purpose，待提交推送后执行。
- 初次服务器完整123项单测和真实EMOTIC paired数据smoke通过。三种条件GPU smoke在零初始化
  `torch.equal`处失败；CPU逐bit一致，GPU AMP额外Person前向后相同Full有浮点重算差异。
  改为与原Adapter smoke一致的AMP1e-4/FP321e-6 allclose并打印最大差，需重新提交验证。
- `a8a759f`推送、服务器worktree ff-only后，bbox/person/bbox_person三组GPU smoke通过；最大
  初始差3.05e-5/6.10e-5/4.58e-5，条件与Adapter梯度、冻结CLIP检查均通过。
- Automatic Upload两轮文件都先与本地SHA逐项核验，再备份到
  `/mnt/haoyuan/workspace/git-sync-backup-person-conditioned-selector-20260905-preworktree`和
  `...-smoke-fix`，服务器primary恢复clean；实验只用独立person-conditioned-selector worktree。
- 按用户要求因val/test训练耗时相同直接启动四组seed0 test；tmux
  `multilane_person_conditioned_test_20260905`、batch同名，GPU0--3分别disabled/bbox/person/
  bbox_person。四组进入task0，显存约2.0--2.1GB，无OOM，源码`a8a759f`，不保存checkpoint。
- 四组最终均exit0，240 epochs/13,950 successful updates/0 skipped、32份task scores齐全。
  52个输出/日志已scp同步并用相对路径树SHA复核；本地/服务器均为
  `edb5458b783f1ae319d4910885e8ea4516c0a98973697d4778b47361bead6b1b`。
- final mAP：disabled32.5365、bbox32.0791、person31.1695、bbox_person31.3557；三种条件
  average mAP和forgetting也都差于disabled。disabled与20260903原Full八task logits最大差0。
- 用原seed0 Person固定probability0.8/0.2离线复核：33.2672/32.6246/31.9731/32.0676，
  条件化仍无收益。没有搜索alpha、mode或threshold。
- Person条件训练BCE全任务低于disabled但test明显下降；bbox退化最小。训练有效条件88.31%、
  平均目标可见54.89%。分析认为共享查询增量压缩selector多样性、final CLS与layer1深度失配、
  完整Person与随机Full crop失配及任务小数据过拟合共同导致退化；其中因果需新消融确认。
- 分析写入`output/emotic_track_a_person_conditioned_selector/person_conditioned_selector_test_20260905/analysis.md`。
  建议停止当前shared-delta调参，下一轮先target-aware Full crop控制，再selector-specific Person
  patch summary交互，使用validation；不因本轮test继续调整当前结构。

## 2026-09-04：同seed Full+Full完成、同步与分析

- 用户要求同步分析并提出下一步，未要求启动新实验。批次`same_seed_full_full_test_20260904_122941`
  状态complete、三退出码0，三组各240epochs/13950updates/skipped0，24份test score及日志齐全。
- 全部24个seed×task的重复Full logits/概率差值为0；训练记录除elapsed_seconds外完全相同。
  同seed Full+Full所有task/summary指标均与单Full相同，final32.1562±0.3701；Full+Person旧结果
  32.8263±0.4025精确复现，平均差0.6701。这是重复性结果，不反驳循环seed Full+Full的真实集成收益。
- 新三组输出、scores与日志已通过scp同步（远端无rsync）。本地/远端99个source哈希均匹配，结果JSON
  SHA为f7847c4ebfa158d307c05a650fbdd83f435ed57ab32e44a303accdbc5c76590c；三份训练日志无异常。
- 完整分析位于`output/emotic_track_a_same_seed_full_full/same_seed_full_full_test_20260904_122941/analysis.md`。
- 建议停止重复Full/输出权重搜索，后续转最小Person条件Selector的seed0完整val机制对照，再三seed确认。
  保持原100%训练数据，不混用门控90%fit。没有执行该新计划，未改业务代码；本轮文档只本地更新。

## 2026-09-04：启动严格同seed Full+Full重复对照开发

- 从5da49fd创建`codex/same-seed-full-full-test`。用户要求对标原同seed Full+Person正式结果；
  已说明两个Full使用同global seed可能训练成相同模型，仍按请求真实重训三组，不用复制预测代替。
- 新增同seed比较入口、3卡调度脚本及3项回归；配置及原source提交完全匹配，计算预测/训练轨迹差异。
- 远程GPU0--7均空闲；计划GPU0/1/2。原seed0 c9fa74c及seed1/2 d2442ee工作树clean，
  直接复用其未经修改的正式训练入口；test-only仅只读检查，原改动保留。
- 先推送调度分支、独立worktree完整单测、source审计与两版GPU smoke，通过后启动并自动汇总。
- `20dae80`已推送并创建独立调度工作树`multi-lane-main-same-seed-full-full`，完整110项单测、
  原六组test source审计、原c9fa74c/d2442ee GPU Adapter-ASL smoke全通过。
- 批次`same_seed_full_full_test_20260904_122941`在tmux `multilane_same_seed_full_full_122941`
  启动；GPU0/1/2跑seed0/1/2，三份config与对应历史Full完全相同（含commit/branch/tree/dirty）。
  task0首轮均84steps/skipped0，loss分别0.61478711/0.61898424/0.61532042，无OOM/非有限异常。
- Automatic Upload再次上传6份文件，逐文件SHA一致后备份到
  `/mnt/haoyuan/workspace/git-sync-backup-same-seed-full-full-uD5CDy`并恢复primary clean；test-only未改。
- 运行中不更新训练源或调度worktree；只提交本地运行记录。最终结果尚未产生，不进行完成宣称。

## 2026-09-04：补固定Full+Full正式test对照

- 用户要求将此前validation的等预算Full+Full对照补成test；从clean f1f1308创建
  `codex/full-full-locked-test`。只复用已有六组正式预测，保持0.8/0.2、threshold0.5和循环seed配对。
- 提取固定比较共用逻辑，新增独立test审计/入口及5项回归；validation入口仍禁止test。
- 来源必须完整240epochs/13950updates/skipped0、clean commit，逐task重建原指标并核对split IDs。
- 计划Git-only推送后创建独立服务器worktree，完整单测通过再离线评估，无训练/GPU推理需求。
- 实现`c54e330`已推送，独立`multi-lane-main-full-full-test`全套107项单测通过；六组48份真实score
  审计通过，离线固定test评估成功。Full+Full为32.6551±0.2622；匹配辅助Full+Person为
  32.7957±0.2378，平均净增益0.1406，三个配对和24个task均为正；forgetting平均恶化0.0421。
- 原同seed Full+Person的全部task和summary指标与历史结果逐字段相同，未重训或改写source。
- 本地同步JSON及两份日志，结果JSON SHA-256为
  `c0ab17c2ee9ec21ca675f8f532b2eeda85fc021b5f2de6db6e7c32a44d4e0a25`。详细分析保存于
  `output/emotic_track_a_ensemble_control_test/full_full_locked_test_20260904/analysis.md`。
- Automatic Upload写入6份本轮文件；逐项SHA一致后，备份到
  `/mnt/haoyuan/workspace/git-sync-backup-full-full-test-S0yRpG`并恢复primary clean；test-only未修改。

最后一次更新：2026-09-04。

## 2026-09-03：开发统计一致性修复与等计算量validation对照

- 用户要求执行前两步骤。创建`exp/emotic-fusion-numerics-ensemble-control`，保留上轮三份未提交
  结果文档改动。模型、Adapter、数据增强、loss与训练预算不变。
- score schema2保存实际用于指标计算的CPU float32 probabilities、实际batch长度、操作与torch版本；
  schema1兼容按原eval_batch_size重建。概率必须在各自原样本顺序重建后再按sample ID对齐。
- fixed test与validation分析器统一使用已保存/重建概率，逐字段和全部类别AP以1e-10绝对误差校验；
  不把原数值错误改成宽容差。新增形状相关一ULP模拟回归、schema2不重算sigmoid、batch尾部保存/
  ID对齐/非法元数据测试；后续服务器还将使用本次实际出错scores做数值回归。
- 固定对照模块仅接受完整clean seed0/1/2 validation来源，检查240 epochs/13950 updates/skipped0、
  每视图除seed/Git外配置一致；拒绝test、配置漂移、重复seed与损坏指标。
- 两模型预算一致，权重固定0.8/0.2：主seed0/1/2对应辅助seed1/2/0，比较full+full与full+person，
  另外报告同seed full+person；循环复用模型，只报告描述性均值/std，不伪装独立重复显著性检验。
- 四卡launcher复用已有seed0 full/person validation；GPU0/1为seed1两视图、GPU2/3为seed2两视图。
  固定30 epochs/task、batch64/workers2、Adam_reset_per_task、main LR0.0125/WD0、cosine/min0/
  no warmup、layer1/b32/Adapter LR4e-4/WD0/scale0.1/ReLU/independent、BCE+ASL9.8/0/0.05、
  legacy_full_zero、CLIP normalization、AMP/TF32、无checkpoint；full crop0.05，person margin0.15/
  letterbox/jitter0.10@0.20。数据与ViT-B/16权重沿用原路径，结果与日志在独立worktree的output/logs。
- 本地静态编译、shell语法与diff检查通过；准备提交并通过Git创建独立工作树，先全量单测及smoke，
  再启动四组完整8-task validation。不会新开正式test或改变融合权重。
- 首次服务器86项单测通过；三种子已有固定test scores的修复后anchor与融合均精确复现离线恢复结果，
  未读取新test样本或运行新test推理。seed0旧validation来自6ab53c8，早于score-purpose字段，
  因而新增受限兼容：只允许reporting=val、实际为schema1且通过指标/ID审计的旧文件缺省该字段，
  配置比较只规范化这一元数据，不忽略训练参数；新增回归测试，仍拒绝test和schema2缺失用途。
- 实现`5274d14`及兼容修正`ebf49a2`已提交推送，通过Git-only创建独立服务器工作树
  `/mnt/haoyuan/workspace/multi-lane-main-ensemble-control`。Automatic Upload的完全一致文件
  已逐项SHA校验、备份到`/mnt/haoyuan/workspace/git-sync-backup-ensemble-control-1CWO07Me`
  （兼容修正位于legacy-compatibility子目录），恢复primary clean；test-only未修改。
- 最终87项完整单测通过，实际历史seed0/1/2 fixed test的anchor及融合均精确复现上轮离线恢复结果；
  seed0 validation的固定融合全部task/summary字段完全一致，final43.30347536439419。上述仅对已存
  scores进行回归，没有新test样本读取、test训练/推理或test参数搜索。
- GPU0 Adapter smoke通过：Image-token layer1/b32/independent/scale0.1、Adapter-ASL、AMP/TF32，
  trainable739130、初始化差3.8147e-05。真实EMOTIC full/person各67条validation样本经batch64+3
  完成GPU评估，schema2保存的概率读回后指标逐字段完全一致，sample ID对齐通过。
- batch`fixed_ensemble_control_val_seed12_20260903_191515`及tmux
  `multilane_ensemble_control_20260903_191515`已启动，训练固定clean`ebf49a2`；GPU0/1为seed1
  full/person，GPU2/3为seed2 full/person。输出位于该工作树output/emotic_track_a_ensemble_control/
  对应batch/runs，日志位于logs同名目录；四组完成后自动输出ensemble_comparison.json，不启动test。
- 四份config逐字段核验通过，与对应seed0除seed/Git和旧用途元数据规范化外无差异；task0前几轮
  全部84 steps/skipped0，GPU0--3约21.6--22.1GB空闲，无OOM/非有限值。完整preflight日志及真实
  schema2 smoke产物已同步到本地`output/emotic_track_a_ensemble_control/20260903_191515/`。
- 四组最终均训练exit0、240 epochs/13950 updates/skipped0，日志无OOM/非有限值，每组8份schema2
  scores齐全。总launcher exit1且未生成comparison：新runner按`val_scores/`命名，分析器误沿用旧
  `validation_scores/`。已修改为显式兼容两者且只能出现一个，补目录名回归测试；不重训或调参，
  修复推送后仅对已有scores重新运行固定汇总，保留原失败状态用于审计。
- 启动记录提交后不更新正在运行的实验worktree；Automatic Upload的同内容运行文档备份到上述
  ensemble-control备份目录的launch-records子目录，再从primary自身HEAD恢复clean。

## 2026-09-04：完成等计算量validation归因并同步结果

- 新runner将score写入`val_scores/`而汇总器只识别旧`validation_scores/`，导致四组训练成功但
  原launcher exit1。修复`343ddca`同时接受恰好一种目录命名并新增回归测试；原失败记录保留。
- Automatic Upload写入服务器primary的5份同内容文件逐项SHA-256核验后备份到
  `/mnt/haoyuan/workspace/git-sync-backup-ensemble-control-1CWO07Me/score-folder-compatibility`，
  primary恢复clean；实验worktree经Git ff-only更新到`343ddca`，test-only未修改。
- 服务器ddp环境88项完整单测通过。直接使用既有seed0/1/2 full/person validation score重新汇总，
  没有重训、test访问、alpha/mode/threshold搜索或checkpoint生成。
- 单Full final mAP为`42.3854 ± 0.4964`；同seed Full+Person为`43.2785 ± 0.3954`，配对增益
  `+0.9236/+0.7763/+0.9795`，均值`+0.8931 ± 0.1050`。
- 等计算量循环配对中，Full+Full为`42.9568 ± 0.3957`，Full+Person为`43.2849 ± 0.3656`；
  人物视图净贡献`+0.2939/+0.3183/+0.3722`，均值`+0.3281 ± 0.0401`。average mAP净提高
  `+0.4616 ± 0.0820`，24个seed×task差值全部为正。
- final 26类中人物辅助相对Full辅助平均改善19类；Suffering/Sadness为`+1.9252/+0.5147`，
  Pain/Peace为`-1.1262/-0.6027`。Person单模型仍弱，但其辅助排序信息稳定优于普通第二个Full模型。
- 服务器output与logs已同步到本地`output/emotic_track_a_ensemble_control/20260903_191515/`；输出组和
  日志组的聚合SHA-256分别为`e6d38d896c3e43666128a31339d0d6dd94c460a499f3e3b27b286ff4f0853dd5`
  与`7308c27e4f323e540634ac55ef5fa2d0da76b9812b7e76dc6a0029a4923b3a19`。
- 下一步先用现有score做bbox质量分层和强约束的类别/几何感知门控validation，锁定后只进行一次test；
  若不能超过固定0.20融合，再转person token辅助selector结构。

## 2026-09-04：实现强约束全局权重与几何/类别门控搜索

- 从`343ddca`创建`exp/emotic-constrained-gated-fusion`，保留上一轮尚未提交的结果文档。只复用已有
  seed0/1/2 validation/test逐样本概率，不修改或重训Full/Person模型。
- 新分析器先在validation搜索probability person权重0.00--1.00、步长0.01；目标为三种子final mAP
  均值，average mAP破平，同时报告各seed独立最优但不据此分别选test规则。
- 从EMOTIC稳定sample ID重建原始bbox面积占比、绝对长宽比与同图人物数；固定12个面积×形状×人数
  cell，使用final task全26类报告Person及固定0.20融合相对Full的supported-class mAP。
- 类别方向只在固定0.20相对Full的AP变化三个seed均超过`±0.05`时启用；质量方向只在样本数至少50且
  cell相对总体融合增益三个seed均超过`±0.05`时启用。门控仅搜索class/quality delta各
  `{0,0.025,0.05}`，没有26类自由参数。
- 门控候选必须每个seed的final mAP都不低于全局alpha赢家且三种子均值更高，否则锁定全局赢家。
  validation选择先以独占写入保存，随后test只评估这一条锁定规则一次，输出显式记录候选数1和
  `search_performed_on_test=false`。
- 新增固定服务器路径launcher和回归测试；本地静态编译、shell语法与diff检查通过。本地系统Python
  缺少NumPy，完整测试将在服务器ddp环境执行。通过后按持续授权直接运行，不需再次审批。
- 首次服务器执行在validation选择前因launcher误把config中的内部`data_root`当作EMOTIC构造器根目录
  而退出；实际应传其父目录`.../datasets`。该次没有生成selection、没有加载test，已保留失败日志并
  修正默认路径；使用新batch目录重试，确保test单规则评估仍只发生一次。
- 修复`baf2263`推送并在独立服务器worktree ff-only同步；91项完整单测再次通过。成功batch为
  `constrained_gated_fusion_seed012_20260904_014055`，selection写入后才读取test，test候选数严格为1。
- 全局alpha validation搜索得到Person0.25，final/average mAP`43.3060/50.4747`；各seed独立峰值
  0.24/0.25/0.32。相对固定0.20，统一0.25的final均值仅提高0.0275，属于宽平台。
- bbox cell诊断显示大框+常规长宽比+多人最可靠，固定0.20融合增益`+1.6183`；小框+极端长宽比+
  多人仅`+0.2396`且seed2为负。大框+常规+单人仍提高0.5631，但三seed均低于总体融合增益。
- 15类在三个seed上均有至少+0.05 AP，未发现三seed一致负类。9个强约束门控中，base0.20、
  class delta0.05、quality delta0.025以validation final`43.3420 ± 0.3906`胜出，逐seed均高于0.25。
- 锁定规则唯一test得到final mAP`33.2696/32.7651/32.4793`，均值`32.8380 ± 0.4002`；相对旧
  固定0.20分别`+0.0024/+0.0323/+0.0005`，均值仅`+0.0117`。average mAP/cF1/oF1提高
  `0.0508/0.0159/0.0422`，forgetting恶化0.0129。
- validation类别方向只部分迁移到test：Anger/Suffering提高，Fear/Sadness下降。停止继续静态权重
  微调；下一步若继续，使用train/calibration监督的共享样本级可靠性门控，再无效则做Person token
  辅助selector结构。
- 成功output与全部日志已同步本地`output/emotic_track_a_constrained_gated_fusion/20260904_014055/`；
  聚合SHA-256分别为`881375876478ba886e0d617c7ae22580d42f20bdc875d907fb591d1d812a944b`
  与`5d1c24cd8dcfe53a78c6c02c602b0b91a672c1dd90e15e94f922ee9342603ed5`。

## 2026-09-03：同步双视图三种子并恢复离线融合分析

- 四组seed1/2 full/person训练均exit0、240 epochs/13950 updates/skipped0，8份scores/run齐全、
  无checkpoint或训练错误。六组（含seed0）每视图除seed/Git外配置一致、clean来源审计通过。
- 原自动融合失败、seed1/2与总launcher exit1：全表CPU sigmoid与runner原batch64路径产生极少数
  float32差异，改变AP并列排序。seed1 full task5有1个概率差7.45e-09、mAP差0.00439245；
  seed2 full task6 mAP差-0.00057095。不是训练失败、样本错位或权重参数漂移。
- 在独立analysis_recovery产物中按原batch64严格重建anchor，六组48个task所有指标/逐类AP与原记录
  在1e-12以内一致；融合仍用原全表`fused_scores`，alpha/mode/threshold不变，未放宽容差。
  seed0融合与既有JSON完全相同，batch化/全表的融合mAP在全部24个task也一致。原退出码保留为1。
- 融合seed0/1/2 final mAP为33.2672295/32.7327739/32.4787647，均值32.8262560±0.4024591；
  full均值32.1561593±0.3700888，配对增益0.7307103/0.5980922/0.6814878，均值0.6700968±0.0670388。
- 24个seed×task mAP增益全正；average mAP/cF1/oF1平均提高0.7936236/0.2051686/0.2425607，
  forgetting平均恶化0.0519295，seed1 cF1下降0.1019812。不能宣称所有指标或结果方差都改善。
- task6 Sadness/Sensitivity/Suffering AP平均变化+1.691491/-0.033294/+3.596102；最终task7为
  +1.894352/-0.035151/+3.498238。最终改善类别数21/19/18，按类别三种子均值为19/26。
- 新full seed1/2训练历史除耗时外与上一轮完全一致，final指标一致；average mAP仅有数值路径引起的
  -0.000551692/+0.000030786差异，未改变训练轨迹。
- 70个原始/恢复文件同步到`output/emotic_track_a_dual_view_seed_confirmation/20260903_174938/`；
  runs/logs/recovery及3组control的相对路径SHA清单摘要均与服务器相同，数值见该目录analysis.md。
  结果包含32份新增test scores，原seed0数据复用已有本地目录，不含checkpoint。
- 约6.4MB压缩包`dual_view_seed12_results_and_seed012_summary_20260903_174938.tar.gz`已生成于上述
  output父目录，含完整分析和恢复审计；SHA-256为
  `d2c3a236c6853b16ff289006fdbced6569826913d33a0053fa4d7d308aced822`。
- 三份上下文文档本地未提交；Automatic Upload写入primary的同内容文档按SHA校验后保存在
  `/mnt/haoyuan/workspace/git-sync-backup-dual-view-seed12-DbO8J9xs/results-analysis-records`，
  primary从自身HEAD恢复clean，训练工作树和test-only保持原样。
- 本轮只更新三份上下文文档与输出分析产物，未修改受控业务源码、未启动新实验。下一步先修复
  通用分析脚本及回归测试，再在validation做等成本full+full对照和人物框质量诊断；不继续test调参。

## 2026-09-03：实现锁定双视图seed1/2配对确认

- 用户要求固定全部参数补另外两个正式test，并解释结构与后续改进方向。从`39a30df`创建
  `exp/emotic-dual-view-seed12`；未修改模型、训练数据处理或loss算法。
- 核查服务器171份config及旧full seed1/2产物：其已完成但没有test scores或checkpoint，person
  seed1/2没有历史结果。不能由summary/mAP恢复逐样本概率，需要四个训练进程来产生两个融合seed。
- 正式脚本新增SEED=0/1/2，默认seed0行为保持不变；四卡launcher并行seed1 full/person和seed2
  full/person，完成后固定0.80/0.20 probability融合并自动与现有seed0汇总，不进行任何test搜索。
- 固定EMOTIC、8 tasks×30 epochs、batch64/workers2、Adam_reset_per_task/main LR0.0125/WD0、
  per-task cosine/minLR0/no warmup、CLIP ViT-B/16、Image-token layer1/b32/LR4e-4/scale0.1/
  ReLU/independent、main BCE+Adapter ASL9.8/0/0.05、legacy_full_zero、CLIP normalization、
  AMP/TF32 on、无checkpoint。full维持crop0.05；person维持margin0.15/letterbox/轻量jitter。
- 数据和权重沿用既有服务器路径；新结果放benchmark_runs的multi_lane_dual_view_seed_confirmation_v0.1，
  日志与控制汇总分别写独立工作树logs/output下emotic_track_a_dual_view_seed_confirmation。
- 新增三种子汇总器：强制相同锁定规则/validation SHA、完整训练预算、skipped0及除seed/Git外
  配置一致；报告mean±sample std(ddof1)和同seed fusion-full差值，非显著性检验。
- 新增三项单测覆盖统计值、重复seed拒绝、融合规则漂移拒绝；本地静态编译、shell语法及diff检查通过。
  提交推送后在独立服务器worktree运行完整单测和Adapter GPU smoke，通过后才启动正式训练。
- 实现`d2442ee`已推送，服务器建立clean独立worktree
  `/mnt/haoyuan/workspace/multi-lane-main-dual-view-seed12`。Automatic Upload的9个完全一致副本
  已逐文件校验SHA并备份到`/mnt/haoyuan/workspace/git-sync-backup-dual-view-seed12-DbO8J9xs`，
  恢复primary clean；test-only及其他工作树未改动。
- ddp环境75项完整单测通过；GPU0真实ViT-B/16 smoke通过，Image-token layer1/b32、independent、
  fixed scale0.1、Adapter-ASL、AMP/TF32配置下trainable739130、零初始化logits最大差6.1035e-05。
  新汇总器对真实seed0的训练完整性/配置检查通过，并正确拒绝重复seed。模型/runner/Adapter/
  dataset源码与seed0的`c9fa74c`没有差异。
- batch`dual_view_locked_formal_seed12_20260903_174938`及tmux
  `multilane_dual_view_seed12_20260903_174938`已启动，安全空闲检查连续两次通过；GPU0/1为seed1
  full/person，GPU2/3为seed2 full/person。四份config均clean`d2442ee`，与对应seed0逐字段对比
  除seed/Git外无变化；四组已开始task0，单进程初始显存约2GB。
- 启动后task0前几轮均84 steps/skipped0，无OOM或数值错误；GPU0--3分别仍余约21.6/22.1/22.1/
  22.1GB显存。运行记录只提交本地文档，不更新活动服务器工作树，避免改变运行期源码快照。
- 完成后每seed自动固定融合，复用原seed0产生三种子formal_seed_summary.json；目前未获得seed1/2
  新结果，不提前宣称跨seed稳定收益。本次只启动确认实验，没有启动full+full对照、权重搜索或蒸馏。

## 2026-09-03：恢复任务并同步锁定双视图正式test

- 确认之前安全等待器已自动完成，tmux已退出，无需启动或补跑。两组同一clean`c9fa74c`，各240
  epochs、13,950 updates、skipped0，3个退出码均0，无错误、无checkpoint。
- 以原validation选择文件SHA锁定probability alpha0.20，重新计算固定test融合与自动JSON完全相同。
  两组training_history除elapsed_seconds外，全部字段与对应validation历史逐epoch完全一致。
- 同批full以`32.5365194`复现旧冠军；person为`28.7473550`，固定融合为`33.2672295`，超过full
  `0.7307101`。融合average mAP/cF1/oF1=`40.0544613/32.9485639/49.5947888`，forgetting
  `4.7477654`比full略差`0.0169168`。8个task mAP/F1全部提高，21/26最终类别AP提高。
- task6 Sadness/Sensitivity/Suffering AP增益为`0.1103/0.1351/4.4223`；对应final task7增益为
  `0.4832/0.1330/4.3098`，报告时区分引入task与最终task。
- 34个原始文件通过scp同步本地；runs/control/logs聚合SHA-256分别为
  `6fdfd37aa595975c5e070f69b732eab515597a116f7f4807db26f93a0aa14086`、
  `1abab97b8bc8a2b2625184b8ca0a3472595e4202f20e3d9f425187c63baf3a8f`、
  `487a6136c1ba892596df0225ee7f4d37ae6fc4496addc252b36a8fd0886367bc`，与服务器完全一致。
- 详细分析位于`output/emotic_track_a_dual_view_formal_test/20260903_145816/analysis.md`。
  本轮未新开训练；建议下一步锁定配置补seed1/2，不根据test继续改alpha/阈值/类别专用规则。
- 3.2MB小结果包`output/emotic_track_a_dual_view_formal_test/dual_view_formal_test_seed0_20260903_145816_small_results.tar.gz`
  已包含分析、JSON、16份test scores和日志，不含checkpoint；SHA-256为
  `923092d7899029c4af4430c3f707eb228f6dbf3ea982db4e46297c45a0f794a0`。

## 2026-09-01：阶段一完成并启动阶段二ASL局部8组正式test

- 阶段一8组均完成240 epochs、13950 updates、skipped0，无运行异常。同批
  LR4e-4/scale0.1精确复现single1历史冠军final/average mAP`32.5365/39.1445`并排名第一。
- 次优LR5e-4/scale0.075为`32.3851/39.2462`，average高`0.1017`但final低`0.1514`；
  task0--4略高、task5--7下降，Sadness提高约`4.18`而Suffering下降约`4.50` AP。
  LR6e-4两组至少低`0.4977`，不扩展7e-4；阶段二固定LR4e-4/scale0.1。
- 阶段一40个小文件已同步，无checkpoint。180KB archive两端SHA-256均为
  `403004fba2f2244dc9c1f630c1f1490f89cc256dfe734d808a9cda64a941bc89`；分析文件为
  `output/emotic_track_a_image_token_asl_layer1_lr_scale_formal/20260901_171236/analysis.md`。
- 阶段二按用户要求继续直接report test。批次
  `image_token_asl_layer1_asl_local_formal_seed0_20260901_182542`包含锚点9.8/0/0.05、
  gamma-neg 8/12、clip0.0375/0.075及gamma-pos0.25/0.5/1.0共8组；固定layer1/b32/
  LR4e-4/scale0.1/ReLU/independent、AMP/TF32 on、无checkpoint，GPU0--7各一组。

## 2026-09-01：启动layer1 Adapter LR×scale阶段一8组正式test

- 用户明确validation与test耗时相近，要求跳过validation并直接并行全部8组held-out test。
  固定zero-based layer1、b32、ReLU、independent、主模型BCE + Adapter ASL 9.8/0/0.05、
  seed0、8 tasks×30 epochs、batch64、CLIP normalization、crop0.05、AMP/TF32 on、无checkpoint。
- 组合为LR4e-4×scale`0.075/0.1/0.125`、LR5e-4×三种scale、LR6e-4×scale`0.075/0.1`；
  `4e-4/0.1`作为同批冠军锚点，高风险`6e-4/0.125`未运行。
- 批次ID为`image_token_asl_layer1_lr_scale_formal_seed0_20260901_171236`。两次SSH握手被服务器
  reset，端口与密钥复核成功后才执行状态检查，未产生半启动目录。
- GPU0--7启动前均空闲、无runner；clean实验worktree为`94f3327`。8组各占一张GPU，均已生成
  config并开始初始化；每卡约1.8--2.5GB、最低仍余21.6GB，无OOM或启动异常。

## 2026-09-01：同步5组每层b32多层结果，多层路线收口

- 5组均完成240 epochs、13950 updates、skipped0，日志无OOM、非有限值、Traceback或写盘
  错误。最佳`[1,4]` b32/s0.05的final/average mAP为`32.2213/38.9746`，相对single1冠军
  低`0.3152/0.1699`；task1--7均下降，task6/7低`0.2804/0.3152`。
- `[0,1]` b32/s0.05、三层`[0,1,2]` b32/s1/30、`[1,8]` b32/s0.05、`[1,2]`
  b32/s0.1的final mAP依次为`32.0605/31.9493/31.7306/31.6235`，均未超过冠军或首批
  多层最佳`[1,2]` b16/s0.05的`32.3233`。
- b32相对小容量对应组的final变化为`[0,1] +0.1816`、`[1,4] -0.0277`、
  `[1,8] -0.3211`、三层`+0.1629`、`[1,2]` s0.1 `-0.1307`。容量效应没有一致方向，
  无法形成可推广的多层收益。
- 5组25个小文件已单独同步，不含checkpoint；112KB archive两端SHA-256均为
  `72995ac436e75d0f9d51eff3da2c0c1c0823cbc8051b47c4b13d3b7e8eb37698`。详细分析见
  `output/emotic_track_a_image_token_asl_layer1_multilayer_formal/20260901_100337_b32_extension5/analysis.md`。
- 服务器已无本批runner。20组统一结论为固定single1 b32/LR4e-4/scale0.1；停止多层、
  bottleneck和Adapter LR扩展。当前未启动新实验。

## 2026-09-01：首批15组完成并追加5组每层b32多层test

- `image_token_asl_layer1_local_multilayer_formal_seed0_20260901_100337`首批15组均完成240
  epochs、13950 updates、skipped0。layer1局部网格最佳b32/LR3e-4 final mAP`32.1281`，
  其余b24/b28/b40组合为`31.5292--32.0788`，均未超过已完成的single1 b32/LR4e-4
  冠军`32.5365`。single7 FP32补测为`31.7931`，也未取胜。
- 多层归一化最佳为`[1,2]` b16/scale0.05的`32.3233`，其次`[1,4]` b16/scale0.05
  `32.2490`；`[1,8]`为`32.0516`、`[0,1]`为`31.8789`、三层b12为`31.7864`。
  `[1,2]` b32/scale0.05仅`31.7764`，而b16/scale0.1为`31.7542`，说明容量或总残差强度
  放大都没有改善该相邻双层。
- 用户要求多层再补每层b32版本。新增5组：`[0,1]/[1,4]/[1,8]` b32/scale0.05、
  `[0,1,2]` b32/scale1/30、`[1,2]` b32/scale0.1；统一FP32/TF32 on、LR4e-4、正式test、
  无checkpoint。它们用于补齐跨深度组合和容量/强度上界，不改变已完成的归一化结论。
- 三层b32 FP32/TF32-off严格smoke通过，可训练参数839034、零初始化最大差`1.49e-8`。
  5组已在GPU0--4启动，20个总配置目录均已生成，初始核验无OOM、非有限值或Traceback。
- 首批15组已独立同步本地：75个小文件、无checkpoint，压缩包328KB，两端SHA-256均为
  `b6eb43e335ec0031f36d022ac701ff80aba0f78c29be27af393e906221169cbb`。新增5组仍在服务器运行，
  没有混入该包。
- 详细逐task与类别分析确认：最佳多层`[1,2]` b16/s0.05相对single1在8个task全部下降，
  final/average mAP低`0.2132/0.2309`，仅forgetting改善`0.1205`；single7 FP32在task6/7低
  `0.7912/0.7434`。分析文件为
  `output/emotic_track_a_image_token_asl_layer1_multilayer_formal/20260901_100337_initial15/analysis.md`。

## 2026-09-01：并行启动single7 FP32、layer1局部网格和归一化多层test

- 用户要求直接并行三条held-out test路线。批次
  `image_token_asl_layer1_local_multilayer_formal_seed0_20260901_100337`共15组，统一为seed0、
  8 tasks×30 epochs、batch64、主模型BCE + Adapter ASL 9.8/0/0.05、ReLU、independent、
  CLIP normalization、crop0.05、TF32 on、无checkpoint。
- single7使用FP32、layer7/b32/LR4e-4/scale0.1，补跑此前AMP非有限失败的高validation候选。
  layer1局部网格使用AMP，运行bottleneck`24/28/32/40` × LR`3e-4/4e-4`中除已完成
  b32/LR4e-4冠军外的7组。
- 多层使用FP32并围绕layer1设计7组：`[0,1]/[1,2]/[1,4]/[1,8]`采用每层
  b16/scale0.05，使总参数量和总残差强度近似single1 b32/scale0.1；增加`[1,2]`
  b32/scale0.05与b16/scale0.1两个解耦控制，以及`[0,1,2]` b12/scale1/30三层归一化。
- 初始FP32/TF32-on smoke被纯FP32容差拦截，单层/双层/三层最大差约`1.1e-5--2.2e-5`；
  判定为TF32重复前向数值差而非多层特有错误。FP32/TF32-off严格复测中single7、四种双层及
  三层全部通过，最大差约`6.52e-8`；正式训练按用户要求保持TF32 on。
- 服务器主实验worktree为clean`94f3327`，8张GPU启动前均空闲。GPU0--6各两组、GPU7一组；
  15组全部生成config并进入task0。各卡总显存约2.6--5.5GB，最低仍余18.6GB；启动核验没有
  OOM、非有限值或Traceback。当前不持续盯跑，完成后同步JSON与日志分析。

## 2026-09-01：同步层位置正式test，layer1成为探索性新冠军

- 批次`image_token_asl_layer_formal_seed0_20260831_154234`已结束：single1/2/3/4/5/11均完整
  完成240 epochs、13950 updates、skipped0；single7在task3 epoch16后因非有限ASL logits
  终止；pair`[2,3]`完成240 epochs，但task3 epoch17--29共跳过91次AMP optimizer update。
- zero-based single1的final/average mAP为`32.5365/39.1445`，相对layer8旧冠军
  `32.4193/38.8789`提高`0.1172/0.2656`；cF1/oF1提高`0.4167/0.2811`，forgetting降低
  `0.0934`。除层索引外配置逐字段相同，8个task mAP均高于layer8，因此它是当前正式指标的
  探索性新冠军。
- single1的收益集中于task4/5（`+0.5355/+0.6315`），task6/7仅`+0.0329/+0.1172`；最终
  Fear/Fatigue/Aversion等改善，但Suffering/Sadness下降`7.0468/4.9255` AP，仍有类别交换。
- 完整候选其余排名为single4`32.0577`、single5`31.9281`、single2`31.9014`、single3
  `31.3633`、single11`31.0015`、pair`[2,3]``30.8747`。多层既无总mAP收益又有AMP跳步，
  不再增加层数。
- 旧FP32 validation与新AMP test在6个完整单层上的final mAP Pearson相关仅`-0.273`；
  layer3的validation第一没有外推到test，数值模式与split共同造成排序反转。single7的失败
  也表明AMP对ASL层位置并非无关扰动。
- 结果已同步至本地，39个小文件、不含checkpoint。192KB archive在服务器与本地SHA-256均为
  `d8e22c7c8cab09af697ce9c705530af5446c7de51b168d2b3049037cf46380c4`。分析见
  `output/emotic_track_a_image_token_asl_layer_formal/image_token_asl_layer_formal_seed0_20260831_154234/analysis.md`。
- `+0.1172`是从多个held-out test候选中筛出的探索性小效应，存在多重比较乐观偏差；不能作为
  稳定或显著提升。当前未启动新实验。

## 2026-08-31：审计层位置结果并排队8组正式test

- 重新核对历史产物后确认：Image-token Adapter单层`0--11`搜索、15组多层screen以及
  single8/single9/pair8_9 BCE确认均为seed0完整8-task validation-only，此前没有对
  layer3/layer7/layer11或多层结构运行held-out test。
- validation与test使用相同训练协议但不同评估split，并非互不相关；此前不同批次validation
  波动约`0.4--0.6` mAP，而且层搜索使用AMP off/TF32 on、当前正式冠军使用AMP/TF32 on，
  因此validation排序不能保证test排序。
- 按用户当前“只追最终test mAP、个别类别可下降”的目标，取消旧的类别/F1/forgetting否决
  门槛。单层ASL同批超过disabled的候选为zero-based layer`1/2/3/4/5/7/11`；其中layer3、
  layer7相对同批layer8 final validation mAP分别高约`1.1007/0.8227`。多层仅保留各自同批
  超过disabled且最高的`[2,3]`，其余多层ASL不进入test。
- 8组共同配置为EMOTIC seed0、8 tasks×30 epochs、batch64、主模型BCE + Image-token
  Adapter ASL 9.8/0/0.05、b32、Adapter LR4e-4、scale0.1、ReLU、independent、CLIP
  normalization、crop0.05、AMP/TF32 on、reporting test、无checkpoint。
- 批次ID为`image_token_asl_layer_formal_seed0_20260831_154234`，输出位于服务器
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_image_token_asl_layer_formal_v0.1/`。
  启动时8张卡均被另一批进程占用、仅余约6--10GB；已为GPU0--7各挂一个等待器，要求空闲
  显存至少20GB且连续两次60秒检查通过后才启动。8个等待器均已核验存活，当前未抢占显存。

## 2026-08-31：直接启动 b32 附近容量/LR 8组正式test

- 用户明确validation与test耗时接近时可跳过validation，直接追求最高正式test mAP。因此固定
  当前最优b32/LR4e-4/scale0.1/ReLU协议，将bottleneck`24/28/32/40` × LR`3e-4/4e-4`
  全8组直接运行seed0 held-out test，不先运行validation。
- 批次ID为`image_token_asl_local_capacity_lr_amp_formal_seed0_20260831_124751`，GPU0--7各一组。
  共同配置为8 tasks、30 epochs/task、batch64、layer8、scale0.1、ReLU、independent、主模型BCE +
  Adapter ASL 9.8/0/0.05、CLIP normalization、crop0.05、AMP/TF32 on、无checkpoint。
- 启动前8卡均有其他高利用率任务，但仍余8.6--11.8GB显存；按用户要求不等待空闲，不停止
  其他进程，每卡追加一组。启动后最低仍余约6.2GB，未接近OOM。
- 8组task0已到epoch3--4，均84 steps、skipped0，单epoch约15--17秒，无OOM、NaN、Inf、
  Traceback、RuntimeError或写盘错误。服务器实验worktree为clean`94f3327`。
- 8组随后均完成240 epochs、13950 updates、skipped0，完成标记各唯一，日志无OOM、NaN、Inf、
  Traceback、RuntimeError或写盘错误。同批b32/LR4e-4精确复现历史冠军全部主指标和曲线，
  final mAP为`32.4193`，仍是第一。
- 排名2--8为b24/LR3e-4`32.2492`、b28/LR4e-4`32.1666`、b32/LR3e-4`32.1172`、
  b40/LR4e-4`31.9602`、b28/LR3e-4`31.8790`、b24/LR4e-4`31.2931`、b40/LR3e-4
  `31.1764`；没有新冠军。
- b24/LR3e-4虽final mAP低`0.1702`，但average mAP高`0.2668`、task5--7平均高`0.0104`。
  组别分解显示它改善多个早期任务，但task6组均低`3.5030`，Suffering低`8.2892`，因而最终落后。
- 41个小文件已同步本地，archive 180KB，SHA-256为
  `acc4e0682ecc6ff170dc92e1663dafb4d94e97cc5aa7d56c03696b440dc1a978`，不含checkpoint。统一容量/LR
  搜索基本收口；下一步应转ASL局部微调或task-dependent Adapter超参。

## 2026-08-31：并行启动 b16 AMP 正式test与 scale×activation 搜索

- 用户要求不等b16正式结果，直接利用8卡同时完成一组b16 AMP/TF32-on held-out test和
  8组b32 scale×activation完整validation。为对齐历史冠军，validation也使用AMP/TF32 on。
- 共同配置为seed0、8 tasks×30 epochs、batch64、layer8、LR4e-4、independent、主模型BCE +
  Image-token Adapter ASL 9.8/0/0.05、CLIP normalization、crop0.05、无checkpoint。formal使用b16、
  scale0.1/ReLU/reporting test；validation固定b32，搜索scale`0.025/0.05/0.1/0.2`和ReLU/GELU。
- 启动前GPU0--7全空闲、无残留runner，服务器实验worktree为clean`94f3327`。初次SSH握手
  被重置两次，端口和密钥复核后恢复，未产生半启动任务。
- formal batch为`image_token_asl_b16_amp_formal_seed0_20260831_114209`，validation batch为
  `image_token_asl_scale_activation_amp_seed0_20260831_114209`。GPU0同时运行formal和一组validation，
  GPU1--7各一组；共9个tmux会话。
- 9组task0 epoch2均完成84 steps、skipped0，GPU0双进程约5.2GB，其他卡约2.4GB，无
  OOM、NaN、Inf、Traceback、RuntimeError或写盘错误。预计约45--55分钟完成。
- b16 AMP/TF32-on formal完整完成240 epochs、13950 updates、skipped0，final/average mAP为
  `31.3796/38.8129`，未超过历史b32冠军`32.4193/38.8789`。它在task0--4略高，但task6/7
  低`1.0856/1.0397`；因而排除“只对齐AMP/TF32就能让b16取胜”的假设。
- scale×activation中`0.1/GELU`、`0.2/ReLU`、`0.2/GELU`在task3因非有限ASL logits终止，
  其余5组完成240 epochs、13950 updates、skipped0。原`0.1/ReLU`在final/average/task5--7平均mAP
  三项均第一，为`42.6673/49.2378/44.8851`；其他有效组final mAP低`0.5031--0.7962`。
- 结论是保留b32/LR4e-4/scale0.1/ReLU/AMP+TF32，不运行新正式test，不继续扩scale或修复
  GELU。下一局部搜索候选为bottleneck`24/28/32/40` × LR`3e-4/4e-4`。
- 43个小文件已同步本地，archive为160KB、SHA-256
  `29c87d99ddcc868bd0c1989ec921d5c22c20a36c9a6a6c77c9d8220254241461`，不含checkpoint。

## 2026-08-31：启动 b16/b64 LR4e-4 正式test

- 用户明确目标改为尽快最大化正式test final mAP，不再以Sadness、Sensitivity、
  Suffering、F1或forgetting作为候选否决门槛。阶段一validation最高的b16/LR4e-4
  与次高b64/LR4e-4进入一次性seed0 held-out test。
- 服务器GPU0--7启动前均空闲；clean实验worktree为
  `/mnt/haoyuan/workspace/multi-lane-main-asl-routing@94f3327`。b64真实CLIP FP32/TF32-off
  Adapter-ASL smoke通过，可训练参数788314。
- 两组于00:35在GPU0/1并行启动，batch ID为
  `image_token_asl_capacity_formal_seed0_20260831_003546`。共同配置为8 tasks、30 epochs/task、
  batch64、layer8、Adapter LR4e-4、scale0.1、ReLU、independent、主模型BCE + Adapter ASL
  9.8/0/0.05、CLIP normalization、crop0.05、AMP/TF32 off、test reporting；仅bottleneck为16/64。
- 服务器磁盘显示100%；为避免历史正式运行每组约2.7GB checkpoint导致中途写入失败，
  本轮显式关闭checkpoint，预计每组仅约150KB JSON外加日志。根目录在root保留块上的
  16MB写入测试通过。
- b16/b64 task0 epoch1均完成84 steps、skipped0，loss为`0.614753/0.614830`，Adapter loss为
  `0.028270/0.028179`；GPU显存约3.4/3.0GB，无OOM、NaN、Inf、Traceback或RuntimeError。
- 两组后续均完成240 epochs、13950 updates、skipped0，完成标记各唯一且日志无数值、显存或
  写盘错误。b16的final/average mAP为`32.0269/38.6674`，b64为`31.3193/38.4295`；
  两者均未超过历史b32冠军`32.4193/38.8789`。
- b16相对冠军final mAP仅低`0.3924`，cF1/oF1反而高`0.1317/0.2205`；b64的final mAP
  低`1.1000`。b16比b64高`0.7076` final mAP，容量64不再保留。
- 历史b32配置为AMP/TF32 on，本轮b16/b64为AMP/TF32 off；核心代码差异只增加非有限值
  检查和checkpoint开关，正常loss路径未改变。因此下一个最小对照应只b16对齐冠军精度模式。
- 11个小文件与两份日志已同步本地；压缩包48KB，SHA-256为
  `66ef7139375d2913830bc5683f26c378506c3e2430fc7f18b47d0b9bd74d1484`，不含checkpoint。
- 按用户批准对服务器checkpoint做了限定清理：只删除CocoER、旧Task Adapter Bank、
  EMOT-Net+CCIM和DSCT的8个明确失败/中止实验`checkpoints/`目录，保留日志、
  配置与指标。实际释放`6796956 KiB`（约6.48 GiB），8个目标均已复核不存在。
  删除未触及任何成功实验或当前b16/b64运行；两组正式test仍正常。ext4预留块使
  `df`仍显示100%，root可用的实际空间约139.3 GiB。

## 2026-08-26：准备 Image-token Adapter-ASL 容量/LR阶段一

- 用户明确固定主模型BCE、Adapter ASL，不再把Adapter-BCE作为主优化方向。从
  `exp/emotic-image-token-pair89-confirmation@4213310`创建
  `exp/emotic-image-token-asl-capacity-lr`。
- 阶段一预注册12个Adapter-ASL组合：zero-based layer8、scale0.1、ReLU、independent、
  ASL 9.8/0/0.05固定，联合搜索bottleneck`8/16/32/64`和Adapter LR
  `1e-4/2e-4/4e-4`；加入fresh Adapter-disabled joint-BCE锚点，共13组。
- 8卡launcher先并行8组，GPU0--4完成首组后自动接续剩余5组，一次启动即可完成阶段一。
  每组均为seed0完整8-task val-only、30 epochs/task、batch64、legacy、CLIP normalization、
  crop0.05、AMP off、TF32 off、无checkpoint；不运行正式test。
- 汇总器逐组核验同一clean commit/tree、240 epochs、13950 updates、skipped0、无checkpoint、
  精确Adapter参数量和ASL路由。候选需相对disabled与b32/LR4e-4锚点通过全部类别/F1/forgetting
  门槛，且final mAP至少提高0.5，才允许进入scale×activation阶段。
- worker已增加`NO_TF32`开关，smoke增加`--no-tf32`并输出实际TF32状态；新增b64最大容量
  Adapter-ASL smoke、13组自动队列、严格汇总器和3项测试。本地Shell语法、Python3.9编译及
  `git diff --check`通过；本机系统Python缺少PyTorch，完整测试待服务器`ddp`环境执行。
- 实现提交`94f3327`已推送并由服务器独立实验worktree安全切换；服务器完整Track-A测试42/42
  通过。GPU1 b64真实CLIP严格FP32 Adapter-ASL smoke通过，日志确认TF32 off、可训练参数
  788314、zero-init最大差`1.8626451e-08`。
- 13组队列在tmux`mla_image_token_asl_caplr_s0_20260826_164945`启动，batch ID为
  `image_token_asl_capacity_lr_seed0_20260826_164945`。首轮GPU0--7依次运行disabled、冠军
  b32/LR4e-4、b8三种LR及b16三种LR；8组均已完成至少task0 epoch4，84 steps、skipped0，
  ASL loss有限且无异常。
- 启动观察时每卡总显存约2.8--3.0GB、剩余21GB以上。GPU0--4首组完成后会自动接续b32低LR
  和b64三种LR；当前不运行正式test，实验worktree固定clean`94f3327`直至13组完成并汇总。
- 用户确认可以单卡并行多组时，首轮8组已到task4，因此不停止重跑。新增临时detached clean
  worktree`/mnt/haoyuan/workspace/multi-lane-main-asl-capacity-lr-parallel@94f3327`，把原计划
  第二轮5组立即分别加入GPU0--4；13组现已全部同时运行。
- 新增5组task0 epoch1均完成84 steps、skipped0，约24--25秒；GPU0--4双进程实际总占用
  5.9--6.1GB、剩余约18GB，无OOM或非有限ASL loss。launcher本地实现同步改为默认13进程
  同启，便于未来一键复现；当前批次完成后需手动运行严格汇总，避免原串行父launcher的重复
  目录检测影响结果判定。

- 13/13组随后全部完成并已同步到本地结果包；每组均为240 epochs、13950 updates、skipped0，
  无OOM、NaN、Inf、Traceback或RuntimeError。fresh disabled、b16/LR4e-4、b64/LR2e-4的
  final mAP分别为`42.0628/42.5718/42.3616`，但最高mAP候选牺牲Sensitivity并恶化
  forgetting；b32/LR1e-4虽通过锚点门槛，却相对fresh disabled压低task6的Sadness和Suffering。
  严格汇总无合格winner，不进入scale×activation、不扩大容量/LR、不运行正式test。详细结果与
  白名单归档见本地`output/emotic_image_token_tuning/asl_capacity_lr/...results_package_v2/`。
- 2026-08-30再次从服务器核验并同步同一batch，严格汇总内容与原分析完全一致。
  本地新归档为`..._results_20260830.tar.gz`（344 KB），SHA-256校验通过，含68个结果文件和
  19个日志，不含checkpoint。服务器实验worktree仍为clean`94f3327`。

## 2026-08-26：同步并分析 pair8/9 BCE 同批确认

- batch`image_token_pair89_confirmation_seed0_20260825_132139`四组全部完成；每组8 tasks、
  240 epochs、13950 updates、skipped0、exit code0，同一clean`e50b4a3`，无OOM、NaN、Inf、
  异常或checkpoint。
- disabled/single8/single9/pair8_9的final mAP分别为
  `41.863114/42.422405/41.615440/42.350681`，average mAP分别为
  `48.406695/49.309657/47.820751/49.008467`。single8是本批final/average mAP最高且
  forgetting最低的结构。
- pair相对fresh single9虽提高final/average/task6 mAP`0.735241/1.187716/1.020656`，但
  Sensitivity下降`1.210430`、forgetting恶化`0.216919`；相对disabled也使forgetting恶化
  `0.193886`。严格结果为`confirmed_for_formal_test=false`，不运行正式test。
- single8相对disabled在task0--7各阶段mAP均提高，final/average/task6提高
  `0.559291/0.902963/0.652256`且forgetting改善`0.093862`，但Sadness下降`5.071147`，仍未
  通过全部硬门槛。single9整体退化；停止single9、pair、多层、扩容与ASL。
- task6训练视图只有627个样本，三类正例为Sadness260、Sensitivity316、Suffering188；
  Sensitivity并非最稀有却只有约6--7 AP。pair将每task Adapter参数从49952加倍到99904后主要
  产生类别收益交换和更高forgetting，现象更符合小数据下的方差/过拟合而非容量不足。
- 28文件小结果包已同步本地并逐项SHA-256通过，不含checkpoint；archive SHA为
  `3e449853a5520b30d7c413a41a3283ddf332757065f1ac5bd33fbcb386982ad2`，详细分析见结果目录
  `analysis.md`。
- 配置复核发现此前日志中的FP32表示AMP关闭，但`config.json`实际为`tf32=true`；四组相对比较
  仍公平，下一轮若筛选约0.1--0.5点小效应，应先在launcher显式传`--no-tf32`并同批重建
  disabled/single8控制，避免继续混用“AMP off”和“严格FP32”概念。

## 2026-08-25：准备 pair8/9 BCE 最小同批确认

- 用户确认执行fresh disabled、single8、single9、pair`[8,9]`四组最小BCE validation；从
  `exp/emotic-image-token-multilayer-screen@1014831`创建
  `exp/emotic-image-token-pair89-confirmation`。四组使用GPU0--3同批一轮，GPU4--7不占用。
- 固定seed0、完整8-task val-only、FP32、30 epochs/task、batch64、legacy、CLIP normalization、
  crop0.05、b32、Adapter LR4e-4、scale0.1、ReLU、independent、无checkpoint；不运行ASL或
  held-out test。
- 新增4-GPU资源门控启动器和严格确认汇总器。pair除相对disabled的全部硬门槛外，还必须相对
  fresh single9保护final/average/task6 mAP、task6三个新类与forgetting，F1下降不超过0.5；
  只有全部通过才标记`confirmed_for_formal_test=true`。
- 本地Shell语法、Python3.9编译、3项隔离汇总器测试和`git diff --check`通过；完整Track-A测试
  与pair8/9真实CLIP smoke待Git同步服务器后执行。
- 实现提交`e50b4a3`已推送并安全同步到服务器独立实验worktree；服务器完整Track-A测试
  39/39通过。pair`[8,9]`真实CLIP FP32 BCE smoke通过，可训练参数789082，zero-init最大差
  `1.4901161e-08`，未发现冻结、梯度路由或数值异常。
- 四组已于2026-08-25 13:21在tmux`mla_image_token_pair89_s0_20260825_132139`启动，batch ID为
  `image_token_pair89_confirmation_seed0_20260825_132139`。GPU0--3分别运行disabled、single8、
  single9和pair8_9；四组task0 epoch1均完成84 steps、skipped0，耗时12.5--14.6秒，训练loss
  有限且日志中无OOM、NaN、Inf、Traceback或RuntimeError。
- 启动观察时每卡总显存占用约2.4--2.8GB、剩余21.2GB以上；GPU4--7保持空闲。实验worktree
  固定clean`e50b4a3`直至四组完成并自动生成严格确认汇总；当前没有ASL、其他多层或正式test。

## 2026-08-25：准备 Image-token Adapter 多层受控诊断

- 用户提出直接对layer3/layer11运行正式test并探索多层。根据上一阶段预注册规则，两者都不能
  视为预期稳健：layer3 ASL虽final mAP提高`0.976536`但Suffering下降`2.695190`；layer11
  ASL虽改善Sadness/Suffering但Sensitivity下降`1.126123`、forgetting恶化`0.300807`。因此
  暂不消耗held-out test，先做同批validation复核。
- 从`exp/emotic-image-token-structure-tuning@5ba055b`创建
  `exp/emotic-image-token-multilayer-screen`。设计15组8卡两轮：disabled，single3/single11
  的BCE/ASL，以及`[2,3]`、`[3,7]`、`[3,11]`、`[8,9]`、`[7,8,9,10,11]`五种多层的
  BCE/ASL。最后一组表示物理第8--12个block；所有代码参数继续使用zero-based索引。
- 新增多层8卡启动器和严格汇总器。多层必须先通过相对disabled的全部硬门槛，ASL还必须
  相对同结构BCE通过；此外final/task6 mAP不能低于同批single3/single11同loss最佳值。只有
  通过者才允许讨论正式test，不能只按多层final mAP排序。
- 当前实现的多层Image-token Adapter在各指定block独立处理冻结`LN1(CLS+patch)`，仅影响该层
  selector匹配，不把适配token写回CLIP残差流，也不是前一层Adapter输出喂给后一层的级联结构。
  5层配置每task Adapter参数为249760，8卡24GB 4090预计有充足空间，仍先以真实CLIP FP32
  `[3,11]` smoke验证forward/backward、梯度路由和冻结行为。
- 本地Shell语法、Python3.9编译、3项隔离多层汇总测试与`git diff --check`已通过；完整Track-A
  测试和GPU smoke待代码经Git同步到服务器独立实验worktree后执行。
- 实现提交`976f2a1`已推送并安全同步；服务器完整Track-A单测36/36通过。GPU0真实CLIP
  layers3+11 FP32 Adapter-ASL smoke通过，可训练参数789082，zero-init最大差`1.7695e-08`，
  无冻结、梯度或数值异常。
- 15组队列在tmux`mla_image_token_multilayer_s0_20260825_111638`启动，batch ID为
  `image_token_multilayer_screen_seed0_20260825_111638`。第一轮8组均完成task0 epoch1，84
  steps/skipped0、16.0--18.0秒；GPU总占用约2.4--3.3GB且每卡仍余20.8GB以上，无OOM、NaN、
  Traceback或RuntimeError。剩余7组由各lane在第一轮结束后自动接续，不启动正式test。
- 15组最终全部完成，每组240 epochs/13950 updates/skipped0/exit code0，同一clean`976f2a1`，
  无异常且无checkpoint。唯一严格合格多层为`[8,9]` BCE：相对disabled final/average/task6
  mAP提高`0.939906/0.844164/1.007650`，task6三类提高
  `3.473313/2.236642/3.889481`，cF1提高`1.052756`，forgetting改善`0.048449`。
- 5个多层ASL相对各自BCE的final mAP全部下降`0.252--1.369`，没有ASL赢家；五层dense后段
  同样压低Suffering并恶化forgetting，停止ASL和继续堆层。
- `[8,9]`相对fresh single11 BCE的final/task6优势仅`0.185944/0.189651`；本批缺少fresh
  single9对照，而跨批pair相对旧single9绝对final只高`0.113899`，低于disabled跨批
  `0.423396`波动。因此当前只保留候选，不启动正式test，下一步最小验证是BCE-only fresh
  single8/single9/pair8_9。
- 93文件小结果包已同步本地并逐项SHA-256通过，不含checkpoint；archive SHA为
  `ddd5c6c0a07702a70094f4b89cec2cf0a2ef47db5be5a2006d60630688ce2f44`，详细分析已写入本地
  结果目录`analysis.md`。

## 2026-08-25：同步并分析 Image-token Adapter 单层位置搜索

- batch`image_token_layer_search_seed0_20260822_235242`的25/25组全部完成：同一clean
  `d63da6b`、每组8 tasks/240 epochs/13950 updates/skipped0/exit code0，总计6000 epochs与
  348750 updates，无OOM、NaN、Inf或异常，无checkpoint；tmux已退出且无残留runner。
- disabled锚点final/average mAP为`41.955741/48.656124`。BCE的aggregate最佳为layer9，
  final/task6 mAP提高`0.402611/0.469971`，但Sadness下降`1.836305`、forgetting恶化
  `0.216600`；全部12个BCE层都使forgetting恶化，没有合格层。
- ASL aggregate最佳为layer3，final/average/task6 mAP提高`0.976536/0.956794/1.048385`，
  但Suffering下降`2.695190`、forgetting恶化`0.043960`。layer7牺牲Sadness换Suffering，
  layer11同时提高Sadness/Suffering但牺牲Sensitivity并显著恶化forgetting；没有ASL层同时
  通过相对同层BCE和disabled的全部门槛。
- 自动汇总最终为`eligible_bce_layers=[]`、`eligible_asl_layers=[]`、两者winner均null，按预先
  规则不进入bottleneck/LR，不扩大容量或多层，不启动test。位置效应非单调且主要表现为
  task6类别收益交换，不能只按final mAP选择layer3。
- 本批layer8 BCE与上一批同训练数学/seed的FP32 layer8 BCE仍有final/average mAP
  `-0.307112/-0.719150`重复运行差异，提示小于约0.3--0.7点的收益可能落在GPU数值轨迹波动
  范围内；本轮更不能把layer9 BCE的`+0.4026`视作稳健改进。
- 153文件白名单结果包已同步本地，无checkpoint；archive和本地SHA均为
  `8f6d4dd4f6fa0cb9aa0f917dd6f7f971c0acde77b5742e01608142ab356e7c05`，包内153/153逐项
  校验通过。详细分析位于结果目录`analysis.md`。

## 2026-08-22：准备 Image-token Adapter 结构调参第一阶段

- 从`exp/emotic-image-token-asl-stable-refine@fb8037f`创建
  `exp/emotic-image-token-structure-tuning`。本阶段系统搜索Image-token Adapter本身的层位置，
  不使用此前Task-lane layer5/8/11结论，也不同时改变层、容量、LR、scale或activation。
- 第一阶段预注册25组：1个FP32 Adapter-disabled joint-BCE锚点，以及zero-based layer0--11
  各一组Image-token joint-BCE和一组主模型BCE + Adapter ASL。结构固定b32、Adapter LR4e-4、
  scale0.1、ReLU、independent；ASL固定9.8/0/0.05。全部为seed0完整8-task validation-only、
  30 epochs/task、batch64、legacy监督、CLIP normalization、crop0.05，不保存checkpoint。
- validation worker支持显式`disabled/image_token`和独立日志目录。新增8-GPU启动器，把25组轮转
  分配到GPU0--7；全局smoke使用最先空闲卡，随后每张卡在每个任务前独立等待连续两次
  `free>=8000MiB`且`util<=10%`，默认间隔60秒，不抢占当前GPU任务。
- 新增层搜索严格汇总器和3项合成结果测试。汇总器拒绝配置/精度/Git漂移、不完整epoch、更新
  数不符、skipped step与checkpoint；位置选择必须同时保护task6 Sadness和Suffering，并以
  同层BCE为Adapter-ASL的直接对照；ASL还必须相对disabled通过同一组门槛。后续
  bottleneck/LR阶段依赖本阶段赢家，本轮不提前排队。
- 本地Shell语法、Python 3.9编译、`git diff --check`和3项隔离汇总器测试通过；完整Track-A
  unittest需服务器`ddp`环境，因本地Python没有torch而不能按正常包入口运行完整套件。
- 实现提交`d63da6b`已推送；Automatic Upload漂移备份到
  `/mnt/haoyuan/workspace/git-sync-backup-image-token-layer-search-upload-20260822`后，服务器
  ASL独立worktree安全切到该clean提交，完整Track-A测试33/33通过，test-only未触碰。
- 8卡队列进入tmux`mla_image_token_layer_s0_20260822_235242`等待，batch为
  `image_token_layer_search_seed0_20260822_235242`。首轮门控快照8卡仅余1906--4604MiB，
  均未达到8000MiB；输出只有manifest，无config、GPU smoke或训练runner。实验worktree固定
  `d63da6b`直到全部运行结束，避免各轮结果Git元数据不一致。

## 2026-08-22：同步并分析 ASL FP32 稳定版局部搜索

- batch`image_token_asl_stable_refine_seed0_20260821_231444`的13组全部完成：12个ASL
  局部组合与1个joint-BCE均为8 tasks、240 epochs、13950 updates、skipped0、exit code0，
  同一clean`3564e12`且`amp=false`。无OOM、非有限数值或异常，FP32成功消除上一轮AMP失败。
- 严格`stable_refine_fp32`汇总没有合格赢家。12个ASL的final cF1全部低于BCE，forgetting
  全部更差；虽然部分提高final mAP、oF1和Suffering，但没有配置同时保护Sadness与宏观指标。
- FP32 BCE五项为`42.164859/48.795463/37.501026/58.083137/0.832476`。final mAP最高的
  `gn9.8/clip0.05`五项变化为`+0.425109/+0.660861/-0.635873/+0.443694/+0.058057`，
  task6 Sadness/Sensitivity/Suffering变化`-2.088062/-1.408021/+6.074236`。
- `gn16/clip0.075`只失败Sadness硬门槛，average mAP/oF1/Suffering分别提高
  `0.850003/0.841133/6.925002`，但Sadness下降`2.326867`、forgetting恶化`0.213311`，
  不按单项收益放宽预注册规则。
- 同参数9.8/0.05由AMP切到FP32后，cF1与Sadness增益从`+0.6864/+1.4049`变为
  `-0.6359/-2.0881`；Suffering仍提高但幅度从`8.6751`降至`6.0742`。说明小幅收益对精度
  与优化轨迹敏感，单seed不能视为稳健结论。
- 81个JSON、日志、清单文件已打包同步，无checkpoint；服务器/本地archive SHA-256均为
  `5e917f92033491bf6d281a6e9f281167434f40194dd6188cd624ac6a1f302e22`，归档内逐文件校验
  全部通过。详细分析写入本地结果目录`analysis.md`，未启动gamma-pos或新test。

## 2026-08-21：同步并分析 Image-token Adapter-only ASL 第一阶段结果

- 第一阶段batch `image_token_asl_loss_seed0_20260820_191924`已结束。21组预注册配置中18组
  完整完成，均为8 tasks、240 epochs、13950 updates、skipped0；3组在task3因非有限ASL
  loss失败：`gn4/clip0`、`gn6/clip0.025`、`gn9.8/clip0.025`。失败不是OOM，按预注册
  完整性规则判为无效且不重跑。
- 缺失的`gn9.8/clip0`已在原实验提交`b99480e`补齐并正常完成。failure-aware汇总器生成
  `loss_search_summary.json`，服务器完整单元测试29/29通过，当前无本轮训练进程且GPU0--7
  均空闲。
- 相对joint-BCE validation，严格赢家`gn9.8/clip0.05`的final/average mAP为
  `42.667273/49.237821`，提高`0.709193/0.922159`；final cF1/oF1提高
  `0.686412/0.430169`，8个task mAP均提高。forgetting提高到`1.017189`，即恶化
  `0.076460`。
- 赢家task6 mAP提高`0.695724`；Sadness/Sensitivity/Suffering分别变化
  `+1.404916/-0.530427/+8.675063`，三类均值提高`3.183184`。它通过所有硬门槛，但只证明
  Suffering和整体排序获益，不能证明Sensitivity或旧类保持已解决。
- 只有`gn9.8/clip0.05`和`gn9.8/clip0`通过全部门槛；后者final mAP提高`0.526062`，但
  final cF1下降`0.176099`、forgetting恶化`0.108917`，综合列第二。其余若只看final mAP
  会忽略Sadness/Suffering或F1门槛退化。
- 107个结果/日志/清单文件已在服务器按白名单打包，无checkpoint，压缩包512KB；服务器与
  本地archive SHA-256均为
  `90e0ea0817ec0ea266e72f3961a58e4f2abe89603c31f4755ef91c8ad0ab7684`，逐文件SHA校验通过。
  本地已解压至`output/emotic_track_a_image_token_asl_hparam/`并新增`analysis.md`。
- 本轮未启动下一阶段。赢家gamma-neg仍处搜索上边界，建议先局部扩展到
  `gamma_neg={8,9.8,12,16}`、`clip={0.0375,0.05,0.075}`，复用已有赢家后需11个新运行；
  只有确认内部最优后才搜索gamma-pos，并继续只用validation。
- 用户确认使用8张4090并行继续。进一步审计发现三个失败配置都在task3约2000次连续更新后
  开始出现AMP GradScaler跳步，随后跳步增多并产生非有限logits/loss；这与默认GradScaler
  增大loss scale的时间点吻合，不是数据缺失或OOM。
- 从当前分支创建`exp/emotic-image-token-asl-stable-refine`。为避免把不同数值协议混排，
  稳定版统一关闭AMP，以FP32重跑12个局部ASL组合及1个joint-BCE；因此不复用旧9.8/0.05。
  新增8-GPU两轮队列、FP32 GPU smoke入口、稳定版严格汇总profile和有限logit/target诊断。
  实现提交`3564e12`已推送并由服务器ASL独立worktree安全切换；服务器30/30完整单测通过。
- GPU0真实CLIP FP32 Adapter-ASL smoke通过：trainable parameters为739130，zero-up与disabled
  logits最大差`1.70e-08`，无梯度、冻结或数值异常。8张GPU启动前均有23.6GB以上空闲。
- 13组队列在tmux`mla_asl_stable_refine_s0_20260821_231444`启动，batch ID为
  `image_token_asl_stable_refine_seed0_20260821_231444`。第一轮8组全部进入task0 epoch2；
  epoch1均84 steps/skipped0、约16--17秒，单卡占用约2.8--3.0GB，无错误信号。第二轮5组由
  每卡lane在第一组完成后自动接续；不保存checkpoint，不读取held-out test。

## 2026-08-20：Image-token Adapter-only ASL 参数搜索框架

- 从`exp/emotic-image-token-asl-routing@129c73d`创建
  `exp/emotic-image-token-asl-hparam-search`，并保留此前尚未提交的四组结果分析与三份上下文
  文档改动。
- 第一阶段固定seed0、完整8-task validation、30 epochs/task、batch64、legacy监督、CLIP
  normalization、crop0.05、Image-token layer8/b32/LR4e-4/scale0.1/ReLU/independent；主模型
  继续BCE，只联合搜索Adapter ASL的5个gamma-neg与4个clip，并加入joint-BCE对照，共21组。
- 新增通用validation worker与8-GPU队列启动器；每张GPU同一时刻只运行一组，21组按轮转
  队列分配，全部完成后自动生成严格汇总。新增`--no-save-checkpoints`，只影响显式开启该参数
  的调参运行，历史/正式入口继续默认保存checkpoint。
- 队列新增可复现资源门控，默认要求每卡连续两次达到`free>=5000MiB`且`utilization<=10%`，
  间隔60秒；队列启动前在指定卡运行真实CLIP Image-token Adapter-ASL smoke。每条GPU lane
  在开始下一组前都会重新过门槛，防止其他任务临时占卡时继续叠加。
- 新增专用汇总器和3项单测：强制完整21组网格、相同clean commit/tree、240 epochs、13950
  updates、skipped0、无checkpoint，并按预注册task6/final/Sadness/Suffering/F1硬门槛排名。
  本地Python编译、Shell语法、3项独立汇总器单测与`git diff --check`通过；完整torch单测待
  服务器`ddp`环境执行。
- 服务器预检发现GPU0--7均被现有任务占用约20.4--22.2GB，当前不具备安全启动余量，因此未
  启动调参、未终止现有进程。Automatic Upload漂移已备份至
  `/mnt/haoyuan/workspace/git-sync-backup-image-token-hparam-upload-20260820`并恢复主worktree
  clean；ASL独立worktree保持clean，test-only worktree未触碰。
- 首个实现提交`397d74d`已推送并由服务器ASL独立worktree通过Git切换到同一clean HEAD；
  服务器完整Track-A单元测试28/28通过。GPU smoke没有挤入繁忙卡，改由资源门控在队列真正
  启动前自动执行。
- 资源门控补充提交`a0e0aee`已推送并由服务器fast-forward。第一阶段已在tmux
  `mla_image_token_asl_hparam_s0_20260820_191924`排队，batch ID为
  `image_token_asl_loss_seed0_20260820_191924`；首个GPU5快照为free3520MiB/util99%，门控
  正确等待。当前只是CPU侧每60秒轮询，没有GPU smoke或训练进程，也未增加显存占用。

## 2026-08-13：Image-token Adapter 的参数组级 ASL 三组实验

- 审计本地`CODE_DDP`实现与已有结果，沿用其Adapter ASL默认：gamma-neg9.8、gamma-pos0、
  probability clip0.05、eps1e-8、detach focal weight。MULTI-LANE保留legacy 26维监督视图和
  mean reduction，避免同时改变loss形状与历史梯度尺度。
- 从Image-token分支创建`exp/emotic-image-token-asl-routing`，新增参数组loss路由：
  `model_asl`、`adapter_asl`、`both_asl`。混合模式通过`autograd.grad`把model目标只送入
  selectors/prompts/head，把Adapter目标只送入当前task Adapter，消除联合图上的梯度串流。
- 新增ASL数值/梯度路由测试、GPU smoke路由参数、三组seed0正式worker和3-GPU启动器。三组
  固定full image、CLIP normalization、crop0.05、legacy监督、Image-token layer8/b32、
  30 epochs/task、batch64、held-out test。
- 实现提交`6d5430a`已推送。服务器为ASL分支创建独立worktree
  `/mnt/haoyuan/workspace/multi-lane-main-asl-routing`，不切换GPU2仍在运行原Image-token BCE的
  主worktree；Automatic Upload文件已备份到
  `/mnt/haoyuan/workspace/git-sync-backup-image-token-asl-upload-20260813`并恢复主worktree clean。
- 服务器25/25完整单测通过；GPU3/4/7依次完成`model_asl/adapter_asl/both_asl`真实CLIP
  smoke，三组可训练参数均为739130，初始等价最大差均在`4.2e-05`内，参数组梯度、冻结visual
  和concat inference正常。三组正式训练尚未启动。
- 验证记录提交`8840e96`已推送并由服务器ASL worktree fast-forward。三组seed0 held-out test
  正式实验在tmux `mla_image_token_asl_seed0_011602`启动，GPU3/4/7分别对应
  `model_asl/adapter_asl/both_asl`，run ID共同后缀为`20260813_011602`。
- 三组task0 epoch1均为84 optimizer steps、skipped0、约16.5秒；GPU占用2.0--2.4GB且均有
  21GB以上余量。model-ASL的model/Adapter loss为`0.01572653/0.76665431`，adapter-ASL为
  `0.61468159/0.02817775`，both-ASL为`0.01577781/0.01577781`；路由行为可观测且无异常。
- 原Image-token BCE与三组ASL均完成240 epochs/13950 updates、skipped0、exit code0，运行
  config为clean Git。按白名单打包四组JSON与正式/launcher日志，共24个小文件，不含checkpoint；
  各源文件已通过服务器/本地SHA-256一致性校验，本地统一104KB压缩包SHA-256为
  `60cb61ebe7f64d639f351821834c95539bad149ad0abe6e1d3f4796a2d8df884`。
- 四组final/average mAP依次为：BCE `31.676786/38.564709`、model-ASL
  `30.462064/38.238173`、Adapter-ASL `32.419329/38.878898`、both-ASL
  `32.199410/39.148237`。Adapter-ASL相对BCE的task6/final mAP提高
  `0.735797/0.742543`，task6 Sadness/Sensitivity/Suffering分别提高
  `7.524682/0.652493/8.239046`，三类均值提高`5.472074`。
- model-ASL/both-ASL的final oRecall接近100%、oPrecision约17%，oF1相对BCE下降
  `20.004362/19.356518`。确认是gamma-neg9.8强烈削弱负监督引起的固定阈值校准坍塌，不是
  训练未完成、OOM或梯度路由错误；Adapter-only ASL保留主模型BCE，因此F1基本稳定。
- 完整对照报告写入本地结果目录`comparison_analysis.md`。本轮结果只有seed0且直接使用
  held-out test，记录为探索性证据，不据此继续调gamma、阈值或启动新实验。

## 2026-08-13：实现 Image-token Adapter 并准备 seed0 正式实验

- 将上一阶段task-lane Adapter位置诊断与路线收口文档以提交`ea5f204`推送到
  `origin/exp/emotic-adapter-position-diagnostics`，随后新建
  `exp/emotic-image-token-adapter`，避免两种架构混入同一提交。
- 新增`image_token` Adapter模式：每个task独立路由Adapter，输入为目标CLIP block经`ln_1`
  归一化后的冻结`CLS + patch tokens`；输出仅修改selector读取的图像token视图，不修改冻结
  CLIP主干的后续残差流。zero-up初始化保证初始输出与disabled路径一致，初始化RNG继续隔离。
- runner、GPU smoke、配置元数据和单元测试已扩展到新模式；新增seed0专用正式启动器
  `scripts/emotic/run_multilane_track_a_image_token_adapter_seed0.sh`。
- 用户明确只跑seed0并允许跳过validation。正式配置：Split-EMOTIC B5-C3、full image、held-out
  test、8 tasks、30 epochs/task、batch64、seed0、legacy loss、CLIP normalization、crop0.05、
  image-token Adapter layer8/bottleneck32/LR4e-4/scale0.1/ReLU/independent。
- 本地Python编译与Shell语法通过；本地系统Python缺少torch/numpy，完整单测和GPU smoke改在
  服务器`ddp`环境执行。
- 实现提交`e10324f`已推送到远端并由服务器通过Git安全切换；额外test-only worktree未修改。
  服务器完整22项单元测试全部通过。
- GPU2真实ViT-B/16 Image-token Adapter smoke通过：trainable parameters为`739130`，初始
  等价最大差`3.4332275e-05`，Adapter梯度有限、visual encoder无梯度、无OOM。正式训练尚未
  启动，下一步按确认配置只启动seed0。
- 记录验证结果的`a322419`已推送并由服务器fast-forward到clean同HEAD。seed0正式实验已在
  GPU2/tmux `mla_image_token_seed0_004500`启动，run ID为
  `image_token_adapter_b32_layer8_seed0_20260813_004500`。task0 epoch1正常完成：loss
  `0.61481267`、84 optimizer steps、skipped0、17.7秒；GPU显存约2.0GB，无错误信号。

## 2026-08-12：实现 loss、预处理与 Adapter 层位置分阶段诊断

- 按预定停止规则正式结束当前task-lane Adapter路线：不再扩展layer5/8/11、不做多层、不扩大
  bottleneck、不增加Adapter深度、不使用正式test调参。当前保留的validation基线为Adapter
  disabled、legacy loss、CLIP normalization、crop `(0.05,1.0)`；其seed0五项为
  `42.175807/48.421923/37.198819/58.301308/0.994957`。
- 已确认服务器不存在loss/preprocessing/layer诊断runner，GPU2/3/4已释放；已关闭三个完成后
  停留在shell的tmux `mla_loss_diag_s0_173322`、`mla_prep_diag_s0_182014`、
  `mla_layer_diag_s0_192723`。所有服务器日志、JSON与本地同步副本均保留，未删除实验数据，
  未启动新实验。
- 第三阶段单层位置诊断已在tmux `mla_layer_diag_s0_192723`启动，batch ID为
  `adapter_layer_position_seed0_20260812_192723`。固定legacy loss、CLIP normalization、
  crop `(0.05,1.0)`、seed0、完整8-task val-only、30 epochs/task、batch64、LR0.0125；
  independent Adapter为b64、LR4e-4、ReLU、scale0.1，GPU2/3/4分别运行zero-based layer
  `5/8/11`。基线为已完成的clip+crop0.05 disabled运行。
- 三组config均记录clean `001d8a0`，仅layer index不同；首两轮均84 steps、skipped0，每卡约
  1.94GB且仍空闲约22.1GB，无OOM、CUDA error、Traceback或NaN/Inf。不读取test、不保存
  checkpoint。输出位于服务器
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_adapter_layer_position_v0.3/adapter_layer_position_seed0_20260812_192723/`。
- 最终判定在原三项task6 mAP、final mAP、task6新类均值改善之外，增加Suffering AP不得低于
  disabled基线的硬性条件；若无单层同时满足，则结束task-lane Adapter路线，不做多层扩容。
- layer5/8/11均以240 epochs、13950 updates、launcher exit code0完成，日志无OOM、NaN或异常。
  相对clip+crop0.05 disabled基线，五项变化分别为：layer5
  `final mAP -0.093808 / average mAP +0.391947 / final cF1 +0.701436 / final oF1 +0.061258 /
  forgetting improvement +0.006156`；layer8为
  `+0.380562/+1.013492/+0.975789/+0.132606/+0.178909`；layer11为
  `-0.439175/+1.389888/+0.425703/-0.124769/+0.195441`。
- 四项硬条件没有任何层通过。layer5的task6新类均值/Suffering为`-0.525884/-0.528539`；
  layer8为`-1.296133/-2.105999`；layer11为`-8.770622/-14.799475`。layer8虽然aggregate
  最优，但task6总mAP`+0.540776`来自旧类均值`+0.816313`掩盖新类下降；layer11同样表现为
  旧类`+0.924071`掩盖新类`-8.770622`，证明层位置不能修复后期可塑性问题。
- 三组12个运行JSON、3个paired report及3份日志已同步到本地
  `./output/emotic_track_a_adapter_layer_diagnostics/adapter_layer_position_seed0_20260812_192723/`；
  服务器与本地18个文件SHA-256逐项一致，没有checkpoint。按预定规则停止task-lane Adapter
  多层与容量扩张，当前未启动新实验。
- 第二阶段2×2预处理诊断已在tmux `mla_prep_diag_s0_182014`启动，batch ID为
  `preprocessing_seed0_20260812_182014`。固定`legacy_full_zero`、seed0、EMOTIC train→val、
  完整8 tasks、30 epochs/task、batch64、LR0.0125、Adapter disabled、full image、AMP/TF32；
  GPU2/3/4/7分别对应`none+crop0.05`、`clip+crop0.05`、`none+crop0.50`、
  `clip+crop0.50`。不读取test、不保存checkpoint、不启动Adapter层实验。
- 四组启动config均记录clean `001d8a0`。首个epoch均84 steps、skipped0；每张卡新增约1.94GB，
  仍空闲约22.1GB，未发现OOM、CUDA error、Traceback或NaN/Inf。输出位于服务器
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_preprocessing_diagnostics_v0.3/preprocessing_seed0_20260812_182014/`，
  日志位于`./logs/emotic_track_a_adapter_diagnostics/`。
- 四组均以240 epochs、13950 updates、launcher exit code0完成。五项
  `final_mAP/average_mAP/final_cF1/final_oF1/forgetting`分别为：none+0.05
  `41.964051/48.323627/37.289303/58.586581/0.890804`；clip+0.05
  `42.175807/48.421923/37.198819/58.301308/0.994957`；none+0.50
  `40.645741/46.624393/37.102879/57.290124/0.971548`；clip+0.50
  `41.172109/47.777290/37.403789/57.218872/0.800238`。
- crop0.50在两种normalization下均使8个task mAP全部下降；末轮训练loss反而更低，说明训练
  视图更简单但泛化更差，因此淘汰。clip+crop0.05相对旧默认使task6/final mAP提升
  `0.134184/0.211756`、task6新类均值提升`0.484693`，按预先规则选为层位置基线；但其
  Sadness/Sensitivity/Suffering变化为`+7.019647/+0.362923/-5.928491`，后续必须单列
  Suffering，不能只凭aggregate mAP选层。
- 结果与四份日志已同步到本地
  `./output/emotic_track_a_preprocessing_diagnostics/preprocessing_seed0_20260812_182014/`；服务器与
  本地21个文件SHA-256逐项一致，没有checkpoint。当前未启动Adapter层位置实验。
- 第一阶段loss二选一已在tmux `mla_loss_diag_s0_173322`启动，batch ID为
  `training_loss_seed0_20260812_173322`。GPU2为`legacy_full_zero`，GPU3为`current_only`；
  两组均为clean `001d8a0`、seed0、EMOTIC train→val、完整8 tasks、30 epochs/task、batch64、
  LR0.0125、Adapter disabled、full image、none normalization、crop `(0.05,1.0)`、AMP/TF32。
- 启动前GPU2/3已有进程约占7.8/8.3GB，空闲15.8/16.1GB；本轮进程各占约1.9GB，进入稳定
  训练后仍空闲约14.1GB。两组task0前5个epoch均84 steps、skipped0，无OOM、CUDA error、
  Traceback或NaN/Inf。输出位于服务器
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_loss_diagnostics_v0.3/training_loss_seed0_20260812_173322/`，
  日志位于`./logs/emotic_track_a_adapter_diagnostics/`。
- 两组均完成240 epochs与13950 updates，launcher exit code 0，并自动生成
  `loss_diagnostics_summary.json`。legacy五项为
  `41.964051/48.323627/37.289303/58.586581/0.890804`；current-only为
  `41.318942/48.227313/36.413423/58.508179/0.795174`。current-only虽在task0–3 mAP分别
  微升`0.237138/0.392014/0.198054/0.079564`，但task4开始转负，task6/7下降
  `0.757291/0.645109`。
- task6新三类引入AP：legacy为Sadness `41.064792`、Sensitivity `5.960459`、Suffering
  `51.880423`；current-only为`40.507695/6.710906/38.328382`。均值从`32.968558`降至
  `28.515661`，主要失败点是Suffering `-13.552041`，因此下一阶段固定legacy loss。
- 新legacy运行与上一轮clean disabled运行的8-task mAP及五项summary差值全部为0；结果已连同
  两份日志同步到本地`./output/emotic_track_a_loss_diagnostics/training_loss_seed0_20260812_173322/`，
  11个文件经服务器/本地SHA-256逐项校验完全一致，没有checkpoint。
- 从clean `5b2f791` 创建本地分支 `exp/emotic-adapter-position-diagnostics`；服务器仍停留在
  `exp/emotic-multilane-transformer-adapter`，本轮代码尚未提交推送或运行实验。
- runner新增 `--training-loss-mode legacy_full_zero|current_only`。默认legacy保持历史复现；
  current-only直接在当前task logits/targets上计算BCE。测试将验证有效logit梯度相对legacy
  放大 `26/current_classes`，同时config记录Adam会弱化常数梯度缩放，避免预设结果。
- runner新增 `--input-normalization none|clip` 和 `--train-crop-scale MIN MAX`；默认仍为none和
  `(0.05,1.0)`。CLIP选项使用OpenAI mean/std，normalization与crop可独立组合并写入config。
- 新增统一seed0/8-task/val-only诊断worker，支持disabled或task-lane；所有入口要求clean Git，
  不构造test。新增loss两组launcher、预处理2×2 launcher、以及independent Adapter零基索引
  layer `5/8/11` launcher；后两阶段强制显式传入上一阶段选中的配置，防止混杂。
- paired validation分析器扩展为严格核对loss、input mode、normalization与crop scale，支持
  显式 `independent/copy_previous` candidate，并把输出候选字段改为对应初始化模式。
- 新增通用多运行validation diagnostics汇总器及测试，用于disabled loss/预处理阶段；输出每组
  8-task mAP/cF1/oF1、五项summary和task6三类引入/final AP，不擅自按单一指标自动选优。
- GPU smoke新增 `--adapter-layer-indices`，使同一个真实CLIP forward/backward入口可验证零基
  layer `5/8/11` 的Adapter零初始化、梯度、冻结参数、参数量与路由，不必启动训练。
- 计划顺序固定：disabled legacy/current-only完整validation选loss；选中loss下跑none/clip ×
  crop0.05/0.50；选中预处理下再跑layer5/8/11 independent Adapter。只有中层通过task6、
  task7 final与task6新类平均AP三项条件，才考虑小范围多层；当前未启动任何组。
- 诊断实现已以 `5766860` 提交并推送；服务器主工作树安全切到同一分支和提交。Automatic
  Upload遗留的4个同内容文件已先备份到
  `/mnt/haoyuan/workspace/git-sync-backup-adapter-position-diagnostics-final-20260812`，再恢复旧分支
  clean后通过Git切换；test-only worktree原有改动保持不动。
- 服务器完整Track-A测试20/20通过。GPU2/3/4并行真实CLIP batch2 smoke分别验证zero-based
  layer `5/8/11`，三组均为 `788314` 个可训练参数，初始logits最大差均为
  `6.103515625e-05`，forward/backward、Adapter梯度、视觉塔冻结和concat推理均通过。本轮没有
  读取EMOTIC、没有写checkpoint，也没有启动loss、预处理或层位置实验。

## 2026-08-11：启动 seed0 完整8-task warm-start validation

- 在服务器主工作树clean `58886f1` 上启动唯一候选：seed0、EMOTIC train→val、完整8 tasks、
  30 epochs/task、batch64、base LR0.0125、Adapter LR4e-4、b64、layer11、ReLU、scale0.1、
  `copy_previous`、隔离初始化RNG、AMP/TF32；不构造或读取test split。
- run ID为
  `task_lane_adapter_full_val_seed0_b64_lr0.0004_copy_previous_20260811_174404`，tmux为
  `mla_warm_val_s0_174404`，使用GPU1。输出位于服务器
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_task_lane_adapter_warmstart_val_v0.2/`，
  日志位于 `./logs/emotic_track_a_adapter_warmstart_val/`。
- 启动核验已进入task0并完成至少3个epoch；每epoch 84 updates、skipped0，暂未发现OOM、NaN、
  inf或traceback。等待8 tasks完成后只分析validation曲线，重点比较task6的Sadness、
  Sensitivity、Suffering；不根据正式test调参。
- 为形成同代码、同seed、同随机轨迹的配对对照，在GPU2启动 Adapter disabled 的完整8-task
  val-only运行 `multi_lane_disabled_full_val_seed0_paired_clean_20260811_174847`，tmux为
  `mla_disabled_val_s0_174847`。首次对照因Automatic Upload使config记录dirty而在task0早期
  主动终止并保留原目录；clean重启版本config记录 `dirty=false`，已完成至少3个epoch且无错误。
- warm-start与clean disabled均完成240 epochs/8 tasks并输出completion marker。逐task val mAP
  差值为 `+2.041904/+2.367560/+1.808337/+1.307971/+0.890832/+0.539336/-0.334822/-0.448594`，
  明确在task6/7转负；final cF1虽提高 `+0.482067`，但final oF1下降 `-0.770218`。
- warm-start相对disabled的average mAP提高 `+1.021565`、forgetting改善 `0.079821`，但final
  mAP下降 `0.448594`。task6新三类引入时平均AP下降 `6.165031`：Sadness `-8.788894`、
  Sensitivity `+0.997110`、Suffering `-10.703310`；final三类平均差进一步为 `-6.248597`。
- 新增 `multi_lane/track_a/compare_validation.py`，严格检查同commit/seed/protocol/val-only与
  clean状态，自动生成8-task曲线、task6逐类AP及停止判定；结果写入本地
  `./output/emotic_track_a_adapter_warmstart_val/paired_validation_comparison.json`。按预先规则
  三项继续条件全部失败，结论为停止task-lane Adapter容量扩张，不再增加bottleneck或层数。
- 配对分析脚本、3项新测试和上下文以 `3d7c5aa` 提交推送并在服务器fast-forward同步；原10项
  Track-A回归测试加3项分析测试共13/13通过，未启动新实验。
- 进一步诊断显示warm-start的当前任务训练BCE在8个task均低于disabled，但新类平均AP差值从
  task3开始转负：task0–7依次为 `+2.041904/+2.073189/+0.601783/-0.703644` 和
  `-0.832849/-1.669440/-6.165031/-1.103683`。总mAP前期的正增益主要由已学旧lane保留，
  而非新task获取。
- task6 train view仅627样本、10 updates/epoch、总计300 updates；Sadness/Sensitivity/
  Suffering训练正例为260/316/188，seen-scope val正例仅113/110/102。最终checkpoint中Adapter
  参数范数从task0 `12.3918`累积到task6 `17.8840`；task6与task5余弦相似度 `0.9841`、参数
  距离 `3.1801`，是最强的相邻继承之一，说明低更新预算无法消除task5的非零残差偏置。
- 原MULTI-LANE已复制selectors/prompts，Adapter再次完整warm-start造成重复继承；同时较低BCE
  未转化为AP排序提升，说明优化更贴合训练概率而非稀疏新类排序。现状属于结构偏置与可塑性
  不足，不是随机轨迹、容量太小或训练崩溃，因此继续堆容量缺乏依据。

## 2026-08-11：实现 Adapter RNG 隔离与跨任务 warm-start

- 当前结构明确为“每任务独立 Adapter”，不是所有任务共享一个：8个 Adapter 预分配，训练
  task t 时只解冻第t个，推理按lane id路由。上一版本每个task独立随机初始化且不复制。
- 按用户确认的计划增加 `adapter_task_initialization=independent|copy_previous`；默认
  `independent` 保留上一轮复现。`copy_previous` 在task>0激活时把上一task Adapter完整复制
  到当前task，然后只训练当前副本，旧task仍冻结。
- Adapter Bank 初始化被包在 `torch.random.fork_rng(devices=[])` 中；Adapter仍获得确定性的
  seed相关初始化，但构造结束后全局torch RNG恢复到与disabled模型相同的状态，避免改变
  DataLoader shuffle和随机增强序列。
- runner/config/smoke新增 `--adapter-task-init`；task0脚本默认保持independent。新增
  `scripts/emotic/run_multilane_track_a_adapter_full_val.sh`，用于seed0完整8-task、val-only、
  b64/lr4e-4 warm-start验证，不构造test dataset。
- 单元测试新增disabled/adapter构造后RNG state完全一致，以及warm-start参数逐tensor复制、
  旧task冻结和当前task解冻检查。本地py_compile、bash -n和git diff --check均已通过；
  实现以 `313618c` 提交并推送，服务器主工作树fast-forward到同一提交，test-only未触碰。
- 服务器完整单元测试10/10通过；GPU1真实CLIP `copy_previous` Adapter smoke通过，可训练参数
  `788314`，零初始化Adapter与disabled logits最大差 `9.1552734375e-05`，在既定AMP容差
  `1e-4` 内。smoke仅执行batch2 forward/backward，未加载EMOTIC、未生成checkpoint、未启动
  validation或正式训练。

## 2026-08-11：启动 Task-lane Adapter task0 validation screen

- 用户确认 Automatic Upload 已关闭，并确认可以启动 task0 validation screen。启动前服务器
  主工作树干净，local/origin/server 均为
  `exp/emotic-multilane-transformer-adapter@6e8b15d`；test-only worktree 未触碰。
- 完整配置：EMOTIC full image、seed0、task0/5 classes、train→val、30 epochs、batch64、
  eval batch64、Adam base LR0.0125、weight decay0、temperature1、每任务 cosine、AMP/TF32、
  threshold0.5、layer11、ReLU、scale0.1；不构造 test dataset。
- batch ID：`task_lane_adapter_task0_seed0_20260811_153033`。b32/lr1e-4、b32/lr4e-4、
  b64/lr1e-4、b64/lr4e-4 分别运行在 GPU1/2/3/4，对应 tmux：
  `mla_t0_b32_lr1e4_153033`、`mla_t0_b32_lr4e4_153033`、
  `mla_t0_b64_lr1e4_153033`、`mla_t0_b64_lr4e4_153033`。
- 初始检查四组均约进入 epoch3/30，每 epoch 84 optimizer updates、skipped 0，无 OOM、NaN
  或 traceback。输出位于服务器
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_task_lane_adapter_screen_v0.1/`，日志位于
  `./logs/emotic_track_a_adapter/`。本地上下文改动待实验完成、补齐结果后再确认提交。
- 四组均以 exit code0 完成 30 epochs、2520 optimizer updates、skipped 0。b32/lr1e-4、
  b32/lr4e-4、b64/lr1e-4、b64/lr4e-4 的 seed0 task0 val mAP 分别为
  `56.792729/58.974777/57.720757/59.697275`；相对严格复现 seed0 `57.339154` 的增益分别为
  `-0.546425/+1.635623/+0.381603/+2.358121`，只晋级 b64/lr4e-4。
- b64/lr4e-4 的 task0 seed1/2 确认于 15:53 启动，run ID 为
  `task_lane_adapter_task0_confirm_b64_lr4e4_20260811_155343_seed1/seed2`，tmux 为
  `mla_t0_confirm_s1_155343` / `mla_t0_confirm_s2_155343`，分别使用 GPU1/2。复用已有 seed0，
  晋级规则为三种子平均增益≥+0.5、至少2/3 seeds提升、任一seed降幅不超过1.0；仍不读取test。
- 老师随后明确不需要额外多 seed 确认。停止信号到达前 seed1/2 已正常完成，val mAP 为
  `59.329355/56.178599`，相对各自严格复现基线 `56.932921/54.973777` 仍分别提升
  `+2.396434/+1.204822`；产物保留，但不再作为必须前置步骤。
- 按用户要求新增 b128/lr4e-4 seed0 task0 val screen：run ID
  `task_lane_adapter_task0_seed0_b128_lr4e4_20260811_155954`，tmux
  `mla_t0_b128_lr4e4_155954`，GPU3。每任务 Adapter 参数 `197504`、当前总可训练参数
  `886682`。最终 val mAP `56.824802`，比 b64/lr4e-4 的 `59.697275` 低 `2.872474`，因此
  淘汰 b128，正式配置确定为 b64/lr4e-4。
- 正式 run ID：`multi_lane_task_lane_adapter_b64_lr4e4_seed012_20260811_160927`。seed0/1/2
  分别在 GPU1/2/3、tmux `mla_adapter_formal_s0_160927`、
  `mla_adapter_formal_s1_160927`、`mla_adapter_formal_s2_160927` 启动。完整配置为 8 tasks、
  30 epochs/task、batch64、Adam base LR0.0125、Adapter LR4e-4、b64/layer11/ReLU/scale0.1、
  cosine per task、AMP/TF32、test reporting、threshold0.5；运行提交 clean `6e8b15d`。
- 正式输出位于服务器
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_task_lane_adapter_formal_v0.1/multi_lane_task_lane_adapter_b64_lr4e4_seed012_20260811_160927/`，日志位于
  `./logs/emotic_track_a_adapter_formal/multi_lane_task_lane_adapter_b64_lr4e4_seed012_20260811_160927/`。
  启动检查三组均完成模型构建并进入 task0，GPU 显存约1.9GB，Git仍为clean。
- 正式三组均以 completion marker 和 tmux exit code0 完成；每 seed 240 epochs、8 tasks、
  skipped0，config 均为 test reporting、b64/lr4e-4、Git clean `6e8b15d`。
- 聚合五项 mean±sample std：final mAP `31.128461±0.082307`、final cF1
  `31.994054±0.322333`、final oF1 `48.878881±0.080051`、average mAP
  `38.599579±0.360451`、forgetting `4.869595±0.112483`。相对无 Adapter 基线均值变化为
  `-0.171025/+0.182944/-0.230322/+0.601003/+0.081138`。
- 使用显式白名单打包 formal summary、每 seed 四个 JSON、三份日志和 SHA manifest，共17个
  普通文件，确认无 checkpoint。服务器压缩包大小61813 bytes，SHA-256
  `16e0a9fcf9dc7d66dbf8ac5ba0a681539a400fdcf0f53916bd122071818946e1`；已通过 SSH key 下载到
  本地 `./output/emotic_track_a_adapter/<run_id>/`，校验一致并解压到 `synced_files/`。
- 逐 task 对齐发现 Adapter 的 seen-class test mAP 在 task0–5 分别提升
  `+1.665288/+1.280988/+0.912148/+0.433352/+0.510573/+0.410443`，但 task6/7 变为
  `-0.233741/-0.171025`。task6 新类平均 AP 下降 `4.514579`，Sadness/Suffering 分别下降
  `6.289815/7.842116`；到 final 仍保持类似差值，说明是 task6 获取不足而非后续遗忘。
- task6 train view 仅627样本、10 updates/epoch、总计300 updates；其 Adapter up-weight norm
  `2.494252` 为8个 task最低。全部 task 的最终 BCE 均低于基线，但 task3/5/6/7 val mAP
  更差，支持低数据任务欠适应/目标错配诊断。参数全部 finite，无爆炸或未训练迹象。
- 发现严格控制缺陷：Adapter Bank 的 down projection 随机初始化会在 DataLoader 前消耗
  全局 torch RNG，使相同 seed 的数据 shuffle/augmentation 不再与 disabled 基线相同，
  不同 bottleneck 也不完全配对。下一轮必须先隔离初始化 RNG，并优先测试上一 task Adapter
  warm-start；不再根据已观察的正式 test 反复调参。

## 2026-08-11：开始 Task-lane Transformer Adapter 阶段 0

- 用户确认按分析方案开始修改；从严格复现分支 `exp/emotic-multilane-track-a-repro` 的
  `ce7d9a0` 创建本地分支 `exp/emotic-multilane-transformer-adapter`。服务器尚未切换，
  当前改动尚未 commit/push。
- 新增 `multi_lane/track_a/adapter.py`：实现 task-specific、layer-specific bottleneck
  Adapter bank；down 使用 Xavier 初始化，up 权重/偏置全零，按 lane id 路由，激活新任务
  时只解冻当前 task Adapter，不复制或覆盖旧任务参数。
- `multi_lane/track_a/model.py` 在 lane block 冻结 MLP 旁路接入 Adapter；默认
  `adapter_mode=disabled`，因此原模型不会创建 Adapter 或额外消耗初始化随机数。新增运行时
  开关及基础/Adapter 参数分组接口。
- `multi_lane/track_a/runner.py` 增加独立 Adapter LR、bottleneck/layer/scale/activation、
  `max_tasks` 和 `reporting_split`；默认仍是 disabled、8 tasks、test。val screen 模式不创建
  test dataset；单 task summary 的 forgetting 明确定义为 0。
- 新增 `scripts/emotic/run_multilane_track_a_adapter_task0.sh`，固定 task0、val-only、
  layer11、ReLU、scale0.1，并允许通过环境变量筛选 bottleneck 与 Adapter LR；脚本尚未运行。
- 单元测试扩展为覆盖零初始化基线等价、运行时旁路、lane 路由、任务冻结、无 Adapter 复制、
  参数计数和单任务 forgetting。
- GPU smoke 新增显式 `--adapter-mode task_lane` 路径，检查真实 CLIP 上零初始化 logits
  等价、Adapter 梯度、冻结视觉塔和当前任务参数量；默认 disabled 路径仍执行原基线检查。
- 本机系统 Python 3.9 已通过 `py_compile`，新 shell 入口通过 `bash -n`，`git diff --check`
  通过；本机缺少 PyTorch，张量级单元测试与 GPU smoke 等待提交推送后在服务器执行。
- 阶段 0 主实现以 `531f3f3` 提交并推送；服务器主工作树检查为空后通过 `fetch` 和新建跟踪
  分支同步到同一提交。test-only worktree 的历史修改和未跟踪文件保持原样。
- 服务器 CPU 单元测试 8/8 通过；原基线 GPU1 smoke 通过，可训练参数仍严格为 `689178`。
- 首次 Adapter GPU smoke 的逐 bit logits 检查失败。诊断确认 Adapter delta、up weight 和
  up bias 的非零元素均为 0；重复 forward 的 AMP 最大差为 `6.1035e-5`，FP32 最大差为
  `1.4901e-8`，属于 GPU 重复计算数值差，而非 Adapter 非零输出。GPU smoke 因此改为直接
  检查 Adapter residual 严格为零，并对两次 AMP logits 使用 `atol/rtol=1e-4`；CPU 单测的
  逐 bit 等价检查保持不变。
- AMP smoke 修正以 `fc32af7` 提交推送并同步。最终提交上服务器 8/8 单元测试再次通过；
  GPU1 Adapter smoke 通过，可训练参数 `788314`，其中新增当前任务 Adapter `99136`，
  零初始化 AMP logits 最大差 `3.0518e-5`。全程未读取 EMOTIC、未生成 checkpoint、未启动
  task0 或正式训练。

## 2026-08-11：开始在当前仓库移植 MULTI-LANE Track-A 严格复现

- 用户确认在当前 `multi-lane-main` 中复现注册的 EMOTIC B5-C3 三种子结果，随后从该
  结果继续修改，而不是切换到 DDP 仓库开发。
- 从 `fix/independent-git-worktrees@1b1dcd2` 创建本地分支
  `exp/emotic-multilane-track-a-repro`；服务器分支尚未切换。
- 对照确认旧 `clip_vit_b16_patch` 与目标协议存在权重来源、768/512 维分类头、
  val+test/test、0.8/0.5 阈值、batch 256/64、AMP 和三种子口径等差异。
- 新增 `multi_lane/track_a/`：固定 OpenAI CLIP checkpoint 加载、目标 MULTI-LANE
  模型、严格训练/评估 runner、GPU smoke 和三种子汇总器。
- 新增 `scripts/emotic/` worker、直接 launcher 和 tmux launcher；旧入口保持不变。
- 新增单元测试，覆盖 task-slice 复制、concat inference、冻结视觉塔、固定阈值指标和
  逐类 forgetting。本地系统 Python 缺少 PyTorch/NumPy，已完成 AST/compile 与 shell
  语法检查，完整测试待服务器执行。
- 首次服务器单元测试中 3 个模型/forgetting 测试通过；AP 测试因旧公式的 `1e-8`
  epsilon 返回 `99.99999925` 而非数学上的 100，已将断言调整为 5 位小数容差。
- 容差修正后服务器 4/4 单元测试通过。
- 当前仓库 checkpoint loader 与目标 benchmark loader 的 152 个 CLIP visual state
  tensor 完全相同，最大权重误差和同输入输出误差均为 `0.0`，输出为 512 维。
- GPU0 forward/backward smoke 通过，可训练参数为 `689178`，冻结视觉塔没有梯度。
- 本地、远端和服务器同步后，以 `8cff911` 启动正式三种子训练：run ID
  `multi_lane_main_track_a_seed012_20260811_132448`，tmux
  `emotic_multilane_track_a_seed012`，seed 0/1/2 对应 GPU 0/1/2。
- task 0 三个 seed 的 mAP/cF1/oF1 与注册实验逐项完全相同；停止持续轮询，让 tmux 后台
  独立完成。最后一次快照位于 task 1 epoch 14–17/30，错误、NaN、OOM、skip 计数均为 0。
- 三种子正式实验已完成并输出 completion marker。最终 final mAP/cF1/oF1/average
  mAP/forgetting 为 `31.2994855/31.8111103/49.1092038/37.9985757/4.7884572`，所有
  mean/std 与原注册实验完全一致。
- 在服务器生成 `multi_lane_main_track_a_seed012_20260811_132448_download.tar.gz`，包含
  13 个 JSON 和 4 个日志、共 17 个文件，明确无 `checkpoints/`；大小约 80K，SHA-256
  `d3a2f23080da5ff6bd5d0fde99c6ebb9eae1916db31b1e09e9ebb6ed5fb15dcc`。
- 压缩包已通过 SSH 下载到本地项目 `./output/emotic_track_a/<run_id>/`，本地校验一致并
  解压到 `synced_files/`，可直接进行后续分析。

## 当前 Git 状态

权威 Git 仓库位置：

```text
/mnt/haoyuan/workspace/multi-lane-main
```

当前工作分支：

```text
feature/clip-taskCLS-posneg-text-head
```

当前服务器本地提交：

```text
Add CLIP DDP prompt head
```

状态说明：

- 该提交只存在于服务器本地分支，尚未 push 到远端。
- `train_c100.sh` 仍有一个未提交的末尾换行变化，未纳入 DDP 提交。

干净起点：

```text
52cf6b1 Add CLIP task CLS text head
```

该提交同时对应：

```text
origin/feature/clip-taskCLS-text-head
origin/feature/clip-taskCLS-text-siglip-scale
feature/clip-taskCLS-text-head
feature/clip-taskCLS-text-siglip-scale
```

当前 DDP 半成品历史：

```text
stash@{0}: On clip-taskCLS-posneg-text-head: wip clip_ddp draft before clean restart
stash@{1}: On clip-taskCLS-text-siglip-scale: wip siglip scale calibration experiment
stash@{2}: On clip-task-text-head: wip clip_patch_text experiment
```

## 本轮已完成修改

从干净分支重新实现 DDP v1 / PCD 结构，未直接应用 `stash@{0}`。

2026-06-22 已按用户要求在服务器上创建本地提交 `Add CLIP DDP prompt head`，未同步到远端。

2026-06-22 开始下一阶段修改：

- 新增 DDP eval diagnostics：评估时打印并保存 predicted positives、micro precision/recall/F1、prob/logit 分布和阈值 sweep。
- 新增 eval-only checkpoint 复评估入口：`--eval --eval_checkpoint <path>`，也兼容 `--eval_dir` 或 `output_dir/checkpoints.pth`。
- 新增 CLI 参数：`--ddp_diagnostics`、`--ddp_diagnostic_thresholds`、`--eval_checkpoint`。
- 当前这批下一阶段修改尚未提交。

业务代码改动：

- `multi_lane/clip_vit.py`
  - 新增 `clip_ddp` 独立 forward 分支。
  - 新增 class-specific positive/negative text prompts。
  - 新增 class-specific positive/negative visual prompts。
  - 新增 late-layer DDP prompt attention 注入。
  - 新增 token-wise similarity aggregation，支持 `mean`、`max`、`cls`。
  - 新增 PCD temperature 计算。
  - DDP final logit 使用 `CLIP logit_scale * (s_pos - s_neg) / tau`，避免纯 cosine margin 在固定阈值 F1 下不可达。
  - DDP 模式跳过 MULTI-LANE selectors/task CLS 分类路径。
- `multi_lane/engine.py`
  - DDP 训练 loss 只在当前 task classes 上计算。
  - DDP 评估 loss 与 mAP 使用已见类别 clean logits/targets。
  - DDP loss 不再额外使用项目通用 `args.temperature`，温度只由 DDP 内部训练 `tau=1` / 评估 PCD 控制。
- `multi_lane/utils.py`
  - DDP 模式只训练 `ddp_text_prompts` 和 `ddp_visual_prompts`。
  - DDP optimizer 参数组关闭 weight decay，降低旧类 prompt 漂移风险。
- `multi_lane/configs/*.py`
  - 增加 `head_mode=clip_ddp`。
  - 增加 DDP/PCD CLI 参数。

上下文文档：

- 重建 `AGENTS.md`。
- 重建 `PROJECT_CONTEXT.md`、`WORK_LOG.md`、`TODO_NEXT.md`。

## 已运行验证

本地已运行：

```text
python3 -m py_compile main.py multi_lane/*.py multi_lane/configs/*.py multi_lane/continual_datasets/*.py
```

结果：通过。

服务器 `multilane` 环境已运行：

```text
git diff --check
python -m py_compile main.py multi_lane/*.py multi_lane/configs/*.py multi_lane/continual_datasets/*.py
```

结果：通过。

服务器配置解析检查：

```text
REMOTE_PARSER clip_ddp True 3.0 0.7
```

服务器参数冻结检查：

```text
TRAINABLE ['ddp_text_prompts', 'ddp_visual_prompts']
PROMPTS (8, 2, 16, 512) (8, 2, 16, 768)
MASK_T0 [0, 1, 2]
OPT_GROUPS 1 0.0 327680
MASK_T1 1 [3, 4]
```

服务器 dummy forward/backward smoke：

```text
TRAIN_LOGITS (1, 4)
TRAIN_DEBUG ... 'class_ids': (2,), 'tau': 1.0, 'final_logits': (1, 4)
TRAIN_ACTIVE_GRAD [0, 1]
EVAL_LOGITS (1, 4)
EVAL_DEBUG ... 'class_ids': (4,), 'tau': 3.0, 'final_logits': (1, 4)
MASK_T1 [2, 3]
```

## 风险点

- `clip_ddp` 已完成 dummy forward/backward smoke，但新增 logit scale 修正后需要重新做一次服务器静态检查和 VOC smoke。
- 旧类 prompt 冻结逻辑已通过 dummy 梯度检查确认，正式训练前仍建议在首个真实 batch 再打印一次 learnable/gradient 状态。
- DDP binary softmax 当前用 `CLIP logit_scale * (s_pos - s_neg) / tau` 形式交给 `BCEWithLogitsLoss`；该尺度修正用于让 PCD 后的 score 与项目固定阈值 F1 兼容。
- EMOTIC 的 `tau_max/gamma` 没有论文指定值，当前只是采用 COCO 风格默认。

## VOC DDP smoke 分析

2026-06-22 的 `voc_clip_ddp_smoke` 结果：

```text
task0 mAP 96.1067, oF1 0.0, cF1 0.0
task1 mAP 71.9124, oF1 0.0, cF1 0.0
task2 mAP 64.1040, oF1 0.0, cF1 0.0
task3 mAP 51.0589, oF1 0.0, cF1 0.0
task4 mAP 50.4372, amAP 66.7238, oF1 0.0, cF1 0.0
```

明细报告显示每个 task 的 `predicted_positive` 总数均为 0。原因是 F1 使用项目固定规则 `sigmoid(logits) > 0.8`，而原实现 DDP logit 为纯 cosine margin `(s_pos - s_neg) / tau`；随着 PCD `tau` 增大，阈值所需 margin 不可达。已修正为带 CLIP `logit_scale` 的 DDP logit，需要重新运行 VOC smoke 验证。

2026-06-22 重新运行 `voc_clip_ddp_smoke_scale`，使用 `CLIP logit_scale * (s_pos - s_neg) / tau`：

```text
task0 mAP 98.7263, amAP 98.7263, oF1 93.9921, cF1 93.7758, loss 0.0862
task1 mAP 90.7199, amAP 94.7231, oF1 80.1021, cF1 78.4673, loss 0.2587
task2 mAP 80.4492, amAP 89.9651, oF1 69.1805, cF1 69.8794, loss 0.3413
task3 mAP 74.8414, amAP 86.1842, oF1 67.4487, cF1 65.8933, loss 0.3784
task4 mAP 71.5174, amAP 83.2508, oF1 64.0643, cF1 62.1179, loss 0.3756
```

该结果确认 scale 修正有效：最终 task 的 predicted positives 总数为 7175，20 个 seen classes 全部有正预测。当前只是 1 epoch VOC B4-C4 smoke，不能直接对齐论文 VOC B4-C2/B5-C3/B0-C4/B10-C2 协议；但相对旧 smoke，final mAP 从 50.44 提升到 71.52，OF1/CF1 从 0 恢复到 64.06/62.12。

## VOC 论文协议实验

2026-06-22 已为严格对齐 VOC B0-C4 修正 `multi_lane/datasets.py` 的 split 逻辑：

- `base_classes=0,num_tasks=5` 现在切分为 `[0-3],[4-7],[8-11],[12-15],[16-19]`。
- `base_classes=10,num_tasks=6` 保持 B10-C2：`[0-9],[10-11],[12-13],[14-15],[16-17],[18-19]`。

已启动 tmux：

```text
voc_b0c4_ddp_gpu1
  GPU: 1
  config: VOC B0-C4, epochs=20, batch_size=16, tau_max=7.0, gamma=0.2
  log: ./logs/voc_ddp_b0c4_20ep_tau7_g02.log
  output: ./output/voc_ddp_b0c4_20ep_tau7_g02

voc_b10c2_ddp_gpu0
  GPU: 0
  config: VOC B10-C2, epochs=20, tau_max=7.0, gamma=0.2
  initial batch_size=16/chunk=2 and batch_size=16/chunk=1 both OOM on GPU0 because other processes already occupied memory
  current retry: batch_size=8, ddp_class_chunk_size=1
  log: ./logs/voc_ddp_b10c2_20ep_tau7_g02_bs8_chunk1.log
  output: ./output/voc_ddp_b10c2_20ep_tau7_g02_bs8_chunk1
```

用户明确要求：如果显存 OOM 退出，就等待，不要动别人服务器上正在跑的实验。

### 2026-06-22 结果分析

本地已同步 `voc_ddp_b0c4_20ep_tau7_g02` 完整结果：

```text
task0 mAP 99.2469, amAP 99.2469, oF1 95.3933, cF1 95.2475, loss 0.0536
task1 mAP 90.0728, amAP 94.6598, oF1 52.7571, cF1 49.3263, loss 0.3966
task2 mAP 82.8824, amAP 90.7340, oF1 33.8562, cF1 31.9064, loss 0.4603
task3 mAP 79.5050, amAP 87.9267, oF1 23.5792, cF1 23.1313, loss 0.4751
task4 mAP 76.9800, amAP 85.7374, oF1 21.5977, cF1 22.8244, loss 0.4872
```

关键症状：

- final mAP 仍有 76.98，说明排序信号没有完全坏掉。
- final F1 崩塌来自 recall 极低：20 类总 support 为 7632，只预测 943 个正样本，TP 926、FP 17、FN 6706。
- final precision 约 0.982，recall 约 0.121，说明 PCD/阈值过强，模型过度保守。
- 对比 1 epoch `voc_clip_ddp_smoke_scale`：final precision/recall 约 0.661/0.621；本次 VOC B0-C4 使用 `tau_max=7,gamma=0.2` 后 precision/recall 变为约 0.982/0.121。

当前判断：

- `tau_max=7,gamma=0.2` 来自论文附录 VOC B4-C2 的超参分析，不应直接假定适合 VOC B0-C4/B10-C2。
- 当前实现中的 PCD 对 VOC B0-C4 明显抑制过强，是 final CF1/OF1 远低于论文值的第一嫌疑。
- B10-C2 本地同步日志尚未出现最终 `Average performances` 或 detail JSON；当前只能确认其训练阶段 mAP/oF1 较高但 cF1 偏低，不能作为完整最终结果分析。

### 2026-06-22 DDP 诊断实验

本地已同步三组 VOC B0-C4 诊断结果：

```text
voc_ddp_b0c4_diag_tau3_g07_3ep
voc_ddp_b0c4_diag_eval_tau3_g07
voc_ddp_b0c4_diag_eval_pcd_off
```

关键结果：

```text
3ep tau3/gamma0.7 train final: mAP 76.1613, amAP 85.3464, oF1 64.2071, cF1 62.1797, loss 0.3767
eval tau3/gamma0.7 final:     mAP 76.1613, amAP 85.3464, oF1 64.2071, cF1 62.1797, loss 0.3767
eval PCD off final:           mAP 76.1609, amAP 85.3464, oF1 55.9951, cF1 59.0601, loss 0.4391
```

诊断结论：

- `train_tau3` 与 `eval_tau3` 每个 task 指标一致，说明 `--eval --eval_checkpoint` 路径可复现训练末尾评估。
- `tau_max=3,gamma=0.7` 不会出现 tau7/gamma0.2 的 recall 崩塌；final predicted positives/support 为 6544/7632，micro precision/recall/F1 为 0.695/0.596/0.642。
- `pcd_off` 的 final predicted positives/support 为 15170/7632，micro precision/recall/F1 为 0.421/0.837/0.560；关闭 PCD recall 更高，但误报太多，F1 反而低。
- mAP 在 tau3 与 PCD off 下基本一致，因为 PCD 是正尺度变换，主要影响固定阈值下的 F1，而不是排序。
- 当前 `tau_max=3,gamma=0.7` 是比 `pcd_off` 和 `tau_max=7,gamma=0.2` 更好的默认候选。

### 2026-06-23 PCD sweep 复评估

基于同一个 checkpoint：

```text
./output/voc_ddp_b0c4_diag_tau3_g07_3ep/checkpoints.pth
```

已完成三组新增复评估：

```text
tau2/gamma0.7 final: mAP 76.1613, amAP 85.3464, oF1 62.9751, cF1 63.1456, loss 0.3584
tau5/gamma0.5 final: mAP 76.1613, amAP 85.3464, oF1 46.4039, cF1 45.9509, loss 0.4374
tau7/gamma0.2 final: mAP 76.1613, amAP 85.3464, oF1 20.3382, cF1 23.7697, loss 0.4850
```

与已有结果合并比较：

```text
pcd_off:       OF1 55.9951, CF1 59.0601, pred/support 15170/7632, P/R/F1 0.421/0.837/0.560
tau2/gamma0.7: OF1 62.9751, CF1 63.1456, pred/support 10102/7632, P/R/F1 0.553/0.732/0.630
tau3/gamma0.7: OF1 64.2071, CF1 62.1797, pred/support 6544/7632,  P/R/F1 0.695/0.596/0.642
tau5/gamma0.5: OF1 46.4039, CF1 45.9509, pred/support 2643/7632,  P/R/F1 0.902/0.312/0.464
tau7/gamma0.2: OF1 20.3382, CF1 23.7697, pred/support 884/7632,   P/R/F1 0.980/0.113/0.203
```

结论：

- tau7/gamma0.2 明确过强，复现 recall collapse；该配置不适合作为 VOC B0-C4 默认。
- tau5/gamma0.5 也偏保守，precision 高但 recall 明显不足。
- tau2/gamma0.7 与 tau3/gamma0.7 接近：tau2 提高 recall 和 CF1，tau3 提高 precision、micro F1 和 OF1。
- 若按论文同时看 OF1/CF1，tau3/gamma0.7 当前更均衡；tau2/gamma0.7 可作为 macro-F1 候选保留。
- 下一步不应继续调更强 PCD，应进入 aggregation 对照，优先用 tau3/gamma0.7，同时可保留 tau2/gamma0.7 做备选复核。

### 2026-06-23 aggregation 对照

本地已同步 VOC B0-C4 3 epoch aggregation 对照，固定 `tau_max=3.0,gamma=0.7`：

```text
mean final: mAP 76.1613, amAP 85.3464, oF1 64.2071, cF1 62.1797, loss 0.3767
max final:  mAP 71.6560, amAP 81.9845, oF1 59.6344, cF1 59.1139, loss 0.3544
cls final:  mAP 77.7732, amAP 86.6709, oF1 64.0544, cF1 63.8777, loss 0.3535
```

诊断对比：

```text
mean: pred/support 6544/7632, P/R/F1 0.695/0.596/0.642
max:  pred/support 6920/7632, P/R/F1 0.627/0.569/0.596
cls:  pred/support 9569/7632, P/R/F1 0.576/0.722/0.641
```

类别层面：

- `cls` 明显改善了部分 mean 下偏保守的局部/物体类：diningtable F1 0.270 -> 0.529，pottedplant 0.329 -> 0.552，motorbike 0.645 -> 0.853，bus 0.583 -> 0.775，chair 0.372 -> 0.441。
- `cls` 也带来一些误报：sheep 0.521 -> 0.291，bicycle 0.615 -> 0.445，bird 0.671 -> 0.466，train 0.690 -> 0.590。
- `max` 没有达到“局部 token 最大值更好”的预期，final mAP、OF1、CF1 均低于 mean/cls，暂停作为主路线。

当前判断：

- `cls` 是当前 aggregation 的最好候选，mAP 和 CF1 均优于 mean，OF1 与 mean 基本持平。
- `cls` 的分数分布更偏召回，后续建议在 `cls` checkpoint 上复评估 tau2/tau3/tau5，确认是否能通过 PCD 强度把 precision/recall 再平衡。
- 如果 `cls + tau3` 或 `cls + tau5` 复评估稳定优于 mean，再用该配置跑 20 epoch B0-C4。

### 2026-06-23 cls PCD sweep 复评估

基于同一个 checkpoint：

```text
./output/voc_ddp_b0c4_diag_tau3_g07_cls_3ep/checkpoints.pth
```

已完成三组新增复评估：

```text
cls tau2/gamma0.7 final: mAP 77.7733, amAP 86.6713, oF1 60.3633, cF1 62.0513, loss 0.3796
cls tau5/gamma0.5 final: mAP 77.7733, amAP 86.6708, oF1 55.3263, cF1 55.4358, loss 0.3792
cls tau7/gamma0.2 final: mAP 77.7732, amAP 86.6708, oF1 36.0121, cF1 39.6079, loss 0.4183
```

与已有 `cls tau3/gamma0.7` 合并比较：

```text
cls tau2/gamma0.7: pred/support 13013/7632, P/R/F1 0.479/0.816/0.604
cls tau3/gamma0.7: pred/support  9569/7632, P/R/F1 0.576/0.722/0.641
cls tau5/gamma0.5: pred/support  4825/7632, P/R/F1 0.714/0.452/0.553
cls tau7/gamma0.2: pred/support  2298/7632, P/R/F1 0.778/0.234/0.360
```

结论：

- 固定项目/论文主阈值 `sigmoid(logits)>0.8` 下，`cls + tau3/gamma0.7` 最均衡，OF1/CF1 最高。
- `cls + tau2/gamma0.7` recall 过强，误报变多，OF1/CF1 均低于 tau3。
- `cls + tau5/gamma0.5` 与 `cls + tau7/gamma0.2` 均偏保守，尤其 task3/task4 的 recall 明显下降。
- `cls + tau5` 在诊断阈值 0.7 下 micro-F1 接近 tau3，但主实验不能改阈值，因此不作为当前主配置。
- 已按 `head_mode=clip_ddp, ddp_similarity_aggregation=cls, ddp_tau_max=3.0, ddp_gamma=0.7` 跑完 VOC B0-C4 20 epoch，并保留 checkpoint。

### 2026-06-23 VOC B0-C4 cls 20 epoch

本地已同步并分析：

```text
log:    ./logs/voc_ddp_b0c4_cls_tau3_g07_20ep.log
output: ./output/voc_ddp_b0c4_cls_tau3_g07_20ep
ckpt:   ./output/voc_ddp_b0c4_cls_tau3_g07_20ep/checkpoints.pth
```

实验配置：

```text
dataset Split-VOC, num_tasks=5, base_classes=0
backbone clip_vit_b16_patch
head_mode clip_ddp
epochs=20, batch_size=16, optimizer=adam, lr=0.05 scaled to 0.003125
ddp_prompt_length=16, ddp_prompt_layers=5
ddp_similarity_aggregation=cls
ddp_pcd=true, ddp_tau_max=3.0, ddp_gamma=0.7
ddp_class_chunk_size=2, store_model=true
```

逐 task 结果：

```text
task0 mAP 99.5071, amAP 99.5071, oF1 97.0199, cF1 96.9398, loss 0.0418
task1 mAP 91.8224, amAP 95.6648, oF1 76.2983, cF1 79.7620, loss 0.3046
task2 mAP 84.4233, amAP 91.9176, oF1 66.9186, cF1 71.0141, loss 0.3542
task3 mAP 81.4017, amAP 89.2886, oF1 68.3450, cF1 69.1338, loss 0.3587
task4 mAP 79.7877, amAP 87.3884, oF1 65.7037, cF1 64.7468, loss 0.3690
```

最终诊断：

```text
pred/support 8568/7632
TP/FP/FN 5322/3246/2310
micro precision/recall/F1 0.621/0.697/0.657
threshold sweep F1: th0.5 0.465, th0.7 0.613, th0.8 0.657, th0.9 0.589
```

对比：

```text
vs cls 3ep tau3:   +2.01 mAP, +0.72 amAP, +1.65 OF1, +0.87 CF1
vs mean 3ep tau3:  +3.63 mAP, +2.04 amAP, +1.50 OF1, +2.57 CF1
vs mean 20ep tau7: +2.81 mAP, +1.65 amAP, +44.11 OF1, +41.92 CF1
```

类别层面：

- 最差 F1 类别：chair 0.327，bicycle 0.368，sheep 0.415，diningtable 0.477，sofa 0.499，pottedplant 0.508，bottle 0.520，bird 0.547。
- 20 epoch 相比 3 epoch 改善较大：sheep、dog、tvmonitor、bird、bottle、cat、train、cow。
- 20 epoch 相比 3 epoch 下降较大：chair、sofa、motorbike、bicycle、diningtable、pottedplant、bus。

结论：

- `cls + tau3/gamma0.7` 20 epoch 是当前 VOC B0-C4 最好结果，且已经解决 tau7/gamma0.2 的 recall collapse。
- 20 epoch 让整体 mAP 和 micro F1 上升，precision 从 0.576 提到 0.621，recall 从 0.722 降到 0.697，说明训练更稳但更保守。
- 当前 gap 不再主要是 PCD 强度一眼错配，而是 per-class calibration 和 prompt 表达不足；chair/diningtable/sofa/pottedplant 这类小目标/上下文依赖类偏低，bicycle/sheep/bird 有明显误报。
- 下一步优先使用该 checkpoint 做 eval-only PCD 微调，不先重训：复评估 `pcd_off`、`tau2/gamma0.7`、`tau2.5/gamma0.7`，必要时再看 `tau3.5/gamma0.7`。

### 2026-06-23 DDP v1/PCD 结构核对

已核对 DDP v1 论文源码 `arxiv:2509.23335v1` 和当前 `clip_ddp` 实现。

确认匹配：

- 一类一套 positive/negative text prompts 与 positive/negative visual prompts。
- 训练时只训练当前 task classes prompts，推理时对 seen classes 计算。
- 冻结 CLIP encoders，不使用 MULTI-LANE selectors/task CLS 作为 DDP 分类路径。
- PCD v1 公式与当前实现一致：训练 `tau=1`，推理按 `tau_max/gamma` 随 seen classes 增长。
- visual prompt 插入最后 5 个 CLIP visual layers，并在 MSA 输出后切掉 prompt token；interlayer shared prompts 是论文写法，不需要每层一套 prompt。
- optimizer 每 task 重建，只接收 DDP prompts 且 weight decay 为 0，配合 gradient mask 能避免旧类 prompt 被 Adam 动量或 weight decay 继续更新。

高风险差异/疑点：

- 论文公式是 `softmax(s+ / tau, s- / tau)`，`s` 为 cosine similarity；当前实现输出 `CLIP logit_scale * (s+ - s-) / tau`。该改动解决了项目固定 `sigmoid(logits)>0.8` 下全 0 的问题，但会改变 PCD 温度含义。需要把严格 DDP probability/logit 路径和项目阈值兼容路径显式分开。
- visual prompt 注入时，当前代码对原始 visual tokens 做 `block.norm1(x)`，但 prompts 本身没有经过同一个 LayerNorm 后再进入 Q/K/V。更严格的 pre-norm ViT 实现应考虑先拼接 `[P; x]` 再对整段序列做 `norm1` 和 attention，最后切掉 prompt tokens。
- 论文 v1 正文明确描述了 interlayer prompting 内部的 token 维度：`P^c` 为 `L_P x d`，image hidden states 为 `L x d`，prompt 参与 MSA 后切掉 prompt tokens 并保持 `L x d`。但公式中的 `E_V(P_V^c, x)` 被抽象为可直接与 text feature 做 cosine 的 visual feature，正文没有明确要求 token-wise similarity 再聚合。因此，当前 `mean/max/cls` 以及后续 `patch_mean/patch_max/topk` 应表述为实现级 visual evidence aggregation 诊断，而不是论文明确规定。
- 论文 v1 implementation details 写 prompt length 为 16；当前匹配。论文后续 DeCLIP/AST 稿改成 prompt length 4 和 `lambda=16`，这属于版本差异，不应混到当前 DDP v1/PCD 目标中。
- 论文附录提到 VOC DDP learnable params 约 `0.49M`，当前 VOC 为 `0.819M = text prompts + visual prompts`。这说明论文参数统计或实际实现可能没有把 text prompts 作为同等可训练参数计入，需优先核对；也应做 text-only/visual-only/pos-only/neg-only ablation。
- text side 当前是 `[SOT] + learnable prompt + class name + '.' + [EOT]`，positive/negative 只靠不同 learnable embeddings 区分；论文未给自然语言正负模板，所以这不是明确 bug，但需要通过 prompt 初始化/模板 ablation 验证。

结构排查结论：

- 当前实现已经是 DDP 大框架，但还不能说严格复现论文实现。
- 最值得先改/查的是 logit scale 与 PCD 的关系、visual prompt LayerNorm 注入位置、CLIP 常规 CLS/pooled visual feature 路径，以及 learnable parameter 统计/文本 prompt 是否该完全可训练；token-wise aggregation 只作为补充实验。

### 2026-06-23 DDP 结构开关实现

本地已完成第一批结构修正开关，默认值保持旧实验可复现：

- `multi_lane/configs/custom_types.py`
  - 新增 `--ddp_logit_scale_mode clip|none`。
  - 新增 `--ddp_prompt_norm_mode legacy|prompted`。
  - 扩展 `--ddp_similarity_aggregation`：`pooled_cls`、`patch_mean`、`patch_max`、`cls_plus_patch_max`、`topk_mean`。
  - 新增 `--ddp_similarity_topk`。
  - 新增 `--ddp_train_text_prompts`、`--ddp_train_visual_prompts`、`--ddp_prompt_polarity`。
- `multi_lane/clip_vit.py`
  - `ddp_logit_scale_mode=none` 使用严格 raw cosine margin `(s+ - s-) / tau`；`clip` 保留当前 `CLIP logit_scale * (s+ - s-) / tau`。
  - `ddp_prompt_norm_mode=prompted` 将 `[prompt; image tokens]` 一起送入 `block.norm1` 再做 MSA，之后切掉 prompt tokens；`legacy` 保留旧路径。
  - `pooled_cls` 与 `cls` 都使用 class-conditioned CLS/pooled feature 和 text feature 直接 cosine，作为最贴近论文公式抽象 `cos(E_T(...), E_V(...))` 的路径命名。
  - `patch_mean/patch_max/cls_plus_patch_max/topk_mean` 作为实现级 visual evidence aggregation 诊断项。
  - gradient mask 支持 text/visual prompt 分支和 positive/negative 分支训练开关。
- `multi_lane/utils.py`
  - DDP optimizer 参数选择遵守 `ddp_train_text_prompts` 和 `ddp_train_visual_prompts`，避免被冻结分支进入 optimizer。

论文对照：

- 对应公式 1/2：新增 `ddp_logit_scale_mode=none`，可回到论文写法中的 cosine similarity binary softmax；`clip` 是项目固定阈值兼容分支。
- 对应 interlayer prompting 公式 4：新增 `prompted` pre-norm 路径，让 prompt 和 image tokens 在 MSA 前共同归一化，再切片回 `L x d`。
- 对应 `E_V(P_V^c,x)` 抽象：新增 `pooled_cls` 命名，明确表示单个 class-conditioned visual feature，而不是声称论文要求 token-wise 聚合。

已验证：

```text
python3 -m py_compile main.py multi_lane/*.py multi_lane/configs/*.py multi_lane/continual_datasets/*.py
```

结果：通过。本地环境缺少 `open_clip`，forward smoke 需要在服务器 `multilane` 环境执行。

### 2026-06-23 VOC B0-C4 结构对照 3 epoch

已同步并分析三组 VOC B0-C4 结构对照实验，配置均为 `num_tasks=5, base_classes=0, epochs=3, prompt_length=16, prompt_layers=5, PCD tau3/gamma0.7, batch_size=8, chunk_size=1, store_model=true`。

结果：

```text
pooled_cls + prompted + raw cosine:
  final mAP/amAP/OF1/CF1 = 81.7107 / 89.1806 / 0.0000 / 0.0000
  pred/support = 0 / 7632 at threshold 0.8
  threshold 0.5 micro P/R/F1 = 0.361 / 0.910 / 0.517

pooled_cls + prompted + CLIP logit_scale:
  final mAP/amAP/OF1/CF1 = 79.8608 / 87.8689 / 61.5493 / 62.9698
  pred/support = 10906 / 7632
  micro P/R/F1 = 0.523 / 0.748 / 0.615
  threshold 0.9 micro P/R/F1 = 0.635 / 0.562 / 0.596

cls + legacy + CLIP logit_scale control:
  final mAP/amAP/OF1/CF1 = 77.1030 / 85.8240 / 61.5543 / 64.1565
  pred/support = 10846 / 7632
  micro P/R/F1 = 0.524 / 0.745 / 0.616
  threshold 0.9 micro P/R/F1 = 0.661 / 0.549 / 0.600
```

结论：

- `raw cosine` 更接近 DDP 论文公式，但在当前项目主指标 `sigmoid(logits)>0.8` 下完全不可用；它不是排序崩了，因为 mAP 达到 `81.71`，而是 logit 尺度太小，固定阈值不兼容。
- `pooled_cls + prompted + clip` 相比旧 control 提高 `+2.76 mAP`、`+2.04 amAP`，OF1 基本持平，CF1 低 `1.19`。这说明更贴近论文的 visual prompt pre-norm 和 pooled visual feature 路径是正向结构改动。
- F1 没明显变好，主要因为两组 `clip` 配置在固定阈值下的 precision/recall 形态几乎一样：predicted positives 都约 `1.09e4`，micro F1 都约 `0.615`。
- 下一步应把 `pooled_cls + prompted + clip + tau3/gamma0.7` 作为新的 20 epoch 候选，而不是继续围绕旧 `cls + legacy` 做长实验。
- `raw cosine` 保留为论文公式对照/排序诊断，不作为当前项目主表配置，除非后续把评估指标从固定 sigmoid 阈值改成 DDP binary probability 或按验证集校准阈值。

### 2026-06-23 DDP gap 分析补充

用户提供了 GPT5.5Thinking 对当前 DDP gap 的独立分析。其判断与当前实验结论基本一致：当前 `clip_ddp` 已接近 DDP 主框架，但论文差距更可能来自 score/probability 语义、阈值协议、CLIP preprocessing、text prompt 初始化、visual pooling 和 VOC protocol，而不是缺少正负 prompt 或 PCD 这类大模块。

更新后的高优先级排查顺序：

- 增加严格 DDP probability 评估路径：保留 `s_pos`、`s_neg`、`margin=s_pos-s_neg`、`p_pos=sigmoid(margin/tau)`，并支持 probability mode 下不再二次 sigmoid。
- 增加更密集 threshold sweep 和 oracle threshold 诊断，用来区分结构排序能力与固定阈值 calibration 问题。
- 保存每个 task/class/sample 的 `y_true/s_pos/s_neg/margin/p_pos/scaled_logit/class_id`，定位哪些类是过度预测、哪些类过度保守。
- 增加 CLIP mean/std 输入归一化选项，和当前 no-normalize/ImageNet normalize 对照。
- 打印 VOC task class order/seen class order，确认是否严格符合论文 lexicographic protocol。
- 在上述诊断后，再跑 `pooled_cls + prompted + clip` 20 epoch；如果 strict probability/oracle F1 仍差，再做 text/visual/polarity prompt ablation 与 semantic text initialization。

当前最强证据仍是 raw cosine 3 epoch `mAP=81.71` 但主阈值 F1 为 0：排序能力和固定阈值 calibration 已经明显解耦。

### 2026-06-23 DDP probability / calibration 诊断实现

已实现 GPT5.5Thinking 建议的第一批诊断改动：

- `multi_lane/clip_vit.py`
  - DDP forward 现在除主 logits 外，会缓存完整 `s_pos`、`s_neg`、`margin=s_pos-s_neg`、`ddp_prob=sigmoid(margin/tau)`、`scaled_logit=CLIP logit_scale*margin/tau`。
  - 主训练/默认评估仍返回 scaled logits，不破坏旧实验复现。
- `multi_lane/configs/custom_types.py`
  - 新增 `--ddp_eval_score_mode logits|probability`。
  - 新增 `--ddp_eval_threshold`，默认 `0.8`。
  - 新增 `--ddp_score_dump true|false`。
  - 默认 DDP diagnostic thresholds 扩展为 `0.1 ... 0.9`。
  - 新增 `--clip_normalize_input true|false`。
- `multi_lane/engine.py`
  - DDP eval metrics 可选择 `logits` 模式：`sigmoid(scaled_logit)>threshold`，或 `probability` 模式：`ddp_prob>threshold`，后者不再二次 sigmoid。
  - DDP diagnostics 增加 dense threshold sweep、global oracle threshold、per-class oracle F1 诊断。
  - detail report 增加 `s_pos/s_neg/margin/ddp_prob/scaled_logit` 分布字段。
  - `--ddp_score_dump true` 时保存 `detail/{run_name}_task{t}_ddp_scores.npz`，包含 `y_true/eval_score/s_pos/s_neg/margin/ddp_prob/scaled_logit/class_ids`。
- `multi_lane/datasets.py`
  - 新增 CLIP mean/std normalization：`mean=(0.48145466,0.4578275,0.40821073)`，`std=(0.26862954,0.26130258,0.27577711)`。
  - `--clip_normalize_input true` 优先于旧 `--normalize_input`；默认仍保持旧行为。
- `main.py`
  - 每次运行打印并保存 `class_order.json`，用于核对 VOC lexicographic task protocol。

验证：

```text
python3 -m py_compile main.py multi_lane/*.py multi_lane/configs/*.py multi_lane/continual_datasets/*.py
```

结果：通过。

下一步实验目的：

- 用同一 checkpoint 做 eval-only 对照，比较 `logits` 与 `probability` 评估语义。
- 开启 `ddp_score_dump`，检查 strict DDP probability/oracle threshold 下 F1 是否接近论文。
- 如果 strict probability + oracle 仍差，再继续查 text prompt 初始化、CLIP normalize 和 visual pooling。

### 2026-06-23 DDP calibration 诊断实验启动

已按用户要求在服务器 `/mnt/haoyuan/workspace/multi-lane-main` 启动三个 tmux 实验：

```text
tmux: voc_ddp_eval_logits_diag
gpu: 0
log: ./logs/voc_ddp_eval_logits_diag.log
output: ./output/voc_ddp_eval_logits_diag
purpose: 同一 pooled_cls+prompted checkpoint，使用当前 scaled-logit 语义复评估，并保存 dense threshold/oracle/score dump。

tmux: voc_ddp_eval_probability_diag
gpu: 1
log: ./logs/voc_ddp_eval_probability_diag.log
output: ./output/voc_ddp_eval_probability_diag
purpose: 同一 checkpoint，使用严格 DDP probability 语义复评估，检查 raw DDP probability 下阈值/校准问题。

tmux: voc_ddp_3ep_clipnorm
gpu: 4
log: ./logs/voc_ddp_3ep_pooledcls_prompted_clip_clipnorm.log
output: ./output/voc_ddp_3ep_pooledcls_prompted_clip_clipnorm
purpose: 训练 3 epoch CLIP mean/std normalized 输入，对照 no-normalize 下的 pooled_cls+prompted+clip。
```

启动后确认：

- 三个 tmux session 均存在。
- `voc_ddp_eval_logits_diag` 已输出 task2 diagnostics。
- `voc_ddp_eval_probability_diag` 已输出 task1 diagnostics。
- `voc_ddp_3ep_clipnorm` 已进入训练并打印配置。

### 2026-06-23 DDP calibration 诊断结果

三组实验已同步并分析。

1. `voc_ddp_eval_logits_diag`

使用同一 `pooled_cls + prompted + clip` 3 epoch checkpoint，评估语义为当前工程 scaled logits：

```text
final mAP/amAP/OF1/CF1 = 79.8607 / 87.8689 / 61.5493 / 62.9698
pred/support = 10906 / 7632
micro P/R/F1 = 0.523 / 0.748 / 0.615
global oracle threshold = 0.8, oracle micro-F1 = 0.615
per-class oracle F1 = 0.696
```

结论：dense threshold sweep 证明 final task 的全局最佳阈值仍是 `0.8`，不是简单调全局阈值就能接近论文。per-class oracle 从 `62.97` 提到约 `69.6`，说明存在明显 class-wise calibration 问题，但 oracle 后仍低于论文主表。

2. `voc_ddp_eval_probability_diag`

同一 checkpoint，评估语义为严格 DDP probability：`ddp_prob=sigmoid((s_pos-s_neg)/tau)`，主阈值 `0.5`：

```text
final mAP/amAP/OF1/CF1 = 79.8607 / 87.8687 / 46.2331 / 51.5324
pred/support = 22459 / 7632
micro P/R/F1 = 0.310 / 0.911 / 0.462
global oracle threshold = 0.5, oracle micro-F1 = 0.462
per-class oracle F1 = 0.515
```

结论：严格 DDP probability 没有改善 F1，反而明显更差。`ddp_prob` 分布集中在 0.5 附近，低于 0.5 基本全预测，高于 0.6 基本无预测，说明 raw margin 尺度太小；当前论文公式路径排序仍可用，但 probability calibration 不适合项目固定阈值。

3. `voc_ddp_3ep_pooledcls_prompted_clip_clipnorm`

在 `pooled_cls + prompted + clip` 基础上启用 CLIP mean/std 输入归一化训练 3 epoch：

```text
final mAP/amAP/OF1/CF1 = 81.5703 / 88.7328 / 65.0564 / 66.6065
pred/support = 10792 / 7632
micro P/R/F1 = 0.555 / 0.785 / 0.651
global oracle threshold = 0.9, oracle micro-F1 = 0.669
per-class oracle F1 = 0.713
```

对比 no-normalize 的同结构 3 epoch：

```text
no-normalize: mAP/OF1/CF1 = 79.8607 / 61.5493 / 62.9698
CLIP normalize: mAP/OF1/CF1 = 81.5703 / 65.0564 / 66.6065
gain: +1.71 mAP, +3.51 OF1, +3.64 CF1
```

对比旧 `cls + legacy + clip` 20 epoch：

```text
old 20ep: mAP/OF1/CF1 = 79.7877 / 65.7037 / 64.7468
clipnorm 3ep: mAP/OF1/CF1 = 81.5703 / 65.0564 / 66.6065
```

结论：CLIP preprocessing 是重要 gap。仅 3 epoch 的 `pooled_cls + prompted + clip + CLIP normalize` 已经超过旧 20 epoch 的 mAP/CF1，OF1 基本接近。下一步应优先跑该配置 20 epoch。

当前 updated 判断：

- 严格 probability 评估说明 gap 不是“把评估改回 DDP probability 就解决”，raw margin 尺度本身过小。
- CLIP mean/std normalize 明确有效，应作为后续 VOC 主配置。
- 当前剩余问题更偏 class-wise calibration 和 prompt/类别语义，尤其 sheep/bicycle/bottle 等误报仍多，diningtable/chair 等仍偏难。

### 2026-06-23 VOC B0-C4 pooled_cls+prompted+clipnorm 20 epoch

本地已同步主候选 20 epoch 结果：

```text
log:    ./logs/voc_ddp_b0c4_pooledcls_prompted_clipnorm_tau3_g07_20ep.log
output: ./output/voc_ddp_b0c4_pooledcls_prompted_clipnorm_tau3_g07_20ep
ckpt:   ./output/voc_ddp_b0c4_pooledcls_prompted_clipnorm_tau3_g07_20ep/checkpoints.pth
```

配置：

```text
dataset: VOC B0-C4
head: clip_ddp
aggregation: pooled_cls
prompt_norm_mode: prompted
logit_scale_mode: clip
clip_normalize_input: true
PCD: tau_max=3.0, gamma=0.7
epochs: 20
batch_size: 8
chunk_size: 1
```

最终结果：

```text
task1: mAP/OF1/CF1 = 99.6331 / 97.8536 / 97.8136
task2: mAP/OF1/CF1 = 94.1302 / 76.4492 / 81.0003
task3: mAP/OF1/CF1 = 86.0975 / 67.8669 / 72.8785
task4: mAP/OF1/CF1 = 83.5890 / 69.1588 / 72.1785
task5: mAP/OF1/CF1 = 82.9480 / 67.3165 / 68.9025
```

final diagnostics:

```text
threshold 0.8: pred/support=10527/7632, P/R/F1=0.581/0.801/0.673
threshold 0.9: pred=6730, P/R/F1=0.736/0.649/0.690
global oracle threshold=0.9, oracle micro-F1=0.690
per-class oracle F1=0.748
```

对比：

```text
vs old cls+legacy+clip 20ep:
  +3.16 mAP, +1.61 OF1, +4.16 CF1

vs clipnorm 3ep:
  +1.38 mAP, +2.26 OF1, +2.30 CF1

vs no-normalize pooled_cls+prompted 3ep:
  +3.09 mAP, +5.77 OF1, +5.93 CF1
```

结论：

- 这是当前 VOC B0-C4 最佳结果，证明 `pooled_cls + prompted + CLIP normalize` 是正确主线。
- 20 epoch 没有过拟合崩塌，较 3 epoch 继续提升。
- 但当前 final task 全局最佳阈值已经偏向 `0.9`，说明模型仍偏误报；下一步优先做 eval-only PCD/threshold 复评估，而不是马上改结构。
- 相对 DDP 论文 VOC B0-C4 主表，当前约低 `7.3 mAP / 13.5 OF1 / 8.0 CF1`，gap 明显缩小但还没到论文水平。
- 最差类别仍集中在 `bicycle/sheep/bottle/chair/diningtable/car`。其中 bicycle/sheep/bottle 是高 recall 低 precision 的误报问题； diningtable 是高 precision 低 recall 的漏检问题；chair AP/F1 都偏低。

下一步建议：

- 用该 checkpoint 做 eval-only：`tau2.5/tau3/tau3.5`，并比较 `ddp_eval_threshold=0.8/0.9`。
- 若 threshold 0.9 + 合理 PCD 明显提升 OF1/CF1，再跑 B10-C2 或 20 epoch 正式论文协议。
- 若仍明显低于论文，再进入 text prompt semantic initialization 和 class-wise calibration。

### 2026-06-23 下一阶段 margin-first 计划

用户提供 GPT5.5Thinking 新判断：当前核心问题应从 PCD/threshold 转向 positive/negative prompt margin separation。结合最新 `pooled_cls+prompted+clipnorm` 20 epoch 结果，当前判断如下：

- CLIP normalize 和 prompted pooled feature 已确认有效，主结构路线正确。
- strict DDP probability final OF1/CF1 只有 `46.23/51.53`，且 `ddp_prob` 大量挤在 0.5 附近，说明 raw margin 本身不够大。
- scaled-logit 分支能得到 `82.95/67.32/68.90`，说明排序信息存在，但依赖 CLIP scale/threshold 做工程校准。
- final threshold 0.9 比 0.8 的 micro-F1 更高，说明误报仍偏多，尤其 `bicycle/sheep/bottle`；而 `diningtable/chair` 仍有漏检/表达弱问题。

下一阶段计划：

1. 先做 checkpoint eval-only calibration sweep，但目标是读 margin 而不是继续盲调 PCD：
   - `tau2.5/tau3/tau3.5` × `threshold0.8/0.9`
   - 重点看 `s_pos/s_neg/margin/ddp_prob` 分布、per-class margin gap、oracle threshold。
2. 增加 margin summary report：
   - 每类正样本 margin mean/p10/p50/p90。
   - 每类负样本 margin mean/p10/p50/p90。
   - `pos_margin_mean - neg_margin_mean`。
   - 正样本 raw prob 大于 0.5/0.6 的比例、负样本 raw prob 大于 0.5/0.6 的比例。
3. 做 prompt branch ablation：
   - full text+visual pos+neg。
   - visual-only。
   - text-only。
   - text frozen vs text trainable。
   - visual frozen vs visual trainable。
   - positive-only / negative ablation。
4. 做 semantic text initialization：
   - positive templates: `a photo containing a {class}.`, `a photo of a {class}.`, `a photo with a {class}.`
   - negative templates: `a photo without a {class}.`, `a photo not containing a {class}.`, `a photo with no {class}.`
   - 观察是否提升 positive sample 上的 `s_pos`、negative sample 上的 `s_neg`，并扩大 margin gap。
5. 如果 ablation 证明 DDP loss 本身不足以拉开 margin，再考虑 margin regularizer；该步骤属于超出 DDP v1 的改进，需要单独标记为 extension，而不是论文复现配置。

### 2026-06-23 margin-first 代码改动

本轮按用户要求进入 positive/negative prompt margin separation 排查，已完成以下未提交改动：

- `multi_lane/configs/custom_types.py`
  - 新增 `--ddp_text_init random|same|semantic`。
  - 新增 `--ddp_positive_text_template`、`--ddp_negative_text_template`。
- `multi_lane/clip_vit.py`
  - `random` 保持旧 DDP text prompt 随机初始化，保证已有实验可复现。
  - `same` 让 positive/negative text prompt 从相同随机值开始，用于诊断正负分支是否真的学出分离。
  - `semantic` 用正/负模板前缀分别初始化 learnable text prompt，例如 positive 默认来自 `a photo containing a`，negative 默认来自 `a photo without a`。
  - semantic 初始化只在 `set_class_names()` 后执行一次；eval-only 加载 checkpoint 时，checkpoint 参数会覆盖初始化值，不污染旧模型复评估。
- `multi_lane/engine.py`
  - detail report 新增 per-class positive/negative margin 分布。
  - overall diagnostics 新增 `diag_margin_gap_mean`、正/负样本 margin 大于 0 的比例、正/负样本 raw `ddp_prob` 大于 0.5/0.6 的比例。
  - 评估日志新增 `[DDP margin task ...]` 行，便于直接观察 raw margin 是否拉开。
- `PROJECT_CONTEXT.md`、`TODO_NEXT.md`、`WORK_LOG.md`
  - 已同步记录本轮改动、目的和下一轮实验方向。

本地验证：

```text
python3 -m py_compile main.py multi_lane/*.py multi_lane/configs/*.py multi_lane/continual_datasets/*.py
```

结果：通过。

本地 `python3 main.py voc --help` 因本机 Python 缺少 `numpy` 无法运行；已用直接 parser 检查确认新增参数可见。服务器 `multilane` 环境仍需运行完整 `main.py voc --help` 和 smoke。

### 2026-06-23 VOC B0-C4 margin init 对照结果

用户已同步两组 3 epoch 对照：

```text
random:
  log: ./logs/voc_ddp_margin_random_3ep.log
  output: ./output/voc_ddp_margin_random_3ep
semantic:
  log: ./logs/voc_ddp_margin_semantic_3ep.log
  output: ./output/voc_ddp_margin_semantic_3ep
```

共同配置：

```text
VOC B0-C4, num_tasks=5, base_classes=0, epochs=3
head_mode=clip_ddp
aggregation=pooled_cls
prompt_norm_mode=prompted
logit_scale_mode=clip
clip_normalize_input=true
tau_max=3.0, gamma=0.7
ddp_score_dump=true
```

final 结果：

```text
random:   mAP 82.3370, amAP 89.1434, OF1 66.7329, CF1 67.8947
semantic: mAP 83.8680, amAP 90.1785, OF1 70.2598, CF1 70.6409
delta:   +1.5310 mAP, +1.0351 amAP, +3.5269 OF1, +2.7462 CF1
```

final threshold 0.8 诊断：

```text
random:   pred/support=10491/7632, P=0.5764, R=0.7923, F1=0.6673
semantic: pred/support= 8417/7632, P=0.6698, R=0.7387, F1=0.7026
```

margin 诊断：

```text
random:   pos_margin_mean=0.0940, neg_margin_mean=-0.0747, gap=0.1688
semantic: pos_margin_mean=0.0711, neg_margin_mean=-0.0645, gap=0.1356
```

结论：

- `semantic` 明显提升主指标，主要原因是减少过度预测，precision 从 `0.5764` 提升到 `0.6698`。
- `semantic` 没有直接扩大 raw margin gap；gap 反而从 `0.1688` 降到 `0.1356`。
- 两组 final `pos_ddp_prob>0.6` 和 `neg_ddp_prob>0.6` 都是 0，说明 raw DDP probability 仍然挤在 0.5 附近，raw margin 绝对尺度仍不足。
- 因此 semantic init 可以作为下一轮主配置候选，但它解决的是 scaled-logit 校准/误报问题，不是严格意义上直接把 raw DDP margin 拉大。
- 下一步应在 semantic 配置上继续做 branch-level 排查：冻结 text prompts / 冻结 visual prompts / positive-only / negative-only，以定位 margin gap 主要受哪一支限制。

### 2026-06-23 semantic 20ep 与 branch ablation 结果

用户已同步五组结果：

```text
semantic 20ep:
  log: ./logs/voc_ddp_margin_semantic_20ep.log
  output: ./output/voc_ddp_margin_semantic_20ep

branch ablation 3ep:
  ./logs/voc_ddp_ablate_sem_text_frozen_3ep.log
  ./logs/voc_ddp_ablate_sem_visual_frozen_3ep.log
  ./logs/voc_ddp_ablate_sem_posonly_3ep.log
  ./logs/voc_ddp_ablate_sem_negonly_3ep.log
```

final summary：

```text
random 3ep:        mAP 82.3370, OF1 66.7329, CF1 67.8947, gap 0.1688, pred 10491
full semantic 3ep: mAP 83.8680, OF1 70.2598, CF1 70.6409, gap 0.1356, pred  8417
semantic 20ep:     mAP 84.2737, OF1 70.5397, CF1 72.5721, gap 0.1252, pred  9323
text frozen 3ep:   mAP 82.3217, OF1 71.1562, CF1 72.7656, gap 0.1298, pred  9044
visual frozen 3ep: mAP 82.4743, OF1 68.7695, CF1 69.7780, gap 0.1270, pred  8695
positive-only 3ep: mAP 81.2522, OF1 70.9906, CF1 71.5840, gap 0.1186, pred  8156
negative-only 3ep: mAP 81.3779, OF1 68.4138, CF1 72.4098, gap 0.1355, pred  9768
old best 20ep:     mAP 82.9480, OF1 67.3165, CF1 68.9025
```

关键结论：

- `semantic 20ep` 达到当前最高 mAP：`84.27`，相对 old best `82.95` 提升 `+1.33 mAP`，相对 `semantic 3ep` 只提升 `+0.41 mAP`。
- 固定阈值 F1 的当前最好不是 full semantic 20ep，而是 `text_frozen 3ep`：`OF1 71.16 / CF1 72.77`。
- `text_frozen` 表示固定 semantic text prompts，只训练 visual prompts。它比 `visual_frozen` 明显好，说明当前 F1 主要依赖 visual prompt 学到 class-conditioned evidence。
- full semantic 从 3ep 到 20ep 主要增加 recall：`0.739 -> 0.784`，但 precision 从 `0.670 -> 0.641` 降低，predicted positives 从 `8417 -> 9323` 增加，因此 OF1 只小幅提升。
- raw margin 绝对尺度仍未解决：所有组 `raw_prob_pos_mean` 约 `0.505-0.508`，`raw_prob_neg_mean` 约 `0.494-0.496`，`raw_prob>0.55` 几乎为 0。当前 F1 仍依赖 CLIP logit scale 放大 margin。
- `random` 的 raw margin gap 最大，但 F1 更差，说明“gap 大”本身不够；还需要正负样本分布位置和阈值校准合理。
- `positive-only` 更保守，precision 较高、recall 较低；`negative-only` 更容易过预测，OF1 较低但 CF1 接近。这说明 presence branch 对抑制 false positive/固定阈值 precision 很重要，absence branch 单独训练不能充分压住误报。

下一步建议：

- 优先跑 `semantic text frozen 20ep`：固定语义 text anchor，只训练 visual prompts，验证 3ep 最佳 F1 是否能随训练拉长继续保持/提升。
- 同时可跑 `semantic positive-only 20ep` 作为 precision-oriented 对照。
- 若目标是严格 DDP raw probability，需要考虑 margin regularizer 或 raw binary-softmax loss 加强；这属于 DDP extension，不能混入论文复现主配置。

### 2026-06-24 semantic 长训消融与 seed1 稳定性复验

用户同步四组完整结果：

```text
text frozen 20ep:
  ./logs/voc_ddp_ablate_sem_text_frozen_20ep.log
  ./output/voc_ddp_ablate_sem_text_frozen_20ep

positive-only 20ep:
  ./logs/voc_ddp_ablate_sem_posonly_20ep.log
  ./output/voc_ddp_ablate_sem_posonly_20ep

text frozen 3ep seed1:
  ./logs/voc_ddp_ablate_sem_text_frozen_3ep_seed1.log
  ./output/voc_ddp_ablate_sem_text_frozen_3ep_seed1

full semantic 3ep seed1:
  ./logs/voc_ddp_margin_semantic_3ep_seed1.log
  ./output/voc_ddp_margin_semantic_3ep_seed1
```

所有实验均为 VOC B0-C4、`pooled_cls + prompted + clip + CLIP normalize`、
PCD `tau_max=3.0,gamma=0.7`、batch size 16、seed0/seed1，并保存了 detail/score dump；
两个 20 epoch 实验保存了 checkpoint。

最终结果：

```text
full semantic 3ep seed0:  mAP/amAP/OF1/CF1 = 83.8680/90.1785/70.2598/70.6409
full semantic 3ep seed1:  mAP/amAP/OF1/CF1 = 83.6778/90.1794/70.5977/70.8508
text frozen 3ep seed0:    mAP/amAP/OF1/CF1 = 82.3217/89.1572/71.1562/72.7656
text frozen 3ep seed1:    mAP/amAP/OF1/CF1 = 81.5404/88.5455/69.2907/71.3656
text frozen 20ep seed0:   mAP/amAP/OF1/CF1 = 80.8415/87.9108/68.2167/71.2956
positive-only 3ep seed0:  mAP/amAP/OF1/CF1 = 81.2522/88.3632/70.9906/71.5840
positive-only 20ep seed0: mAP/amAP/OF1/CF1 = 83.0647/89.3826/70.0879/72.6094
full semantic 20ep seed0: mAP/amAP/OF1/CF1 = 84.2737/90.3961/70.5397/72.5721
```

结论：

- full semantic 3ep 两个 seed 几乎重合，mAP 波动仅 `0.19`，是当前最稳定的结构。
- text-frozen 3ep 的 seed0 高 F1 未稳定复现；seed1 回落 `0.78 mAP/1.87 OF1/1.40 CF1`。
- text-frozen 拉长到 20 epoch 后全面退化。pred/support 从 3ep seed0 的 `9044/7632`
  增到 `10475/7632`，precision `0.656 -> 0.590`、recall `0.777 -> 0.809`，
  说明 visual prompts 长训后过预测，而不是 margin 完全没有学习。
- text-frozen 20ep 的 global oracle threshold 为 `0.9`，oracle micro-F1 `0.698`，
  仍低于 3ep seed0 主阈值 F1 `0.712`；问题不能只靠换阈值补回。
- positive-only 20ep 相对 3ep 提升 `+1.81 mAP/+1.03 CF1`，但 OF1 下降 `0.90`；
  相对 full semantic 20ep 仍低 `1.21 mAP/0.45 OF1`，没有证明应删除 negative branch。
- raw DDP probability 仍集中在 0.5：四组 final positive mean 约 `0.506`，
  negative mean 约 `0.495`，`>0.6` 比例仍为 0。
- 主要困难类别继续是 `chair/bicycle/bottle/car/diningtable`。text-frozen 20ep 的
  bicycle 出现 `P=0.202,R=0.940`，是典型严重误报；chair 的 margin gap 仅 `0.043`，
  表达分离仍弱。
- text-frozen learnable 参数 `491,520` 与论文约 `0.49M` 很接近，是重要结构线索；
  但其效果和长训趋势表明还需核对论文参数统计口径、训练调度及 prompt 更新方式，
  不能把参数量相等直接当作结构已严格复现。

下一步：

- 主线恢复为 full semantic text+visual prompts；text-frozen/positive-only 作为消融保留。
- 优先做 full semantic 的学习率/训练时长对照，避免当前 20 epoch 出现 precision 下降。
- 基于已有 20ep checkpoints 做 threshold/PCD eval-only，不重训地确认 calibration 上限。
- 在继续增加非论文 loss 前，先核对论文官方实现的 optimizer、LR、scheduler、warmup、
  visual prompt 初始化和 `0.49M` 参数统计口径。

### 2026-06-24 Git 提交与远端推送

- 服务器分支：`feature/clip-taskCLS-posneg-text-head`。
- 功能提交：`19417f1 Add DDP semantic prompt diagnostics`。
- 提交包含 DDP semantic text initialization、prompt branch ablation 开关、
  CLIP normalization、eval-only/checkpoint、score/margin diagnostics 及上下文文档。
- `python -m py_compile main.py multi_lane/*.py multi_lane/configs/*.py
  multi_lane/continual_datasets/*.py` 已在服务器 `multilane` 环境通过。
- 已首次推送并设置上游：
  `origin/feature/clip-taskCLS-posneg-text-head`。
- 推送后本地与远端完整哈希一致：
  `19417f1500dd3e1046e79afe18711628f835eb84`。
- 无关的 `train_c100.sh` 文件末尾换行改动未纳入功能提交，仍保留在服务器工作区。

### 2026-06-24 margin 与 mAP 阶段结论

- full semantic 20ep final margin：
  `pos_mean=0.0731`、`neg_mean=-0.0521`、gap `0.1252`。
- `93.4%` 正样本的 margin 大于 0，说明多数正样本方向正确；
  `15.0%` 负样本的 margin 仍大于 0，说明 false-positive 排序仍明显存在。
- task5 PCD `tau=3` 后 strict DDP probability 仍为
  positive `0.5061`、negative `0.4957`，绝对尺度没有充分拉开。
- random 3ep gap `0.1688` 大于 semantic 20ep 的 `0.1252`，但 mAP 只有 `82.34`
  而非 `84.27`。因此 mAP 需要改善每类正负样本排序，不能只优化 overall mean gap。
- full semantic 20ep 最低 AP 类别为：
  `chair 38.51`、`bottle 51.73`、`tvmonitor 68.62`、`pottedplant 73.80`、
  `diningtable 75.33`、`sofa 76.15`、`car 78.05`。
- 代码核对发现配置中的 warmup/min-lr 参数未被实际 scheduler 使用；
  当前每 task 使用裸 `CosineAnnealingLR(T_max=epochs)`，并无条件重建 optimizer。
  这是下一阶段论文协议核对和 mAP 优化的高优先级风险点。

### 2026-06-24 官方 supplementary 对齐改造

从 OpenReview supplementary material 取得官方代码包 `CODE_DDP`，核对后确认：

```text
visual token similarity scale: 20
token attention: softmax(positive token similarities)
same token attention weights applied to positive and negative branches
weighted pair-logit scale: 5
effective final margin scale: 20 * 5 = 100
loss: binary pair softmax BCE, reduction=sum, loss weight=0.03
optimizer: Adam, lr=5.9e-3, betas=(0.9,0.999), eps=1e-8, weight_decay=0
scheduler: MultiStepLR, milestones=[0,20], gamma=0.1
optimizer lifetime: one optimizer across all tasks
epochs: 20
batch size: 8
train transform: Resize(224), CutoutPIL(0.2), RandAugment, CLIP normalize
val transform: Resize(224), CLIP normalize
visual prompt layers: [7,8,9,10,11]
text/visual prompt length: 16
```

因此此前计划中的“raw DDP train 是论文主路径”不成立。论文公式省略了实现级 scale，
但 supplementary code 明确使用固定 100 的强尺度。raw margin train 只保留为诊断
ablation，不再标记为严格论文配置。

本轮修改：

- `multi_lane/configs/custom_types.py`
  - 新增 `paper_attention` aggregation。
  - 新增 train/eval logit scale 分离和固定 paper scale。
  - 新增 `paper_sum` loss、持续 optimizer、paper scheduler 和 paper transform 参数。
- `multi_lane/clip_vit.py`
  - 实现官方 positive-token attention：positive similarities 经 `softmax(20*s)`，
    同一权重用于正负分支 token 汇总。
  - train/eval 可分别选择 `clip/none/paper` scale。
- `multi_lane/engine.py`
  - 实现官方 sum binary-softmax 等价 loss：margin BCE sum × `0.03`。
  - 支持 optimizer 跨 task 持续存在和全局 MultiStepLR。
- `multi_lane/utils.py`
  - 清理非当前类别 Adam state，确保旧类 prompt 在持续 optimizer 下不受历史动量漂移。
- `multi_lane/datasets.py`
  - 新增官方 Resize + CutoutPIL + RandAugment + CLIP normalize 路径。
- `main.py`
  - 支持 DDP unscaled optimizer LR override，并打印实际 LR。
- `requirements.txt`
  - 新增 `randaugment==1.0.2`。

服务器验证：

```text
py_compile: passed
paper attention formula equality: passed
pair-softmax BCE == margin BCE(sum): passed
full CPU forward/backward: passed
current task prompts have gradients, future prompts zero: passed
continual Adam frozen-state test: passed
paper scheduler: 5.9e-4 at init, 5.9e-5 after global epoch 20
paper transform with isolated randaugment 1.0.2: passed
```

注意：

- supplementary 的公开 `DDP.py` 硬编码示例是 VOC B4-C2，论文主表还包含 B0-C4；
  方法级参数可以对齐，但 B0-C4 的 PCD 超参仍需用新 attention 路径重新验证。
- 官方代码没有显式清理旧类 Adam 动量；本实现的 state 清理是为了严格满足论文
  “past prompts are frozen as knowledge anchors”的方法描述。

### 2026-06-24 official random 首次启动失败修复

- `voc_ddp_paperattn_semantic_3ep` 已在 GPU0 正常运行。
- `voc_ddp_official_random_3ep` 首次启动后 tmux 立即消失。
- 日志确认不是 OOM；GPU1 为空闲。失败发生在 DataLoader worker：
  `randaugment==1.0.2` 使用了 NumPy 1.24 后删除的 `np.int`。
- 已在 `_paper_randaugment()` 中对该官方旧依赖增加 `np.int = int` 兼容映射，
  不改变 RandAugment 策略。
- 服务器 NumPy 1.26.4 下已验证：
  `Resize -> CutoutPIL -> RandAugment -> ToTensor -> CLIP Normalize`
  可正常输出 `[3,224,224]` tensor。
- 当前 GPU1 空闲，可重启 official random；GPU2-7 均被其他任务占用，不启动 semantic
  official 对照，也不触碰其他用户进程。

### 2026-06-24 official-path 三组 3ep 结果

三组实验均完整结束并同步日志、detail JSON 和 score dumps：

```text
A semantic + paper attention:
  mAP/amAP/OF1/CF1 = 84.4317/90.5850/74.5444/70.9225
  P/R/F1 = 0.849/0.665/0.745
  margin gap = 0.1039

B official random:
  mAP/amAP/OF1/CF1 = 86.0550/91.9571/59.0481/51.9978
  P/R/F1 = 0.954/0.428/0.590
  margin gap = 0.1482
  oracle global threshold 0.7, F1 = 0.745

C official semantic:
  mAP/amAP/OF1/CF1 = 88.0259/93.3177/37.9391/28.7707
  P/R/F1 = 0.985/0.235/0.379
  margin gap = 0.1250
  oracle global threshold 0.6, F1 = 0.796
```

对照结论：

- A 对旧 semantic 3ep：`+0.56 mAP/+0.41 amAP/+4.28 OF1/+0.28 CF1`。
  token attention 显著提高 precision，并确认官方聚合不是无效细节。
- B 对 A：`+1.62 mAP/+1.37 amAP`，说明官方 loss、augmentation、optimizer/scheduler
  组合继续改善排序和 margin。
- C 对 B：`+1.97 mAP/+1.36 amAP`。semantic 初始化在官方路径上仍然有效，
  尽管 overall mean margin gap 更小，再次证明 AP 不能只由 mean gap 判断。
- C 对旧 semantic 3ep：`+4.16 mAP/+3.14 amAP`；对旧 semantic 20ep：
  `+3.75 mAP/+2.92 amAP`。仅 3 epoch 已明显超过此前所有 mAP。
- C 距 DDP 论文 VOC B0-C4：last mAP `-2.17`，average mAP `-1.48`。

official semantic 对旧 semantic 3ep 的关键 per-class AP 变化：

```text
chair       34.95 -> 61.61 (+26.66)
car         80.11 -> 92.69 (+12.57)
tvmonitor   75.01 -> 86.01 (+11.00)
pottedplant 68.26 -> 78.13 (+9.87)
diningtable 77.75 -> 84.77 (+7.02)
sofa        71.77 -> 77.44 (+5.67)
person      89.94 -> 95.74 (+5.79)
```

固定阈值解释：

- B/C 使用 official VOC `tau_max=7,gamma=0.2`。在 B0-C4 final task，tau=7 将
  confidence 大幅压向中间，threshold 0.8 导致 recall collapse。
- C 在 threshold 0.6 时已有 `P=0.763,R=0.832,F1=0.796`，说明排序和可校准上限明显
  高于当前主表 F1。
- 对固定 0.8 阈值，`tau≈2.0` 与 tau7/threshold0.6 的 margin 边界近似等价；
  因此下一步优先 eval-only `tau2/gamma0.7` 和 `tau3/gamma0.7`。

### 2026-06-24 official semantic tau2 优化运行脚本

按用户要求，已基于当前最高 mAP 的 `official semantic` 配置新增两个可直接运行的
VOC B0-C4 脚本：

```text
run_voc_ddp_official_semantic_tau2_3ep.sh
run_voc_ddp_official_semantic_tau2_20ep.sh
```

配置策略：

- 保持 official semantic recipe 不变：`paper_attention`、`paper` logit scale、
  `paper_sum` loss、continual optimizer、paper MultiStepLR、paper transform、
  semantic text initialization。
- 只把 PCD 从官方 VOC 风格的 `tau_max=7.0,gamma=0.2` 改为
  `tau_max=2.0,gamma=0.7`。
- 目的不是改排序，而是先修复 fixed-threshold 0.8 下的 confidence 过度压缩问题。

脚本行为：

- 日志写入：
  - `./logs/voc_ddp_official_semantic_tau2_g07_3ep.log`
  - `./logs/voc_ddp_official_semantic_tau2_g07_20ep.log`
- 输出写入：
  - `./output/voc_ddp_official_semantic_tau2_g07_3ep`
  - `./output/voc_ddp_official_semantic_tau2_g07_20ep`
- 均开启 `--store_model` 和 `--ddp_score_dump true`。
- 可通过 `GPU=<id> ./script.sh` 指定显卡。

已完成本地检查：

```text
bash -n run_voc_ddp_official_semantic_tau2_3ep.sh run_voc_ddp_official_semantic_tau2_20ep.sh
python3 -m py_compile main.py multi_lane/*.py multi_lane/configs/*.py multi_lane/continual_datasets/*.py
```

结果：通过。

2026-06-24 追加修复：

- 远程服务器用 `bash run_voc_ddp_official_semantic_tau2_3ep.sh` 启动时，
  `/root/.bashrc` 在 `set -u` 下引用未定义 `PS1`，导致脚本提前退出。
- 已在两个 tau2 脚本中对 `source ~/.bashrc` 前后临时切换 `set +u` / `set -u`，
  仅规避 shell 初始化兼容问题，不改变任何实验配置。
- 已重新运行 `bash -n`，结果通过。

注意：当前本地目录不是 Git 仓库，无法在本地创建实验分支或提交；Git 状态仍以服务器
`/mnt/haoyuan/workspace/multi-lane-main` 为准。

### 2026-06-24 official semantic tau2 3ep 结果分析

已同步并分析：

```text
log:    ./logs/voc_ddp_official_semantic_tau2_g07_3ep.log
output: ./output/voc_ddp_official_semantic_tau2_g07_3ep
ckpt:   ./output/voc_ddp_official_semantic_tau2_g07_3ep/checkpoints.pth
```

最终结果：

```text
task5 mAP/amAP/OF1/CF1 = 88.0259/93.3177/79.4418/78.6858
pred/support = 8420/7632
micro precision/recall/F1 = 0.7572/0.8354/0.7944
oracle global threshold = 0.80, F1 = 0.794
per-class oracle F1 = 0.824, threshold mean = 0.790
```

对比：

```text
official semantic tau7 3ep: 88.0259/93.3177/37.9391/28.7707
official semantic tau2 3ep: 88.0259/93.3177/79.4418/78.6858
delta:                         +0.00/+0.00/+41.50/+49.92

official random tau7 3ep:      86.0550/91.9571/59.0481/51.9978
delta tau2 semantic:            +1.97/+1.36/+20.39/+26.69

paper-attention semantic 3ep:   84.4317/90.5850/74.5444/70.9225
delta tau2 semantic:            +3.59/+2.73/+4.90/+7.76
```

结论：

- `tau2/gamma0.7` 没改变排序，mAP 与 tau7 official semantic 完全一致；
  它只改变 fixed-threshold calibration。
- tau2 主阈值 0.8 的结果几乎复现了 tau7 score dump 中 threshold 0.6 的 oracle 行，
  验证此前“tau≈2 对齐主阈值 0.8”的判断成立。
- 当前已接近 DDP 论文 VOC B0-C4 OF1 `80.8`，但 CF1 仍低约 `5` 点，剩余问题主要在
  类别级 calibration，特别是 `bottle/chair/bicycle/diningtable/sheep/sofa`。

### 2026-06-24 official semantic tau2 20ep 结果分析

已同步并分析：

```text
log:    ./logs/voc_ddp_official_semantic_tau2_g07_20ep.log
output: ./output/voc_ddp_official_semantic_tau2_g07_20ep
```

最终结果：

```text
task5 mAP/amAP/OF1/CF1 = 88.5226/93.4123/72.7760/76.3618
pred/support = 10286/7632
micro precision/recall/F1 = 0.6339/0.8543/0.7278
margin: pos=0.0813, neg=-0.0598, gap=0.1411
global oracle threshold = 0.90, F1 = 0.7584
per-class oracle F1 = 0.805, threshold mean = 0.795
```

关键对比：

```text
official semantic tau2 3ep:  88.0259/93.3177/79.4418/78.6858
official semantic tau2 20ep: 88.5226/93.4123/72.7760/76.3618
delta:                        +0.4967/+0.0946/-6.6658/-2.3240

paper B0-C4:                  90.2/94.8/80.8/76.9
20ep gap:                     -1.68/-1.39/-8.02/-0.54
```

结论：

- 20ep 让 ranking 和 margin 继续改善，但收益不大：mAP 只增加 `0.50`，
  margin gap 从 `0.1250` 增加到 `0.1411`。
- tau2 在 3ep 时校准正好，在 20ep 时偏激进。预测正类从 `8420` 增到 `10286`，
  precision 从 `0.757` 降到 `0.634`，而 recall 仅从 `0.835` 升到 `0.854`。
- 20ep 最佳扫描阈值已经移到 `0.9`，因此下一步先使用现有 checkpoint 做
  eval-only tau `2.5/3/4` 对照，不能把 OF1 下降误判成结构退化。
- mAP 剩余问题集中在困难类和跨任务退化。最终弱类：
  `bottle 61.96`、`chair 61.45`、`sofa 77.13`、`pottedplant 79.00`、
  `diningtable 82.03`。
- 从类别刚学完到 task5，主要 AP 下降：
  `bottle -29.97`、`chair -14.96`、`bicycle -10.53`、`cow -9.03`、
  `diningtable -5.92`。这不是旧 prompt 参数漂移的直接证据，因为 prompts 已冻结；
  更可能是后续 seen-class 评估中类别间分数竞争、任务数据分布和负样本覆盖不足。

### 2026-06-24 最佳 20ep tau2 版本提交与推送

- 分支：`feature/clip-taskCLS-posneg-text-head`
- 提交：`5ac25a8 Align CLIP DDP with official training recipe`
- 已推送：`origin/feature/clip-taskCLS-posneg-text-head`
- 提交包含 paper-aligned DDP 实现、official semantic tau2 3ep/20ep 运行脚本及实验记录。
- `logs/`、`output/`、`checkpoints.pth` 均未进入 Git。
- 服务器工作区仍有无关的 `train_c100.sh` 末尾换行变化，未纳入提交。

### 2026-06-24 创建 EMOTIC DDP tau2 分支

- 从 `feature/clip-taskCLS-posneg-text-head` 的 `01c10fc` 创建
  `feature/emotic-ddp-semantic-tau2`。
- 数据集确认存在于服务器 `./datasets/EMOTIC`，加载参数使用 `--data_path ./datasets`。
- 采用 Split-EMOTIC 默认 alphabetical B5-C3 协议：
  `base_classes=5,num_tasks=8`，共 26 个类别。
- `multi_lane/configs/emotic.py` 的 DDP semantic prompt 默认值改为情感专用前缀：
  positive `a photo of a person clearly feeling`，negative
  `a photo of a person not feeling`。
- 新增 `run_emotic_ddp_official_semantic_tau2_20ep.sh`，完整迁移 VOC 当前最佳
  paper-aligned DDP 20ep tau2 配置，输出独立 log/output/checkpoint/score dump，
  detail HTML/JSON 继续复用同一评估引擎。
- 服务器验证结果：
  - Python 静态编译和脚本 `bash -n` 通过；
  - parser 默认提示与脚本提示一致；
  - train/eval 人物样本数为 `16001/7765`，26 类任务切分为
    `[5,3,3,3,3,3,3,3]`；
  - DDP text/visual prompt shapes 为 `(26,2,16,512)` / `(26,2,16,768)`；
  - positive/negative semantic seeds 不相同；
  - 报告 smoke 成功生成 `.html` 和 `.json` 双文件。

### 2026-06-24 EMOTIC B5-C3 real-data smoke

- 用户确认在 GPU0 运行 1ep smoke。
- 完整配置保持正式 20ep recipe 不变，仅使用 `epochs=1`；B5-C3、batch8、full image、
  paper attention/loss/optimizer/scheduler/transform、semantic emotion prompts、
  PCD tau2/gamma0.7，并保留 checkpoint、score dump、HTML/JSON。
- 独立 tmux：`ddp_emotic_tau2_smoke_gpu0`
- log：`./logs/emotic_ddp_official_semantic_tau2_g07_b5c3_smoke.log`
- output：`./output/emotic_ddp_official_semantic_tau2_g07_b5c3_smoke`
- 用户确认 GPU0 剩余显存足够后，取消等待并立即并行启动；未触碰
  `/mnt/haoyuan/workspace/CODE_DDP` 的现有实验。
- 启动后 GPU0 总占用约 `9.4/24.6GB`，本 smoke 进程约 `5.2GB`；
  task0 首个训练 batch 正常完成，无 OOM。

### 2026-06-24 EMOTIC B5-C3 30ep 正式配置

- 参考对照：
  `emotic_b5c3_alphabetical_valtest_clip_taskCLS_text_bias_lr001563_v1`
- 对齐项：Split-EMOTIC、26 类字母序、B5-C3、full image、val+test、seed0、
  224 输入、8 tasks、每 task 30 epochs、Adam、weight decay 0、相同 detail
  HTML/JSON 指标口径。
- batch 对齐采用 physical batch8、gradient accumulation32、effective batch256；
  避免 class-wise positive/negative visual branches 在 physical batch256 下 OOM。
- DDP 方法专属项保留当前最佳配置：drop_last、paper attention、
  paper summed BCE `*0.03`、continual Adam 配置 LR `0.0059`、paper multistep、
  semantic emotion prompts、PCD tau2/gamma0.7。
- 旧 taskCLS 对照的 batch256、cosine scheduler 和 LR `0.001563` 不直接迁移，
  其中 batch256 通过梯度累积等效实现；cosine scheduler 和 LR `0.001563` 不迁移，
  因为当前最佳结果来自 official DDP 优化协议。
- 修复 `train_one_epoch` 的 accumulation step 边界，并区分 mean loss 与
  official `paper_sum` 的梯度缩放；accumulation1 行为保持不变。
- 正式脚本：`run_emotic_ddp_official_semantic_tau2_30ep.sh`
- tmux：`ddp_emotic_tau2_30ep_gpu0`
- log：`./logs/emotic_ddp_official_semantic_tau2_g07_b5c3_30ep.log`
- output：`./output/emotic_ddp_official_semantic_tau2_g07_b5c3_30ep`
- 首次 tmux 启动在 Python 前退出，launcher log 确认非交互 shell 中
  `/root/.bashrc` 提前 return，`conda` 未定义。EMOTIC 20ep/30ep 脚本已改为直接
  source `/opt/conda/etc/profile.d/conda.sh`，不影响训练参数。
- 第二次启动发现 tmux 继承的 `csc` 环境 deactivate hook 与 `set -u` 不兼容；
  已仅在 `conda activate multilane` 前后临时切换 `set +u/set -u`。
- 修复 shell 初始化后正式实验成功进入 task0 epoch1：
  - accumulation32、pin_mem false、effective optimizer LR `0.0059` 配置均已解析；
  - scheduler 初始化后的实际 LR 为 `0.000590`；
  - 正式实验自身显存峰值约 `4.3GB`；
  - GPU0 三个并行实验总占用约 `15.6/24.6GB`；
  - 未发现 OOM、Traceback、RuntimeError 或 loss NaN。

### 2026-06-25 EMOTIC DDP smoke/30ep 结果分析

两组均完整跑完 8 tasks，HTML/JSON、8 个 score dump 和服务器 checkpoint 均生成。

```text
1ep smoke: mAP/amAP/OF1/CF1 = 29.8272/36.6230/21.8038/9.5456
30ep run:  mAP/amAP/OF1/CF1 = 31.3195/37.8293/25.9253/10.1560
delta:                              +1.4923/+1.2063/+4.1215/+0.6104
```

正式 30ep 与历史对照：

```text
DDP semantic tau2: 31.3195/37.8293/25.9253/10.1560
taskCLS text bias: 31.1848/37.2170/57.2128/22.7483
CLIP patch concat: 32.8635/39.8831/47.0667/20.2515
```

关键判断：

- 30ep effective batch256 与 1ep batch8 的 optimizer update 数接近：
  每 task 约 `30*ceil(num_batches/32)` 对比 smoke 的 `num_batches`，因此两者结果接近
  是合理现象；30ep 的梯度统计更接近历史 batch256 对照。
- DDP 对 taskCLS-text-bias 的 final mAP 仅提高 `0.13`，amAP 提高 `0.61`；
  对普通 CLIP patch baseline 则低 `1.54/2.05`。排序收益不足。
- final threshold0.8 precision/recall/F1 为 `0.754/0.157/0.259`；
  threshold0.5 为 `0.432/0.646/0.518`。tau2 在 EMOTIC 上明显过保守。
- 即使使用 global oracle threshold，OF1 仍比 taskCLS-text-bias 低约 `5.45` 点，
  因此不能把差距全部归因于阈值。
- final raw margin：positive `0.0075`、negative `-0.0210`、gap `0.0285`；
  positive margin >0 rate `64.6%`，negative margin >0 rate `20.3%`。
  26 类中 17 类 positive margin mean <=0，说明 macro/class-wise 分离不足。
- 最弱 AP 包括：Embarrassment `2.12`、Sensitivity `4.47`、Fear `8.49`、
  Surprise `8.57`、Aversion `8.95`、Yearning `11.21`。
- 相对 taskCLS-text-bias，DDP 大幅改善 Affection `+19.84 AP`，并改善
  Confidence `+4.51`、Pleasure `+2.98`；主要下降为 Suffering `-9.08`、
  Disquietment `-6.15`、Doubt/Confusion `-4.89`、Sadness `-3.57`。
- 从类别刚学完到最终评估，早期类 AP 下降主要来自评估样本/负样本分布扩展，
  不是旧 prompt 参数更新：Anticipation `-26.20`、Affection `-13.38`、
  Annoyance `-8.98`。模型参数冻结不保证在新增负样本上的 AP 不变。
### 2026-07-01 EMOTIC test-only 评估入口

- 发现历史 `emotic_b5c3_alphabetical_valtest_clip_vit_b16_patch_v1` 报告使用
  `val+test`。该实验没有保存 checkpoint，因此无法只重跑测试，必须重训才能得到
  对应模型的纯 test 结果。
- 在 EMOTIC CLI 增加 `--emotic_eval_splits`，默认 `val test`，可显式设为 `test`。
- 修复数据构建入口未传递 `emotic_input_mode` 的问题，并把选择的 eval splits 传入
  EMOTIC dataset。
- 新增历史 CLIP patch concat baseline 的纯 test 30ep 脚本，保持 B5-C3、26 类字母序、
  batch256、seed0、full image 等训练配置不变，新增 checkpoint 保存。
- 预期产物为独立 log、checkpoint、class order JSON、逐类逐任务 HTML/JSON。
- 用户确认历史代码位于 `feature/clip-vit-b16`。已从 `0b59138` 建立独立 worktree
  `/mnt/haoyuan/workspace/multi-lane-main-test-only` 和分支
  `fix/emotic-test-only-clip-vit-b16`，没有切换或污染当前 DDP 工作区。
- 实测 eval 样本数为 val `2397`、test `5368`、val+test `7765`；test-only 仍为
  26 类字母序及 B5-C3 八任务。
- 纯 test 30ep 正式实验已在 GPU1、tmux `emotic_clip_b16_testonly_30ep` 启动。
  task0 前两轮训练指标与历史 val+test 日志逐项一致，验证训练协议未改变；GPU1
  峰值约 8.2GB，无 OOM。
- B5-C3 纯 test 已完成，final `29.9174/36.6938/45.5877/19.5187`，耗时 `36:01`。
- 旧 upper bound 配置核对为 joint training：`dataset=EMOTIC`、1 task、26 base classes、
  30 epochs、batch256、CLIP patch concat；旧实验 `store_model=False`，因此纯 test 必须
  重训。
- 新增 upper-bound test-only 脚本，在 GPU0/tmux `emotic_upper_testonly_gpu0` 启动。
  Namespace 已确认 `emotic_eval_splits=['test']`，首轮训练数值与旧 val+test upper
  bound 一致，预计约 14–16 分钟完成。

### 2026-08-11 本地/服务器独立 Git 工作树迁移

- 只读审计确认服务器主工作树原分支为 `fix/emotic-test-only-eval@b984688`；该分支没有
  upstream，但 HEAD 已存在于 `origin/feature/emotic-ddp-semantic-tau2`，没有未推送的
  普通提交。服务器原有三个 stash 均为仅存于服务器的 WIP。
- 审计确认额外 worktree `/mnt/haoyuan/workspace/multi-lane-main-test-only` 位于
  `fix/emotic-test-only-clip-vit-b16@0b59138`，包含两处代码修改、两个未跟踪运行脚本和
  指向主数据集目录的符号链接；迁移期间未修改该 worktree。
- 迁移前完整备份位于
  `/mnt/haoyuan/workspace/git-migration-backups/multi-lane-main-20260811-1145/`：包含经
  `git bundle verify` 验证的全引用 bundle、两个 worktree 的 binary patch、状态清单、
  stash 清单、未跟踪 PNG/脚本副本及 SHA-256 校验清单。大型数据、日志、output 和权重
  未复制或纳入 Git。
- 创建并推送安全分支 `backup/pre-local-git-migration-20260811-1145@b984688`，随后将
  服务器主工作树迁移前改动保存到命名 stash `7d0366b`，并正常切换到
  `feature/clip-vit-b16@0b59138`。
- 本地原目录已执行 `git init`，添加相同 origin 并 fetch；使用 mixed 基线识别出的修改
  与服务器备份 patch 及 PNG SHA-256 完全一致。本地迁移前改动保存到命名 stash
  `a9a4ef5`，`.idea/` 和 `.DS_Store` 写入本地 `.git/info/exclude`。
- 从 `feature/clip-vit-b16@0b59138` 创建并推送
  `fix/independent-git-worktrees`。本地和服务器主工作树均跟踪该远端分支，Git 元数据
  完全独立；PyCharm Automatic Upload 已关闭。
- 本次迁移未运行训练或模型测试；验证范围为 Git 引用、远端提交、stash/patch 备份、
  两端 HEAD/upstream、工作树状态和文件校验和。
- 用户已确认将 `.gitignore` 和四份迁移上下文文档提交并推送到
  `fix/independent-git-worktrees`，再由服务器使用 `git pull --ff-only` 同步。

## 2026-09-01：同步并分析layer1 ASL局部正式test

- 确认服务器已无本批runner，8个目录均包含config、task metrics、training history和
  complete seed summary；服务器实验worktree保持clean`94f3327`。
- 结果和日志已打包同步到本地，不含checkpoint；archive两端SHA-256均为
  `c8258d3215747c4dfd7abc30c35c004e6b9196ea230d394e1a8c2ae71f665691`。
- 锚点ASL 9.8/0/0.05 final/average mAP为`32.5365/39.1445`，且8个task mAP逐项第一。
  其余7组final mAP为`31.6761--32.1476`，没有新冠军。
- gamma-pos1在task3共跳过11次AMP optimizer update；其余7组skipped0。由于该组final
  mAP仍低锚点`0.3889`，不补FP32，也不扩大gamma-pos。
- 阶段二ASL局部搜索正式收口。阶段三/四尚未启动；它们需要新增按task bottleneck和
  Adapter专属weight decay入口，并在用户确认提交推送后才能按Git流程部署服务器。

## 2026-09-01：实现阶段三/四并行实验入口

- 用户确认运行阶段三和阶段四，创建`exp/emotic-image-token-stage34`实验分支。
- `adapter.py/model.py/runner.py/smoke.py`新增每task bottleneck、Adapter-only weight decay、
  逐task参数统计及GPU smoke参数；优化器仍保持selectors/prompts使用全局weight decay、head为0，
  Adapter单独使用新值。
- 修复潜在对照混杂：非统一task0容量构造后，显式推进到uniform b32参考RNG位置，使后续task
  Adapter初始化不受task0形状影响；增加对应相等性测试。
- 新增单组正式入口和8卡launcher。11组同时启动，GPU0--2各两组、GPU3--7各一组；launcher
  启动前要求8卡连续两次至少12GB空闲，全部无checkpoint，结果写外部benchmark目录，日志写`logs/`。
- shell语法、Python静态编译和`git diff --check`通过。本地系统Python缺少NumPy，完整单元测试
  留待服务器`ddp`环境在部署后执行。

## 2026-09-01：部署并启动阶段三/四共11组正式test

- 提交`8e56b8a Add taskwise Adapter stage 3 and 4 search`已推送到
  `origin/exp/emotic-image-token-stage34`。服务器先审计全部worktree，再创建独立clean worktree
  `/mnt/haoyuan/workspace/multi-lane-main-stage34`，未切换ASL、primary或test-only工作树。
- Automatic Upload把本次代码和脚本也写入服务器primary；已把3份文档和7个代码/脚本逐文件
  归档到`/mnt/haoyuan/workspace/git-sync-backup-stage34-deploy-docs-20260901-ooz0O8`，然后恢复primary
  clean。上传代码归档SHA-256为
  `0a843bfc3a5be08372c9006c6c8d72e3d155fef37ce95af6b7694a2033b38522`。
- 服务器`ddp`环境21项完整单元测试通过；uniform b32和task0-b24混合容量的真实CLIP
  AMP/TF32-on Adapter-ASL GPU smoke均通过，trainable参数分别为739130/726834。
- batch`image_token_asl_layer1_stage34_formal_seed0_20260901_203100`已在tmux
  `image_token_stage34_20260901_203100`启动。11组config全部生成且逐字段核验正确，均记录
  clean commit`8e56b8a`。GPU0--2双进程约4.2--4.6GB，GPU3--7单进程约2.1GB。
- 11组已到task0 epoch4--5，每epoch84 steps、skipped0，日志无OOM、non-finite、Traceback或
  RuntimeError。当前让实验继续运行，不持续盯跑；结束后只同步JSON与日志，不下载checkpoint。

## 2026-09-01：同步并分析阶段三/四结果

- 11/11组完成，launcher退出码均为0；每组240 epochs、13950 optimizer updates、skipped0，
  无OOM、non-finite、Traceback、RuntimeError或checkpoint目录。
- 小结果、manifest、状态与日志已同步本地；2.5MB解压目录中的archive两端SHA-256均为
  `bde0e9746985cb74751cc946332b8ada3e823401a7ea5bb1db732def30fcecfd`。
- 阶段三b24/b28在task0有正收益，但从task1开始整体转负，final mAP为`31.9938/32.0368`。
  因后续Adapter RNG已严格对齐锚点，结论指向selectors/prompts复制造成的持续路径差异。
- 阶段四冠军仍为LR0.0125/WD0的`32.5365`。LR0.015/WD1e-5达到`32.5023`，只低`0.0343`，
  同时获得本批最高average mAP`39.6697`和cF1`33.1460`；task0--6均高、task7仅低`0.0343`。
- 下一方向收缩到LR0.015/WD1e-5附近的窄网格；不继续task0小容量或全局weight decay扩展。

## 2026-09-01：准备统一LR×Adapter WD局部直接test

- 用户将下一阶段从validation-only改为直接held-out test，并接受其仅为exploratory结论。
- 创建`exp/emotic-image-token-global-lr-wd`，新增9组8卡launcher；GPU0承载锚点和一组候选，
  GPU1--7各一组。
- 候选实际主模型LR为`0.014/0.0145/0.015/0.0155`，对应source LR
  `0.056/0.058/0.060/0.062`；Adapter WD为`3e-6/1e-5`。所有task使用同一组合，保持未知未来
  增量数据设定，不使用按task手调参数。
- 固定seed0、8 tasks×30 epochs、batch64、Image-token layer1/b32、Adapter LR4e-4、
  scale0.1/ReLU、主模型BCE + Adapter ASL9.8/0/0.05、CLIP normalization、crop0.05、
  AMP/TF32 on、无checkpoint。
- launcher与上下文已提交推送为`4b45dd9`；服务器创建clean独立worktree并通过21项单元测试。
- Automatic Upload副本备份位于
  `/mnt/haoyuan/workspace/git-sync-backup-global-lr-wd-deploy-20260901-RsLHVP`，primary恢复clean。
- 8卡当前各被其他任务占用约19GB，未发现本项目runner。已在tmux
  `image_token_global_lr_wd_20260901_224909`挂起自动等待；batch ID为
  `image_token_asl_layer1_global_lr_wd_formal_seed0_20260901_224909`。每30秒检查一次，要求
  全部GPU连续两次至少12GB空闲后再启动，不停止或抢占现有进程。

## 2026-09-02：同步全局LR×Adapter WD首批8组并补跑资源失败组

- 9组launcher已经运行；其中8组完整产出`seed_summary.json`，每组240 epochs、13950 updates、
  skipped0。LR0.0155/WD1e-5原运行在task6开始时OOM，日志显示GPU0仅剩16.62MiB，属于外部
  GPU进程临时占用引发的资源碰撞，并非loss非有限或模型容量超限。
- GPU释放后，在GPU1以完全相同配置从task0重新补跑，run ID为
  `image_token_asl_layer1_global_lr_wd_formal_seed0_20260901_224909_lr0155_wd1e5_retry1`，tmux为
  `image_token_global_lr_wd_retry1_20260902`。启动后约占2.1GB，尚余约22GB，首4轮正常。
- 已同步8组完整JSON、原launcher日志和失败诊断日志到本地，不含checkpoint。压缩包两端
  SHA-256均为`4be9b24748df8dc32f3a4759b31157b1e44b2384b1e3c690f43b6372234356b4`。
- 暂时排名仍由LR0.0125/WD0锚点`32.5365`领先；LR0.015/WD1e-5为`32.5023`，差`0.0343`，
  但average mAP从`39.1445`升到`39.6697`，cF1从`32.5756`升到`33.1460`，oF1从
  `49.3827`升到`49.5592`。其余6个候选final mAP均不超过`32.3674`。
- 在三个已成对完成的LR点上，WD1e-5相对WD3e-6的final mAP分别提高`0.2662/0.0725/0.1348`，
  average mAP分别提高`0.2588/0.3571/0.5826`，说明较强的候选WD方向一致优于3e-6；但主模型
  LR收益在0.015附近才出现，非简单单调关系。

## 2026-09-02：完成全局LR×Adapter WD最终9组分析

- GPU1 clean retry完整结束，状态complete，240 epochs、13950 optimizer updates、skipped0；tmux与
  runner均已退出。run记录clean`4b45dd9`，配置与原失败组一致。
- LR0.0155/WD1e-5补跑final/average mAP为`31.8789/39.2960`，相对冠军final下降`0.6576`；
  task5/6/7分别下降`0.0223/0.5944/0.6576`，说明LR0.0155已越过有效区域上界。
- 最终冠军仍是LR0.0125/WD0的`32.5365`。LR0.015/WD1e-5以`32.5023`第二，虽提高average
  mAP和F1，但没有满足用户以final mAP为主的替换条件。
- WD1e-5相对3e-6在LR0.014/0.0145/0.015分别提高final mAP`0.2662/0.0725/0.1348`，到
  LR0.0155反而下降`0.1775`，确认LR与WD存在窄区间交互，停止继续微调二者。
- 最终小结果包已同步本地，archive两端SHA-256均为
  `724611f09c4df5501257b92238790cb4309074571828c692eec09862767a2fba`，不含checkpoint。
  最终分析写入`output/emotic_track_a_image_token_global_lr_wd_formal/20260901_224909/analysis.md`。

## 2026-09-02：实现固定预算、Adapter输出正则与可学习gate

- 从`4b45dd9`创建`exp/emotic-image-token-training-mechanisms`，保留已更新但尚未提交的三份上下文
  文档。固定gate/无正则/epoch预算保持旧训练数学路径，作为同批control复现`32.5365`。
- runner新增`--optimizer-updates-per-task`：每task按成功GradScaler/optimizer step精确停止，跳步不计
  入预算；DataLoader按需重新shuffle循环，cosine scheduler逐成功step推进。config记录预算模式、
  每task目标和scheduler语义，summary记录实际data cycles与总成功updates。
- Image-token Adapter新增两种可微输出度量：scaled residual/frozen token二范数比、adapted/frozen
  token cosine distance。正则只加入Adapter ASL分支，主模型selectors/prompts/head仍只接收BCE梯度。
  每task用最初30个成功updates进行无正则量级校准，之后固定权重，避免zero-init早期除以极小量造成
  梯度爆炸。
- 新增按task独立的sigmoid residual gate。gate作为对应task Adapter optimizer参数，激活新task时
  仅当前gate可训练；旧gate及旧Adapter冻结。固定模式不新增参数，learnable模式每task仅增加1参数。
- 新增固定预算精确停止、校准权重、辅助度量、gate初始化/冻结/参数统计单元测试；GPU smoke增加正则
  和gate入口。新增单组正式脚本与18组8卡launcher，外部结果目录不保存checkpoint。
- 本地`py_compile`、两个shell的`bash -n`、18组数组长度和`git diff --check`通过。本地完整测试因系统
  Python缺少Torch/NumPy无法执行，这是环境缺失而非测试失败；部署后必须在服务器`ddp`环境跑完整套件。
- 提交`2cafb04 Add Image-token Adapter training mechanism search`已推送。Automatic Upload写入primary的
  8个受控文件和2个未跟踪脚本已备份到
  `/mnt/haoyuan/workspace/git-sync-backup-training-mechanisms-deploy-20260902-jsBiUR`并逐路径恢复；primary
  clean，test-only原有改动未触碰。
- 服务器从远端创建clean独立worktree`/mnt/haoyuan/workspace/multi-lane-main-training-mechanisms`，HEAD、
  upstream均为`exp/emotic-image-token-training-mechanisms@2cafb04`。
- 服务器`ddp`环境完整50项单元测试全部通过。真实ViT-B/16 AMP/TF32-on GPU smoke覆盖control、
  residual_ratio10%、feature_cosine10%和learnable gate0.1，均确认主模型/Adapter梯度隔离、冻结视觉塔、
  concat inference与有限梯度；固定模式trainable739130，gate模式739131。
- 正式18组batch ID预定为
  `image_token_asl_layer1_training_mechanisms_formal_seed0_20260902_150731`。启动前仍需确认8卡连续两次
  至少18GB空闲；launcher随后一次并行启动全部配置，不保存checkpoint。
- 验证记录follow-up提交`5505a36`已推送并在服务器实验worktree`git pull --ff-only`。Automatic
  Upload再次写入primary的三份文档已备份到
  `/mnt/haoyuan/workspace/git-sync-backup-training-mechanisms-validation-docs-20260902-FMyt8a`并恢复clean。
- 8卡启动前均余23.6GB以上，launcher连续两次通过18GB门槛后在tmux
  `image_token_training_mechanisms_20260902_150731`原子启动18组。run目录与config均为18/18；GPU0/1
  各3组、其余每卡2组，峰值初始占用约6.7GB，无资源冲突。
- 18份config均记录clean`5505a36`、seed0/test/no-checkpoint、main LR0.0125、Adapter LR4e-4/WD0、
  layer1/b32、BCE+Adapter-ASL、AMP/TF32。预算分布为epochs11组/updates7组，updates值精确为
  `900--2700`；正则6组与gate4组字段、每task参数49952/49953均正确。
- control task0 cycle1--5与历史冠军loss、LR和Adapter loss逐项一致。六个正则组在30个成功updates
  后均生成非零固定权重；task0首cycle的1%/3%/10% residual权重为
  `15.7632/47.2897/157.6324`，cosine为`31.5044/94.5132/315.0440`，验证校准比例正确。
- 当前全部日志无OOM、non-finite、FloatingPointError、RuntimeError或Traceback，首轮skipped0。
  让实验继续运行，结束后只同步JSON、manifest、launcher status和日志，不下载checkpoint。

## 2026-09-02：同步并分析训练机制三阶段18组结果

- tmux与18个runner均已退出，batch status complete，18个launcher exit code全部为0；18份config和
  complete seed summary齐全。所有运行skipped0、无OOM/non-finite/Traceback/RuntimeError，且没有
  checkpoint目录。
- 7个固定预算组总成功updates分别精确为`7200/9600/12000/14400/16800/19200/21600`；control、
  6个正则组和4个gate组均为240 cycles、13950 updates，协议完整性通过。
- 阶段一control继续以`32.5365/39.1445`领先。固定updates最佳1800为
  `30.8757/38.2894`，final下降`1.6608`；其他固定预算下降`1.8004--2.1743`。
- 阶段二最佳final为residual1%的`32.0751`，下降`0.4614`；cosine最佳为10%的`32.0490`，
  下降`0.4875`。所有正则都压低task5--7和task6，没有稳定性换取final收益。
- 阶段三gate init0.05最接近，final/average为`32.3397/39.0774`，低control`0.1969/0.0671`；
  cF1提高`0.0271`、forgetting改善`0.0868`，但不符合用户final mAP主目标。最终8个gate为
  `0.0696/0.0720/0.0570/0.0860/0.0688/0.0689/0.0550/0.0633`。
- 三个机制各自最佳均为负收益，因此不补组合实验。保留30 epochs、fixed scale0.1、无输出正则、
  LR0.0125/Adapter WD0冠军；关闭固定updates、输出正则与learnable gate路线。
- 结果JSON、manifest、launcher status和日志已同步本地。860KB压缩包两端SHA-256均为
  `fc051087a60a293ae06824396c7981c8cbeaeb9f04a24d0cd1226981a81c003a`，不含checkpoint。

## 2026-09-02：实现8组统一epoch正式test搜索

- 从`exp/emotic-image-token-training-mechanisms@5505a36`创建
  `exp/emotic-image-token-epoch-search`，保留上一批已更新但未提交的三份上下文文档。
- 新增`run_multilane_track_a_image_token_epoch_search_formal.sh`，只把`--epochs`暴露为严格正整数，
  其余训练参数精确固定为当前single1 b32冠军；每组使用独立输出根和日志，不保存checkpoint。
- 新增`launch_multilane_track_a_image_token_epoch_search_formal_8gpu.sh`，8卡分别运行
  `18/22/26/30/34/38/42/48` epochs，启动前要求8卡连续两次至少18GB空闲，生成manifest与逐组
  exit code，并在全部成功后自动调用严格汇总器。
- 新增`multi_lane.track_a.summarize_image_token_epoch_search`，核验完整网格、clean Git、共同
  commit/tree、固定协议、task/epoch/update/skipped/checkpoint完整性；输出final/average/late-task/
  task6/F1/forgetting排名及相对30-epoch锚点变化，并按预声明规则给出refinement。
- 新增3项单元测试，覆盖内部34-epoch赢家应建议`31/32/33/35/36/37`、30-epoch赢家应停止搜索、
  以及batch size协议漂移必须拒绝。下一步先完成本地静态检查，再提交推送并在服务器ddp环境运行
  完整单元测试；通过后才启动8组正式实验。
- 实现提交`7449b30 Add Image-token Adapter epoch search`已推送。Automatic Upload写入primary的
  7个文件已逐项备份至`/mnt/haoyuan/workspace/git-sync-backup-epoch-search-deploy-20260902-BmmkzK`
  并恢复primary clean；test-only原有修改未触碰。
- 服务器新建独立clean worktree`/mnt/haoyuan/workspace/multi-lane-main-epoch-search`，HEAD/upstream均为
  `exp/emotic-image-token-epoch-search@7449b30`。ddp环境53项完整单元测试通过；GPU0真实CLIP
  Image-token layer1/b32、Adapter-ASL、AMP/TF32 smoke通过，trainable739130、冻结视觉塔无梯度、
  初始零残差max logit差`7.63e-05`。8卡当前均余23.6GB以上，可进入正式启动。
- 验证记录已提交推送为`7091da6`，服务器实验worktree使用`git pull --ff-only`同步并保持clean。
  Automatic Upload写入primary的三份文档已备份至
  `/mnt/haoyuan/workspace/git-sync-backup-epoch-search-validation-docs-20260902-afQHL2`并恢复；test-only未触碰。
- batch`image_token_asl_layer1_epoch_search_formal_seed0_20260902_171919`已在tmux
  `image_token_epoch_search_20260902_171919`启动。8卡连续两次至少23.6GB空闲后，一卡一组运行
  epoch18/22/26/30/34/38/42/48；8份config均为clean`7091da6`、seed0/test/batch64、冠军结构、
  AMP/TF32 on、no-checkpoint，除epochs外字段一致。
- 八组task0 cycle1均完成84 optimizer steps、skipped0，loss`0.61478711`、Adapter ASL
  `0.02839343`完全相同；每组GPU约占1.99--2.07GB，仍余约22GB。日志扫描无OOM/non-finite/
  FloatingPointError/RuntimeError/Traceback，当前继续运行且不启动其他batch。

## 2026-09-02：同步并分析统一epoch搜索

- tmux与runner均已结束；batch status complete、8份seed summary和8个exit code齐全，exit code全0。
  严格汇总确认所有run同一clean`7091da6`、task0--7完整、总epochs和updates与声明epoch精确对应、
  skipped0、无checkpoint；日志无OOM/non-finite/Traceback/RuntimeError。
- 30 epochs精确复现历史冠军final/average mAP`32.5365/39.1445`并排名第一。26 epochs第二，
  final`32.3681`低`0.1684`，average`39.1940`高`0.0495`；其提升集中于task0--4，task5--7
  分别低`0.0619/0.1539/0.1684`，不满足用户final mAP目标。
- 34/38/42/48 epochs final分别为`31.9376/31.8459/31.9648/31.5501`。34与48相对30在8个
  task全部退化；48的task6/final低`1.0287/0.9864`，而多数末轮训练loss更低，属于延长训练后的
  过拟合/泛化下降，不是优化不足。
- 按预声明规则，30保持第一即停止epoch搜索，不运行31--33或27--29。下一步固定30 epochs，进入
  对所有task统一的scheduler模式搜索；若仍无冠军，再转full image + person crop双视图。
- JSON、严格汇总、manifest、launcher status与原始日志已同步本地，压缩包两端SHA-256均为
  `460890c5b44eb2788f2254b333a3d3376e3df6a310cbc18431065537d2632f30`，不含checkpoint。

## 2026-09-02：实现8组统一scheduler搜索

- 从`exp/emotic-image-token-epoch-search@4e8616d`创建
  `exp/emotic-image-token-scheduler-search`，保留已同步epoch结果与三份待提交上下文更新。
- `runner.py`新增`cosine/linear/constant/multistep`模式、相对min LR、warmup比例、multistep比例/
  gamma入口。历史无warmup/min cosine继续走原生PyTorch路径；其他模式用共同relative multiplier
  同步缩放主模型LR0.0125和Adapter LR4e-4。
- warmup定义为30 epochs下前2/3 epochs从`1/W`线性达到基础LR，再进入余下周期的cosine-to-zero；
  multistep里程碑为ceil(30×0.6/0.85)=18/26，gamma0.1。config记录模式、比例、实际warmup epochs、
  milestone比例/epoch、gamma与step unit。
- 新增4项scheduler数学测试，覆盖relative min对所有parameter group、2/3 epoch warmup、linear/
  constant/multistep端点和非法组合拒绝；新增完整scheduler搜索汇总器3项测试，覆盖赢家选择、锚点
  收口以及逐epoch LR漂移拒绝。
- 新增正式单组runner与一组一卡8-GPU launcher；所有run固定30 epochs和single1 b32冠军参数，结束后
  自动严格核验240 epochs、13950 updates、skipped0、clean共同commit、no-checkpoint和四条LR轨迹。
- 本地Python编译、shell语法和diff检查已通过；完整Torch单测需提交推送后在服务器ddp环境执行，
  通过并完成8种代表性scheduler轨迹smoke后才启动正式实验。
- 实现提交`58eb233 Add Image-token Adapter scheduler search`已推送。Automatic Upload写入primary的
  9个受控文件已逐项备份至`/mnt/haoyuan/workspace/git-sync-backup-scheduler-search-deploy-20260902-H8IHWD`
  并恢复primary clean；epoch工作树clean、test-only历史修改未触碰。
- 服务器新建独立clean worktree`/mnt/haoyuan/workspace/multi-lane-main-scheduler-search`，HEAD/upstream
  均为`58eb233`。ddp环境60项完整单元测试全部通过。
- 8种30-epoch实际LR轨迹审计通过：anchor最终主/Adapter LR均为0；min1%最终为
  `1.25e-4/4e-6`，min10%为`1.25e-3/4e-5`；warmup5%首轮为基础LR的1/2，warmup10%前3轮
  为1/3、2/3、1；linear最终0，constant全程不变，multistep在18/26轮后为0.1/0.01倍。
- GPU0真实CLIP Image-token layer1/b32、Adapter-ASL、AMP/TF32 smoke通过，trainable739130、
  frozen视觉塔无梯度、初始零残差logit最大差`3.05e-05`。当前8卡均余23.6GB以上，可正式启动。
- 验证记录提交`7337f96`已推送，服务器scheduler工作树使用`git pull --ff-only`同步并保持clean。
  Automatic Upload写入primary的三份文档备份至
  `/mnt/haoyuan/workspace/git-sync-backup-scheduler-search-validation-docs-20260902-1jhTrQ`并恢复clean。
- batch`image_token_asl_layer1_scheduler_search_formal_seed0_20260902_185259`已在tmux
  `image_token_scheduler_search_20260902_185259`启动。8卡连续两次至少23.6GB空闲后，一卡一组
  原子启动；8份config均为clean`7337f96`，scheduler模式/min/warmup/warmup epochs/milestone/gamma
  字段逐组正确，其他协议一致。
- 非warmup六组task0 cycle1完全复现锚点loss`0.61478711`、Adapter loss`0.02839343`、LR0.0125；
  warmup5%/10%首轮LR分别为0.00625/0.00416667，loss相应为0.62027323/0.62566431。八组均84
  steps、skipped0；每卡约2.0GB，日志无OOM/non-finite/RuntimeError/Traceback，当前继续运行。

## 2026-09-03：同步并分析统一scheduler搜索

- tmux和runner均结束；batch status complete、8份seed summary和8个exit code齐全，exit code全0。
  严格汇总核验clean共同`7337f96`、每组240 epochs/13950 updates/skipped0、逐task逐epoch主模型/
  Adapter current/next LR轨迹和no-checkpoint；日志无OOM/non-finite/Traceback/RuntimeError。
- 历史cosine锚点精确复现final/average mAP`32.5365/39.1445`并保持第一。multistep第二为
  `32.3170/39.5518`，final低`0.2196`但average高`0.4074`；linear第三final`32.2498`。
- multistep相对anchor在task0--5提高`1.0186/0.8246/0.5947/0.4725/0.3237/0.3190`，task6/7
  转为`-0.0747/-0.2196`。同一epoch18/26里程碑让大task获得大量高LR steps，而task6只获得约
  180次高LR更新，解释其后期回落；final Suffering AP低`9.245`是主要类别交换之一。
- cosine warmup5%/10%、min10%/1%、constant分别低anchor
  `0.5607/0.9827/0.5662/0.6372/0.8466`。constant训练loss更低但test更差，尾部高LR造成过拟合；
  warmup压低zero-init Adapter早期更新且剩余30-epoch预算不能补偿。
- 原cosine继续作为冠军scheduler。按预声明规则停止单视图scheduler搜索，下一阶段转full image +
  person crop双视图融合，不再继续微调min LR、warmup或multistep。
- JSON、严格汇总、manifest、launcher status和日志已同步本地；小包两端SHA-256均为
  `d9d78f47ebfe5a74d1866a1d8e795043da070fb55a3940b16637803ea88e90c9`，无checkpoint。

## 2026-09-03：实现layer1冠军的person-only正式对照

- 从`d7e9434`创建`exp/emotic-person-only-layer1`，保留此前尚未提交的scheduler结果文档。
- EMOTIC person crop新增可配置bbox margin，按bbox宽高分别向四边扩展并裁到图像边界；默认0保证
  历史命令不变。本轮固定margin0.15，避免紧框丢失少量邻近上下文。
- runner新增`--person-crop-margin`合法性检查、数据集透传和config记录；新增3项单测覆盖零margin、
  扩展后边界裁切和无效bbox回退。
- 新增`run_multilane_track_a_person_only_formal.sh`：除输入为person crop、margin0.15、训练crop
  scale0.70--1.0外，严格固定当前32.5365冠军训练协议；seed0完整8-task held-out test，关闭checkpoint。
- 本地`git diff --check`、shell语法和Python静态编译通过；macOS系统Python缺少Pillow，完整单测需在
  服务器ddp环境运行。
- 用户确认后提交并推送`d0f8e81`。Automatic Upload同时写入服务器主工作树7个本次文件；逐文件
  SHA-256与本地一致后备份到`/mnt/haoyuan/workspace/git-sync-backup-person-only-IZ5eEXJ0`并恢复
  主工作树clean，没有触碰test-only工作树。
- 新建服务器独立worktree`/mnt/haoyuan/workspace/multi-lane-main-person-only`，HEAD为clean
  `d0f8e81`。服务器ddp环境完整63项单测全部通过；真实数据检查得到train/val/test人物样本数
  `16001/2397/5368`、输入`3x224x224`且有限。
- GPU0真实CLIP Image-token layer1/b32、Adapter-ASL、AMP/TF32 smoke通过：trainable739130，
  max initial difference `6.1035e-05`，冻结视觉塔、梯度路由和concat推理正常。
- 正式run`person_only_layer1_b32_asl_formal_seed0_20260903_121738`在tmux
  `multilane_person_only_s0_20260903_121738`的GPU0启动。输出位于
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_person_only_formal_v0.1/`；config记录clean
  `d0f8e81`及全部预声明参数。前4个epoch每轮84 steps、skipped0，GPU约2.4GB，无异常，继续运行。

## 2026-09-03：同步并分析person-only正式结果

- tmux与runner已结束，外部exit code为0；config/task_metrics/training_history/seed_summary和日志齐全，
  240 epochs、13,950 updates、全部skipped0，日志无OOM/non-finite/Traceback/RuntimeError，无checkpoint。
- 小结果已同步到`output/emotic_track_a_person_only_formal/20260903_121738/`并逐文件SHA-256与服务器一致。
- person-only final/average mAP为`28.7815/35.2444`，比full冠军低`3.7550/3.9001`；final cF1/oF1
  低`1.6732/2.3651`。forgetting仅改善0.0380，但因整条曲线更低，不构成有效收益。
- task0--7 mAP分别低`5.3958/4.6038/3.3542/3.2191/3.4181/3.3758/4.0789/3.7550`。
  最终26类AP无一超过full；task6新类Sadness/Sensitivity/Suffering在引入时分别低
  `14.5821/1.1381/11.5128`，当前crop没有修复task6。
- test数据包含5,368人物样本、3,682唯一图；2,923样本来自1,237张多人物图，其中1,185张具有
  不同人物target。人物身份歧义存在，但bbox绝对长宽比中位数1.561、54.14%>1.5、27.96%>2，
  当前Resize+CenterCrop和方形RandomResizedCrop会严重截断细长人体，是person view的重要混杂因素。
- 结论：拒绝当前person-only替代full；如继续双视图，先做body-preserving letterbox并保存逐样本
  validation scores，同批full锚点与person校正分支只在validation离线融合，超过full才进入test。
- 详细报告：`output/emotic_track_a_person_only_formal/20260903_121738/analysis.md`。
- 32KB小结果包不含checkpoint，SHA-256为
  `15e79e5f9dc3f33500b09d65e115b96e21c85608fd420ba16547d611cc150f6a`。

## 2026-09-03：实现body-preserving双视图validation融合诊断

- 从person-only结果分支创建`exp/emotic-dual-view-validation-fusion`，保留尚未提交的person结果文档。
- EMOTIC为每个标注人物新增与视图无关的稳定sample ID；LabelView可仅在报告阶段携带ID，训练接口仍
  保持`(image,target)`，因此不会改变历史训练路径或DataLoader随机轨迹。
- runner新增`PadToSquare`与显式person transform模式。`legacy_crop`默认保持旧行为；`letterbox`在
  bbox+margin后用CLIP均值padding成正方形再bicubic resize到224，训练只做水平翻转与低强度、低概率
  ColorJitter，不包含RandomResizedCrop，验证完全确定性且保留完整人体。
- 新增`--save-evaluation-scores`，硬性限定`reporting_split=val`；每个task保存压缩NPZ中的稳定ID、
  logits和targets，不导出test scores。离线融合器验证两run公共协议、ID集合、targets、finite数值和
  anchor指标重算，然后搜索logit/probability两种全局融合的alpha 0--1（步长0.05）。
- 新增两卡并行启动脚本，固定GPU0 full anchor、GPU1 corrected person，均为冠军训练协议的seed0完整
  8-task validation-only、无checkpoint；两run成功后自动产生`fusion_summary.json`和是否进入test决策。
- 新增测试覆盖sample ID、LabelView、letterbox像素保留与CLIP fill、无RandomResizedCrop、score dump
  ID重排、融合端点及完整8-task anchor重算。Python静态编译、shell语法和diff检查已通过；完整测试需
  服务器ddp环境。代码未提交，实验未运行。
- Automatic Upload把3份文档、2个源码文件和4个新增文件写入服务器主工作树。9个SHA-256与本地
  完全一致后备份到`/mnt/haoyuan/workspace/git-sync-backup-dual-view-code-8ULK5BSO`；新增文件使用
  可恢复移动、已跟踪文件从HEAD恢复，服务器主工作树重新clean。
- 用户确认提交并推送当前双视图分支，要求服务器创建独立worktree并依次运行完整单测、真实数据/
  score-dump smoke和Adapter GPU smoke；全部通过后在GPU0/1启动full/person两组完整validation并
  自动融合。用户同时授权以后对其已要求启动的实验不再重复审批；授权边界已写入`AGENTS.md`。
- 实现与上下文以`6ab53c8 Add dual-view validation fusion diagnostics`提交并推送。Automatic Upload
  写入服务器主工作树的4份文档已限定范围备份到
  `/mnt/haoyuan/workspace/git-sync-backup-dual-view-authorization-X0hW0zB0`并恢复clean，未触碰test-only。
- 新建clean服务器worktree`/mnt/haoyuan/workspace/multi-lane-main-dual-view@6ab53c8`。ddp环境完整
  70项单元测试通过；真实EMOTIC val smoke确认full/person共2,397个完全对齐且唯一的sample ID，
  两视图张量均为3x224x224且有限，NPZ score dump写入、ID重排和读回通过。
- GPU0真实ViT-B/16 Image-token layer1/b32、fixed scale0.1、independent、main BCE + Adapter ASL、
  AMP/TF32 smoke通过，trainable参数739,130、梯度有限。
- batch`image_token_layer1_full_person_letterbox_val_seed0_20260903_134720`已在tmux
  `multilane_dual_view_val_20260903_134720`启动。GPU0跑full anchor、GPU1跑person letterbox；两份
  clean config逐字段核验通过。task0第1轮均84 steps/skipped0，每卡显存约2.4GB/2.0GB，错误扫描为空。
  launcher将在两组完整8-task validation结束后自动执行alpha步长0.05的logit/probability融合。
- batch现已完整结束：两组exit0、各240 epochs/13,950 updates/skipped0、8个task和8份score dump齐全，
  日志错误扫描为空且没有checkpoint。自动融合成功，probability alpha0.20以final mAP`43.3035`
  超过full anchor `42.3799`共`0.9236`；average mAP提高`1.1631`，cF1/oF1提高`0.0599/0.2464`。
- person独立final mAP仅`38.3044`，但小权重融合使8个task全部提高、最终21/26类提高；Sadness与
  Suffering提高`3.3176/2.9992`，Sensitivity下降`1.0548`。probability alpha0.15--0.35均超过full，
  表明互补收益有稳定区间。
- 33个JSON/NPZ/状态/日志文件已同步到
  `output/emotic_track_a_dual_view_val/20260903_134720/`，共约2.65MB。runs/control/logs聚合SHA-256
  与服务器逐组一致，详细分析见该目录`analysis.md`。1.6MB小结果包
  `output/emotic_track_a_dual_view_val/dual_view_val_seed0_20260903_134720_small_results.tar.gz`
  不含checkpoint，SHA-256为`c988359a9b572c0799f3b1953beadfc7ccfabafae085d126dab19561748c2d0c`。
  下一步只做锁定alpha0.20的正式test，不在test调参。

## 2026-09-03：实现validation锁定的双视图正式test

- 从`5dce5ca`创建`exp/emotic-dual-view-formal-test`。runner将score export用途显式区分为
  `validation_search`与`fixed_test_fusion`；test score只有声明后者时才允许，并写入`test_scores/`。
- 新增固定test融合器：强制读取原validation选择记录并核验winner为probability alpha0.20且已批准
  进入正式test；命令行不暴露alpha、mode或threshold，只运行`0.8*full_prob+0.2*person_prob`一次。
- 新增两卡正式脚本：GPU0 full、GPU1 person letterbox；固定seed0完整8-task、30 epochs/task、
  batch64、main LR0.0125、per-task cosine/no warmup、Image-token layer1/b32/LR4e-4、scale0.1/
  ReLU/independent、main BCE + Adapter ASL9.8/0/0.05、CLIP normalization、AMP/TF32、无checkpoint。
- 新增测试覆盖固定融合只产生一个结果且不含candidate网格，以及validation alpha漂移时拒绝正式融合。
  本地Python静态编译、shell语法与diff检查通过；下一步提交推送并在服务器独立worktree完成全量测试。
- 实现以`c9fa74c Add locked dual-view formal test`提交并推送。Automatic Upload写入服务器primary的
  3份文档和4个新增文件已备份到`/mnt/haoyuan/workspace/git-sync-backup-dual-view-formal-18b3EdUp`
  并恢复primary clean，未触碰test-only。
- 新建服务器clean工作树`/mnt/haoyuan/workspace/multi-lane-main-dual-view-formal-test@c9fa74c`；
  ddp环境72项完整单测通过。固定融合CLI无alpha/mode/threshold选项，原validation summary SHA-256
  `a03ff4da...b90f`核验通过；GPU2真实Image-token Adapter-ASL AMP/TF32 smoke通过。
- 正式batch`image_token_layer1_full_person_letterbox_formal_test_seed0_20260903_145816`已在tmux
  `multilane_dual_view_formal_20260903_145816`启动安全等待。当时GPU0/1有外部约8GB任务，launcher
  达到18GB空闲/低利用率连续门槛后才启动；后续已完整完成并同步，见本文顶部2026-09-03结果记录。

## 2026-09-03：启动Image-token layer1冠军seed1/2确认

- 先审计本地历史汇总与服务器165份已有config。MULTI-LANE注册baseline的seed0/1/2已于
  `multi_lane_main_track_a_seed012_20260811_132448`完整完成并同步本地，直接复用；冠军配置仅有
  seed0，没有任何完整或部分匹配的seed1/2历史run。
- 为保证与`32.5365` seed0一致，没有从当前person-only代码启动，而是使用服务器clean scheduler
  工作树`/mnt/haoyuan/workspace/multi-lane-main-scheduler-search@7337f96`直接运行两个缺失seed。
  权重SHA-256、数据入口、完整8-task test协议、训练参数、Adapter结构/loss、AMP/TF32及
  no-checkpoint均与seed0 anchor一致，仅seed和GPU不同。
- batch`image_token_asl_layer1_formal_seed12_20260903_123014`已在GPU1/2并行启动；结果位于
  `/mnt/haoyuan/workspace/emotic_benchmark_runs/multi_lane_image_token_layer1_seed_confirmation_v0.1/`
  对应batch目录，日志位于scheduler工作树的
  `logs/emotic_track_a_image_token_seed_confirmation/`对应batch目录。
- 启动检查通过：两份config均为clean commit`7337f96`，seed、30 epochs、main LR0.0125、原cosine、
  layer1/b32/Adapter LR4e-4/scale0.1、BCE+ASL9.8/0/0.05、full/CLIP/crop0.05、AMP/TF32、
  8 tasks/test/no-checkpoint逐项正确；task0前三轮均84 steps、skipped0，GPU显存充足且无数值异常。

## 2026-09-03：同步并分析Image-token冠军三种子结果

- seed1/2 tmux均正常退出，exit code0；严格核验每组240 epochs、13,950 updates、skipped0、
  task0--7完整、clean commit`7337f96`、配置除seed外一致、无checkpoint，日志错误扫描为空。
- seed1/2小结果与日志已同步本地，结果树和日志的组合SHA-256分别与服务器一致：
  `f1bffb2fc59b16d73a833c4964db6d872989eaaf298e48d30b83e700e5fe21de`和
  `989c63be18bdc3d81d30f822afefdf3ff1cb0494c10557b35234ea7fed6c2636`。
- 复用scheduler cosine anchor的seed0后生成正式三种子汇总：final mAP
  `32.1562 ± 0.3701`，比注册baseline `31.2995 ± 0.1410`高`0.8567`；三个同seed差值
  `+1.1744/+0.7363/+0.6593`全部为正。average mAP、cF1和oF1也分别提高
  `0.9274/0.5867/0.2949`，forgetting基本持平并平均降低`0.0164`。
- task0--7平均mAP相对baseline全部提高，依次为
  `1.0756/1.3327/0.7886/0.7894/0.9536/0.8432/0.7793/0.8567`。Suffering仍有
  `-2.7971`的平均类别交换且seed敏感，但不改变整体三种子收益结论。
- 本地`analysis.md`和`formal_seed_summary.json`已生成。144KB下载包
  `image_token_asl_layer1_seed012_small_results_20260903_123014.tar.gz`不含checkpoint，SHA-256为
  `480838060a634d242776a38f698f027cbf1560527e32a24b573f3a9fbe48a330`。

## 2026-09-04：实现learned reliability gate（进行中）

- 在`exp/emotic-constrained-gated-fusion`上开始实现下一阶段，尚未提交或启动正式实验。
- `runner.py`新增按图像组SHA-256确定性拆分fit/calibration、calibration逐样本概率保存，以及省略
  `visual_encoder.*`的per-task compact checkpoint。默认fraction0保持旧训练入口兼容。
- 新增`learned_reliability_gate.py`：10维样本特征、共享两层MLP、单一有界人物权重、锚点正则、
  8组正则/hidden组合、三种子validation硬门槛和锁定单次test评估。
- 新增`export_compact_test_scores.py`，强制校验validation selection、source run、checkpoint哈希/
  provenance和clean Git，仅恢复compact method state并输出test概率，不执行训练或test搜索。
- 新增6卡launcher和source/export脚本：先并行3 seeds×2 views validation source，离线选门控；无
  合格赢家则停止，有赢家才并行导出6组test端点并评估一次锁定门控。
- 新增回归测试覆盖图像组切分、Full/Person一致性、compact state完整性、MLP初始0.20/输出边界、
  特征和validation lock。macOS系统Python缺numpy，仅完成py_compile/bash语法/diff静态检查；完整
  单测和真实数据/GPU smoke需提交后在服务器ddp环境执行。
- 代码以`2e352e0`推送；Automatic Upload的10个同哈希文件已备份到
  `/mnt/haoyuan/workspace/git-sync-backup-constrained-gated-fusion-eyRcCTx5/learned-reliability-gate`，
  primary恢复clean，实验worktree ff-only到同一commit，test-only未触碰。
- 服务器ddp环境97项单测全通过。真实EMOTIC task0--7 calibration比例为8.13%--10.11%，Full/Person
  索引完全一致且没有图像组跨分区；真实两样本score dump为stored probability schema v2。
- GPU0真实ViT-B/16 layer1/b32/Adapter-ASL AMP/TF32 smoke通过，trainable739,130、初始残差误差
  `3.8147e-05`、无冻结塔梯度；compact恢复覆盖41个method tensors/1,089,002参数并排除87,281,642
  总状态中的冻结视觉塔。8-task顺序门控合成smoke也通过。
- 验证记录提交`65d3ca4`已推送，服务器实验worktree ff-only同步后启动唯一batch
  `learned_reliability_gate_seed012_20260904_021636`，tmux为
  `multilane_learned_gate_20260904_021636`。GPU0--5连续两次至少21GB空闲后同时启动6个source run。
- 6份config全部记录clean`65d3ca4`，seed0/1/2×full/person_crop无缺失；图像组calibration0.10、
  validation_search、compact state开启、完整checkpoint关闭及冠军模型参数均正确。task0 cycle1全部
  76 steps、skipped0，显存约2.0--2.5GB，错误扫描为空。当前继续运行，不启动重复batch。

## 2026-09-04：同步learned gate基础结果并诊断中断

- 六个source run全部complete，240 epochs/12,660 updates/skipped0，val/calibration概率重算和两视图
  ID/target对齐通过。197个原始文件（sources180/control9/logs8）同步本地，逐文件SHA-256一致。
- 门控select入口只载入train geometry，首个候选h8_prior0p1在seed0/task0的val特征提取时报Missing
  geometry；只有一份task0门控状态，未形成完整候选或selection，未触发test。这是前次实现的集成缺陷。
- 本次只复算固定Full0.8/Person0.2，不搜索新权重。final validation均值Full42.3777±0.8938、
  Person37.6004±0.2742、固定融合43.1073±0.8320；配对平均提高0.7296，8个task平均增益均正。
- task6 calibration仅51样本，三类正例22/24/17；应保留强正则，补跑后再判断门控是否学到可靠性。
- 报告及原始产物位于`output/emotic_track_a_learned_reliability_gate/20260904_021636/`。
  本次未修业务代码或启动补跑；下一步建议分离train/val geometry、增加不同split ID的集成测试，
  复用全部source scores/compact states，仅补原定门控阶段，保留失败输出，不重训六组模型。

## 2026-09-04：修复learned gate train/val metadata路由

- 用户授权后创建`codex/fix-learned-gate-split-routing`，保留并一并纳入上轮结果分析文档。
- calibration/validation geometry分开传递；选择前验证train/val sample ID前缀与覆盖，不读取test几何。
- 新增回归：不同split ID的8-task选择、缺val元数据提前失败、只加载train/val、改val标签不改变任一
  task gate state、原参数网格不变。补充每task两split权重均值/std/分位数和current BCE/mAP对照诊断。
- 新增resume脚本只复用20260904_021636六组已完成source runs。hidden8/16、prior0.1/0.3/1/3、
  80 epochs/task、batch64、AdamW1e-3/WD1e-4、范围0.10--0.35及0.20先验、三seed选优规则均不变。
- 本地静态编译/shell语法/diff检查通过；下一步Git-only新worktree验证与补跑。
- 实现146145b已推送，新建独立worktree`/mnt/haoyuan/workspace/multi-lane-main-learned-gate-routing-fix`。
  首轮测试仅新合成夹具遗漏source config导致失败；补全提交2ee06fb后102项完整测试通过。
- 真实train16,001/val2,397 geometry与三seed全部scores ID覆盖通过，未读test；GPU smoke通过。
  对原保存的seed0 Full/Person task7 compact states恢复，val首批64样本的概率逐元素完全等于原dump。
- batch`learned_gate_split_fix_20260904_113753`在tmux`multilane_gate_resume_20260904_113753`完成。
  仅训练8种原定门控、每种3seed/8task，六个source不重训且180原文件哈希完全不变。
- 8候选均不合格，均值最高h16/prior1.0 final val mAP43.106145±0.840327，低固定对照
  43.107346±0.831960约0.001201；所有候选均值下降0.0012--0.0116。程序正常test_skipped，无test导出。
- task6共24候选/seed均改善calibration BCE，但15组validation BCE恶化、17组三类validation mAP下降；
  seed1/2所有候选的三类val mAP均下降。强prior3的6组task6里5组std<0.001，近似固定0.20。
- task7均值最高候选新3类AP平均提高0.0064、旧23类下降0.0022，提示共享gate当前类监督与旧类排序
  的耦合；只作机制诊断，不改选优规则，不宣称极小差值具有统计显著性。
- control196/logs2/preflight4共202文件同步本地并逐文件SHA匹配，192个gate states与selection记录
  哈希一致。完整报告/审计JSON位于`output/emotic_track_a_learned_reliability_gate/20260904_113753/`。
# 2026-09-09：实现固定R1三种子正式test

- 新建`codex/fixed-three-view-seed12-validation`，按用户最新要求跳过seed1/2 validation，直接准备
  seed0/1/2一次锁定正式test。
- Face manifest入口向后兼容地增加test split；provenance仅在审计文件声明test时强制验证并哈希
  test manifest。Face runner允许完整train的test score source，仍禁止test calibration。
- 新增固定融合器：验证既有validation selection的固定SHA，要求恰好seed0/1/2，逐seed复算专家
  metrics，可靠Face应用`0.64/0.16/0.20`，不可靠Face应用`0.80/0.20/0`，汇总mean/std与配对差。
- 新增test manifest缓存复用脚本、单Face正式test入口和三GPU安全launcher。launcher没有权重参数，
  三个Face source全部成功后才执行一次固定融合。
- 本地Python语法、shell语法和diff检查通过；macOS系统Python缺Pillow/numpy，完整测试将在服务器
  ddp环境执行。
- 服务器首轮150项完整单测有149项通过；唯一失败是新增测试对float32归一化和采用了过严的7位
  十进制断言，实际为`0.99999994`。生产融合逻辑无误，测试容差修正为6位后重新执行全量测试。
