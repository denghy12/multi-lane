# 十折八任务对照

## 2026-12-10 十折八任务并行实验准备

用户授权新增十折完整八任务并尽快完成，可使用多张GPU，训练期目标显存>=80%。新分支exp/d9-tenfold-eight；新入口scripts/emotic/d9_tenfold_run.py，方法包装d9_tenfold_eight.py，实际输入预取d9_tenfold_prefetch.py。K10按原图划分，Task0归属固定并扩展到八任务；新训10套三路，自原CLIP ViT-B/16开始，每任务30轮batch64 BF16 seed1、Adam主lr0.0125/adapter0.0004 wd0、cosine，保持等更新预算，10套全八任务139500次更新。每任务B full_one PCA32 hidden16，512维融合，100步AdamW lr0.003 wd0.01；全量部署三路/projection/旧Full头不变。所有原始TRAIN样本按折外来源汇总；Validation后封存，再Test，固定/本图/条件TRAIN均值/20次换图完整报告。

服务器8张4090均空闲，计划GPU0/1各两折，GPU2–7各一折并行。新增真实即将消费的增强输入GPU预取，双折卡每进程20个batch、单折卡64个batch，batch大小/采样/增强/更新不变；PyTorch可保留使用过的缓存，收尾和CPU门控拟合不承诺持续80%，不添加占位张量。启动前验证输入与模型结果逐值一致、K10全折全任务采样、真实smoke。输出output/d9_tenfold_eight/seed1/{task0/k10,k10,queue}，日志logs/d9_tenfold_eight/seed1；预训练../CODE_DDP/pretrained/clip/ViT-B-16.pt，数据../multi-lane-main/datasets/EMOTIC；共同源../multi-lane-main-d9-cls-gate-eight/output/d9_cls_gate_eight/seed1。入口 /opt/conda/envs/ddp/bin/python -u -m scripts.emotic.d9_tenfold_run smoke|formal --gpus 0,1,2,3,4,5,6,7。当前仅准备，尚未宣称预检通过或正式启动。


比较对象：已封存K3/K5/K7，同一全TRAIN部署模型，同一B固定起点。不能将折数的收益直接认作逐图权重的收益；保留TRAIN条件均值和20次换图。只跑seed1，本轮Test已被多轮查看，应标记探索性比较。显存与时间将以实际日志测量，不以占用比例代替吞吐。
