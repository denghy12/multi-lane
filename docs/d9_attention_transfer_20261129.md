# EMOTIC 八阶段融合比例与跨分支迁移

使用 seed 1 的等更新 90% 分支和全 TRAIN 分支。两种评估来源共享一套融合参数，每个 Task Forward 各自拟合、封存一套。训练融合只用 90% 分支未见的 10% 原图。原图三折内各自重新拟合中心、尺度、共有分数和逐图模块，最终模型另用完整 10% 拟合。三路原 logits 只参与最终加权、损失和诊断。历史固定对照与无学习初始分别评估。

共用分数从 Full 1、Person 0、Face 0 开始。两个辅助路参数在 CPU 用双精度 BFGS 优化原图均衡 BCE 加 0.001 乘两参数均方，梯度上限 1e-6 并检查终点周围九个位置。逐图组固定相同折内的共用参数，矩阵从零开始；三组均用全批 Adam、学习率 0.001、300 步、无调度、参数均方惩罚 0.001、逐图调整均方惩罚 0.01。原有不对称 tanh 将辅助分数限制在 [-0.50,+0.25]，再按人物遮蔽缺失 Face 并 softmax。所有描述量按拟合原图标准化，尺度使用初始化时的 TRAIN 标准差，零方差维度用 1。patch 读法在拟合期间同步更新读取器和中心，最终封存训练中心。

第十层原生 Selectors 去掉图像 CLS，平均 Selectors 并归一化空间分布；每路各取前二十个位置总质量与归一化熵。Full/Person 对同图人物求均值，Face 只平均可靠人脸。元数据为可靠 Face 占比、人数除以人数加一。完整 patch 组复用带源 checkpoint/原 logits/原图及人物顺序与 SHA 校验的最终 Task CLS、196 个 Frozen Forward patch，各 token 预先固定投影到 32 维，旧读法隐藏宽度 8。补提 attention 时使用相同 checkpoint、分支、裁剪和任务路径，每个 checkpoint/split 首批对启用与关闭读取的原 logits 逐值核对。提取批 64 人、2 个数据 worker，分卡运行独立任务。

按任务检查两路辅助分数在限幅前上下变动 0.1 后的每图 BCE 差。在 TRAIN 折外及 Val/Test 按 Face 可用性（无、混合、全可靠）逐任务报告预测调整最高和最低四分位的差值；某组不足四图跳过，无可靠脸的图不参与 Face 检查。按同组做 20 次整套分数交换及单独换 attention 对照。组均值由 Val 的无标签分数确定并封存后移至 Test。Val 选择顺序为八阶段平均、最终 mAP、声明顺序。两来源全部 Val 完成后才运行两来源 Test。200 次按原图重采样绑定同图多人和全部阶段，区间是当前 seed 的配对百分位区间。

输入来自已有实验的 compact_checkpoints、paired_A、evaluation、final patch 与 per-head patch 缓存，精确相对路径见 scripts/emotic/configs/d9_task_patch_20261128.json 与 scripts/emotic/d9_attention_capture.py。结果保存至 output/d9_attention_transfer/seed1，日志保存至 logs/d9_attention_transfer/seed1。

Linux 入口如下，使用已有 ddp 环境，先进入独立实验工作树。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m unittest discover -s tests -p test_d9_attention_transfer.py -v
bash scripts/emotic/run_d9_attention_capture.sh smoke
bash scripts/emotic/run_d9_attention_capture.sh trainval
CUDA_VISIBLE_DEVICES=6 python -m scripts.emotic.d9_attention_fit 6 --smoke
pids=()
for t in {0..7}; do
  CUDA_VISIBLE_DEVICES=$t python -m scripts.emotic.d9_attention_fit "$t" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || exit 1; done
bash scripts/emotic/run_d9_attention_eval.sh val
bash scripts/emotic/run_d9_attention_capture.sh test
bash scripts/emotic/run_d9_attention_eval.sh test
for source in equal90 full; do
  for split in val test; do
    python -m scripts.emotic.d9_attention_intervals "$source" "$split"
  done
done
```
