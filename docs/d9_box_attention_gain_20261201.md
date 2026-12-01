# Full 人物框注意力与逐图调权收益

比较原图的人物与分支分歧统计，以及加入 Full 人物框内注意力后的预测能力。使用 EMOTIC B5-C3、seed 1、Task 0，复用等更新 90% 受保护三路的 task0 compact checkpoint。三个分支及 CLIP 不更新。拟合只使用官方 TRAIN 中三路从未见过的留出原图。同一原图的所有人物一直放在一起。Validation 和 Test 使用同一组三路预测与官方划分。

## 计算内容

- 原始人脸规则保持不变。当前阶段的所有监督人物、类别先在各自原图内平均 BCE。目标为相对于固定配比的 BCE 降幅，训练时同时保留有利与有害的幅度。
- Person 动作从 Full 转移 5 个百分点至 Person，有脸时 Face 份额不变。Face 动作增加 Face 5 个百分点，同时保持 Full 与 Person 的相对比例，因此屏蔽 Face 后无脸人物的实际权重不变。以三路 logits 加权，先按人物屏蔽不可用 Face 并重新归一化。
- 比较任务常量、人数／可靠脸占比／可见人物框面积与两路相对 Full 的概率分歧、上述输入加 Full 框内注意力。Full 的图片先走原预处理。第 10 次 Summarize 空间注意力按实际 Resize/CenterCrop 后的 14×14 目标框面积覆盖率汇总，再减框面积占比。框、可靠脸比例及分歧均由完整标注名单计算，融合标签不参与输入选择。Person 和 Face 的分歧取各自与 Full 的 sigmoid 概率绝对差平均，Face 只平均可靠脸，缺脸图置零。只有阶段合法人物进入损失。
- 两个收益用各自的全批岭回归预测，标准化只根据拟合原图，岭系数 0.01，截距无惩罚；三折原图交叉验证与全 TRAIN 留出拟合均为 seed 1。没有 Adam、学习率、训练轮次或调度。正的最大预测收益决定动作，否则保持固定比例。
- 同批评估 Validation 和 Test。Validation 封存后读取 Test。比较固定比例、各个输入组和同脸可用性组内换图的注意力对照。报告图均 BCE、实际增益、相关性、Task 0 多标签 mAP 和动作比例。这是特征诊断，历史逐人物×任务头的真值事后选择数值不作为本轮的图级模型成绩。

## 入口与产物

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_box_attention_gain.sh smoke
CUDA_VISIBLE_DEVICES=0 bash scripts/emotic/run_d9_box_attention_gain.sh formal
```

路径相对此独立 worktree。源检查点和 logits 沿用 `../multi-lane-main-d9-holdout-equal-updates/output/d9_equal_updates/seed1_20261119/formal`。原图与人物清单沿用 `input_paths()`。输出 `./output/d9_box_attention_gain/seed1/` 内包含划分特征和来源、拟合参数、预测收益及指标、Validation 封存和 Test 结果。日志在 `./logs/d9_box_attention_gain/seed1/`。
