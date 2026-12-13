# 两组论文插图

主图对应 EMOTIC B8-C6，seed 1，最终增量阶段。全部素材位于 `output/paper_heatmaps/v2/`。青框表示标注人物，暖色表示较高响应。原始权重和预测分数保存在 NPZ 与 JSON 中。示例按视觉可读性挑选，不用于估计总体性能。

## 图一 · 三种视图读取什么信息

`selector` 展示第 10 层的 Selector。第一行看两个互动人物、目标人物和张开的嘴。第二行看电话与面部表情。第三行看打哈欠时的嘴和眼部。第四行看遮住脸时保留的人物动作。N/A 表示独立人脸分支未启用。

### Suggested caption
Selector attention across full images, person crops and face crops. The green box marks the target person. Warmer colors indicate higher relative attention within each view. N/A denotes an unavailable face crop.

按情绪所属任务，取该任务所有 Selector 对图像 patch 的平均权重，去掉 CLS 后重新归一化。每个视图使用其真实输入坐标，包括中心裁切和留白。网格为 14 × 14，通过双线性插值显示。每幅图使用本图最大值归一化，不移动峰值，不选取单个注意力头，不按框抹去背景。情绪文字是标注示例，Selector 权重由该任务内多个类别共享。

## 图二 · 什么区域影响目标人物的预测

`comparison` 展示 L3A、KRT、CocoER-FT、MULTI-LANE 和加入图文修正的最终方法。第一行右侧人物张嘴，第二行右侧人物伸手，第三行多人相拥，最后一行有人趴在笔记本电脑旁。所示类别均为目标人物的正标注。所有百分数都是未遮挡推理的 sigmoid 分数，跨模型不保证校准一致。无分数版为 `comparison_clean`。同行统一 logit 色阶的核对版为 `comparison_shared`。

### Suggested caption
Person-level occlusion sensitivity for four annotated emotions. Warm colors show where local blurring reduces the target logit. Maps are normalized separately to compare spatial patterns. Percentages show the original prediction scores.

原图窗口边长为短边的 20%，步长约为 8%，模糊半径为短边的 4%。所有方法使用相同的原图窗口。人物和人脸几何信息保持不变，各方法沿用其原始预处理和架构。对窗口中心取 max(未遮挡 logit − 遮挡后 logit, 0)，按真实中心坐标双线性插值，边界采用最近中心值。深蓝包含零响应及负向变化，不表示模型完全忽略该处。逐图归一化只适合比较位置，同行统一色阶也受各模型 logit 尺度影响。遮挡响应不能证明因果推理或归因到单独模块。

## 核验记录

- Validation 和 Test 各筛 360 张照片，优先考虑 GT 正例和清晰的真实响应。四个 Validation 案例用于检查推理流程。新增基线的 Validation 没有单独归档分数对照。
- Test 共复算 62 组图像与类别，来自 61 张不同的原图，含 119 个人物与类别的组合，12,364 个窗口。五种方法未遮挡分数与归档最大绝对误差依次小于 0.00029、0.00016、0.00122、0.00308、0.00191。未重训、调阈值或更新 benchmark。
- 图一编号为 327、169、067、071。图二为 50、21、55、57。编号 50 与 327 对应同一照片和标签。图二其余样例独立选取。

## Linux 复现

先按 `docs/paper_heatmaps.md` 生成第一版原始 NPZ。需已存在的 benchmark 工作树 `../CODE_DDP-benchmark-cocoer-gpu-preprocess`（183b9b1）、三个方法的最终 checkpoint、对应 CLIP 权重与头部框缓存。默认每批至多 16 人次，纯推理。

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
l=logs/paper_heatmaps
mkdir -p "$l"
for method in selector krt l3a cocoer_ft; do
  "$py" -m scripts.emotic.paper_comparison "$method" test --smoke >"$l/v2_smoke_$method.log" 2>&1
  for split in val test; do
    "$py" -m scripts.emotic.paper_comparison "$method" "$split" --limit 360 >"$l/v2_${split}_$method.log" 2>&1
  done
done
"$py" -m scripts.emotic.paper_comparison extra test >"$l/v2_extra.log" 2>&1
for method in krt l3a cocoer_ft; do
  "$py" -m scripts.emotic.paper_comparison "$method" test --ids $(seq 50 61) >"$l/v2_more_$method.log" 2>&1
done
"$py" -m scripts.emotic.paper_panels --contact selector
"$py" -m scripts.emotic.paper_panels --contact comparison
"$py" -m scripts.emotic.paper_panels --selector 327 169 067 071 --comparison 50 21 55 57
```

正式运行按方法分配四块设备，extra 使用 --workers 4 和从 0 到 3 的 --worker 分片，结果等价于以上单卡顺序运行。

## V3 · 场景、动作与表情

保持第 10 层、全部 Selector、各分支实际输入和任务不变。先按可靠人脸筛选，在每个有正标注的任务上比较 196 个空间权重的归一化熵、最高权重及热点位置。人脸框和眼口关键点仅用于对候选排序，最终人工核对动作。每行三路使用同一个最大权重，不重绘热点。Full 更分散只是所选例子的现象，不能推断为模型的普遍规律。训练和测试指标不变。

Test 主图选取 3152-0 和 1525-1，完整画面跨多个区域响应，人物视图突出举手和挥拍，面部视图突出眼口附近。第一行的 Full 在画面边缘也有热点。第二行的 Person 在背景边缘同样有响应。不能把全部亮点解释为情绪证据。每路权重最高的五个 patch 之和分别为 27.8% / 41.3% / 31.1% 和 23.3% / 31.2% / 35.3%。这些值只衡量空间集中度。

**Suggested caption**

Selector attention across three views of the same person. In these examples, the full view shows dispersed responses, the person crop highlights a raised hand or a swinging arm, and the face crop highlights the eyes or mouth. The three views share a color scale within each row.

在上文环境中执行以下命令。输出位于 `output/paper_heatmaps/v3/`，两行主图名为 main，三行扩展图为 selector，备选图为 alternate。编号由人物行号和任务号组成。

```bash
"$py" -m scripts.emotic.paper_view_search val --smoke >"$l/v3_smoke.log" 2>&1
for split in val test; do
  "$py" -m scripts.emotic.paper_view_search "$split" --capture >"$l/v3_$split.log" 2>&1
done
"$py" -m scripts.emotic.paper_view_search test --name main --ids 3152-0 1525-1
"$py" -m scripts.emotic.paper_view_search test --ids 3152-0 1525-1 0793-1
"$py" -m scripts.emotic.paper_view_search test --name alternate --ids 3134-0 2015-0 2168-0
```

### 连续显示版本

用 --sigma 指定统一的高斯核标准差，单位为 patch。每个 patch 的中心作为核中心，权重作为振幅，在输出网格上求和，每行共用最大值映射颜色。原图不变，统计量保留原始值。平滑后的覆盖范围仅供展示，不能解释为实测区域大小。

```bash
"$py" -m scripts.emotic.paper_view_search test --ids 3152-0 1525-1 --sigma 0.85 --name smooth
"$py" -m scripts.emotic.paper_view_search test --ids 3152-0 1525-1 --sigma 1.15 --name broad
```

Caption note: Selector weights are interpolated with a Gaussian kernel for display, using a shared color scale across the three views in each row.
