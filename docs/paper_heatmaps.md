# EMOTIC 人物级热力图

B8-C6，seed 1，最终阶段。复用原 MULTI-LANE、七折 OOF 视觉融合和图文修正的部署权重。输出位于 `output/paper_heatmaps`。样例经过定向挑选，用于分析机制和失败模式，不能据此估计总体效果。无训练、阈值搜索或模型选择。

## 和老师讨论时怎么读

- `selector` 展示课堂托腮、伸手指向同伴、趴桌遮脸。青框为数据集目标框，三列直接显示模型实际接收的全图中心裁切、人物和人脸输入。取第 10 层对应任务的 Selector，去掉 CLS，平均各 Selector，按空间归一化。14×14 网格经双线性插值显示，同行按共同最大值做平方根映射。类别名只用于说明目标标注和选取对应任务，权重为任务共享。Face excluded 表示人脸分支未参与该目标的融合。
- `attribution` 的前两行固定图片和 Happiness，仅更换目标。原模型两人都是 0.429，视觉融合给出 0.852 和 0.297，图文修正给出 0.877 和 0.239。人物区分在视觉融合时已经出现。第三行中目标的人脸分支未启用，手臂所在区域对 Anger 有明显响应。第四行展示校准前后对面部区域的敏感度变化。末行 Fatigue 未被标注，分数却由 0.451 升至 0.556，按 0.5 阈值计作误报。
- `attribution_delta` 增加一列两者遮挡效应之差。差值为完整版减视觉版，红色表示带符号的效应增加，蓝色表示减小。各图单独给出差值范围，不能据这列的颜色判断效应与原图同样大。两套部署门控分别拟合，差异不能完全归因于某个单独模块。
- `alternative/` 中用 Affection 同图对照和球场 Happiness 漏报替换首尾。GT 只显示当前考察的标签是否被标注，完整多标签和归档分数见同名 JSON。Face off 只表示该人物没有使用独立人脸输入，全图或人物裁剪仍可能包含脸。

## 归因与核验

固定所有框，在原图上滑动短边 20% 的方窗，用高斯模糊内容替换，半径为短边 4%，步长约 8%，覆盖边界。每次重算整张照片所有人的各路特征、教师和门控，保留原有可靠性掩码。每个像素取所有覆盖窗口的原始 logit 减扰动后 logit 的平均值。红色表示遮挡后分数降低，蓝色表示升高。三模型与同一原图的不同人物共享对称范围，颜色强度使用绝对值的 0.45 次幂，阈值标记采用 sigmoid 分数严格大于 0.5。图下数字为未遮挡复算分数。原始图像、框、网格和逐窗口 logit 保留在 split 目录的 npz 中。

Validation 选 4 张检查，Test 从同图分差、正例分数变化、误报和漏报等情形选出 50 张，累计 10,095 个窗口。Test 未遮挡目标类别在全部同图人物上与归档的最大绝对分差依次为 0.003074、0.002462、0.001907。Validation 仅有两个融合版本的归档可核对。不同批次的混合精度复算有小幅数值差异。

## 复现

在服务器独立工作树运行。需要现有兄弟目录的归档，具体位置见 paper_heatmaps.py 的 BASE、ROOT、d9_vi_schedules.SOURCE 和 input_paths()。先跑下列检查，再批量推理。batch 上限为 16 人次，最后一批可小于 16。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/opt/conda/envs/ddp/bin/python
mkdir -p logs/paper_heatmaps
$py -c 'import runpy;runpy.run_path("tests/test_paper_heatmaps.py")["test_occlusion_geometry"]()'
for split in val test; do
  $py -m scripts.emotic.paper_heatmaps select "$split"
  $py -m scripts.emotic.paper_heatmaps smoke "$split" >"logs/paper_heatmaps/smoke_$split.log" 2>&1
done
$py -m scripts.emotic.paper_heatmaps run val --ids 0 10 20 30 >logs/paper_heatmaps/val.log 2>&1
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g $py -m scripts.emotic.paper_heatmaps run test --workers 4 --worker "$g" >"logs/paper_heatmaps/test_$g.log" 2>&1 &
done
wait
$py -m scripts.emotic.paper_figures --contact --selector 03 06 28 --attribution 00.1 00.0 21 13 49
$py -m scripts.emotic.paper_figures --alternative --attribution 01.0 01.1 21 13 34
```

编号中的小数点分隔候选序号和图内人物序号。省略后者时使用筛选时的目标人物。图像与模型产物不进入 Git。
