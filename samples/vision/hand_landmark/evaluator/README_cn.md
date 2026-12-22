[English](README.md) | 简体中文

# 配对评测

<a id="dataset"></a>
## 数据集

按数据集许可获取 [FreiHAND](https://lmb.informatik.uni-freiburg.de/projects/freihand/)，使用训练集首个背景版本，排除校准样本。D 目录应包含 `training_K.json`、`training_xyz.json` 和从 `training/rgb/00000000.jpg` 开始的图像。示例投影前 100 帧。

<a id="directory"></a>
## 目录结构

`freihand.py` 投影相机坐标，`evaluate.py` 保存预测并计算配对指标。

<a id="environment"></a>
## 环境

使用与板卡匹配的 RDK Ubuntu 22.04 或 24.04 镜像、Python 3.10+、NumPy、OpenCV 4 及镜像自带的板端 `hbm_runtime`，保留系统 SDK。 主机另需 ONNX Runtime 1.19.2 和导出模型。

<a id="command"></a>
## 命令

以下命令从仓库根目录执行。两端分别设置相同变量，使用相同的只读图像和标注。前两条 Python 命令在主机执行，第三条在 X5 执行。将板端结果传回主机后再比较。将两次 predict 打印的 SHA-256 分别保存为 F 和 B。

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
D=/home/jasperxzy/work/_shared/freihand
E=samples.vision.hand_landmark.evaluator
python3 -m "$E.freihand" --root "$D" --output "$O/set.json" --start 0 --count 100
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/float.json" predict --target onnx --palm-model "$O/palm_11.onnx" --landmark-model "$O/landmark_11.onnx"
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/board.json" predict --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin"
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/metrics.json" compare --fp32 "$O/float.json" --fp32-sha256 "$F" --board "$O/board.json" --board-sha256 "$B"
```

仅 `--start`（0）、`--count`（100）和 `--palm-model`（已摆正裁剪图可两端同时省略）可选。耗时随图像数变化。

<a id="metrics"></a>
## 指标

仅取最高分手掌，检测与存在阈值均为 0.5，NMS IoU 为 0.3。XY 欧氏误差除以真值关键点包围框长边，PCK@0.2 为误差 ≤ 0.2 的比例。AUC 为 [0,0.2] 上 PCK 积分除以 0.2。漏检在两项中均计零。EPE_px 仅统计检出帧的平均像素误差，全部漏检时为 null。

<a id="outputs"></a>
## 输出

清单包含图像路径、SHA-256 和 21 对 XY。预测 JSON 按顺序保存点位与数据集、模型哈希。`metrics.json` 分别报告两端指标、检出数和总数。

<a id="reference-results"></a>
## 参考结果

暂无公开基线，请按上述步骤对同一子集生成两端结果。

<a id="boundaries"></a>
## 适用范围

每张图须有一只完整标注的手，顺序与 MediaPipe 一致。上面的快速流程仅评测 XY。

## 完整评测与研究许可

上方训练子集示例仅作冒烟测试。全量流程使用 [FreiHAND v2 带标注评测包](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) 的全部 3,960 张图。仅限非商业研究，使用时引用 Zimmermann 等人发表于 ICCV 2019 的 FreiHAND 论文。归档只读使用，不提交标注、预测、图像或测试结果。评测图不得用于校准。

主机先生成一次清单并固定输入哈希。以下以 X5 为例。S100、S100P、S600 使用对应小写 T、V=17、EXT=hbm。每个 opset 的基线只需运行一次。

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
D=/home/jasperxzy/work/_shared/datasets/FreiHAND_pub_v2_eval.zip
E=samples.vision.hand_landmark.evaluator
R="$O/evaluation"
mkdir -p "$R"
python3 -m "$E.full" prepare --archive "$D" --output "$R/labels.json" >"$R/prepare.log"
T=x5
V=11
EXT=bin
mkdir -p "$R/$T"
python3 -m "$E.pins" --dataset "$R/labels.json" --target "$T" --export-dir "$O" --output "$R/$T/default.pins.json"
python3 -m "$E.full" predict --dataset "$R/labels.json" --root "$D" --target onnx --palm "$O/palm_$V.onnx" --landmark "$O/landmark_$V.onnx" --output "$R/fp$V"
(cd "$R" && sha256sum "fp$V"/*.json.gz >"fp$V.sha256")
```

默认 pins 命令固定发布清单中的双模型。评估混合精度实验时，先在主机为 pins 命令添加 `--local-models "$PALM" "$LANDMARK"` 固定实际编译文件的哈希。按手掌、关键点顺序提供两个文件。为每个实验使用独立的输出目录及校验文件，板端使用同一对制品。评测结果的 limits 字段记录当次门槛。

将同一份 labels.json 传至板端，设置对应变量。D 也可指向含 evaluation/rgb 的临时目录，逐图核验 SHA-256。按 100 帧原子写入一批。仅在可信目录中续跑，跨机器恢复前先验证原始校验文件。

```bash
python3 -m "$E.full" predict --dataset "$R/labels.json" --root "$D" --target "$T" --palm "$O/$T/palm/palm.$EXT" --landmark "$O/$T/landmark/landmark.$EXT" --output "$R/$T/default"
(cd "$R/$T" && sha256sum default/*.json.gz >default.sha256)
```

将 default 目录和 default.sha256 传回主机，保留原始校验文件。主机核对制品、批次、图片顺序及预测哈希。

```bash
python3 -m "$E.score" --target "$T" --dataset "$R/labels.json" --pins "$R/$T/default.pins.json" --fp32 "$R/fp$V" --board "$R/$T/default" --output "$R/$T/default.metrics.json" >"$R/$T/default.digest"
```

pipeline 使用分数最高的手掌，阈值沿用上方定义。oracle_roi 用腕到中指 MCP 的方向对齐真值点，取对齐后包围框中心及 1.5 倍长边裁剪，仅评估第二阶段。两个分支各自计漏检，预测文件保留低分值以区分手掌漏检和存在分数不足。PCK 另计 0.05 和 0.1。检出率表示返回有效手的帧比例。EPE 同时列出各自检出集和共同检出集。Z 以腕为原点，各自除以 20 根指骨长度的均方根，报告非腕点平均绝对偏差，仅供诊断，不能解释为毫米误差或官方 3D 榜单分数。

本地相对门槛按板端对同一 opset 基线的下降量计算。PCK@0.2、PCK@0.1、AUC、检出率各不超过 4 个百分点（0.04），各自检出集 EPE 增幅不超过 15%。这些是项目研究阈值，不构成公开发布批准。

multihand.py 使用相同的 --root、--dataset、--target、--palm、--landmark、--output 参数。清单每行含 image、sha256、hands，每只手含 xy、镜像约定 label 和可选 visible 掩码。每图最多预测两只手，平均归一化距离不超过 0.2 时允许匹配，先最大化匹配数再最小化总距离。匹配不使用左右手标签。仅匹配成功的手计分类准确率。另有 --wholebody 用于经独立授权的 COCO-WholeBody 标注，忽略 crowd 和无有效手标注的图，按未镜像原图交换解剖学侧别。无手误报须另用明确负样本评估。
