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

每张图须有一只完整标注的手，顺序与 MediaPipe 一致。评测仅覆盖 XY。
