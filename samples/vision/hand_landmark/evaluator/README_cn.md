[English](README.md) | 简体中文

# 配对评测

<a id="dataset"></a>
## 数据集

快速对比使用 [FreiHAND 训练集](https://lmb.informatik.uni-freiburg.de/projects/freihand/)首个背景版本的前 100 帧。按数据集许可获取数据，排除校准图。

`$D` 下需有 `training_K.json`、`training_xyz.json` 和从 `training/rgb/00000000.jpg` 开始的图像。

<a id="directory"></a>
## 目录结构

- `freihand.py` 将三维关节投影到图像，`evaluate.py` 保存并比较单手预测。
- `full.py` 准备全量数据并分批推理，`pins.py` 固定模型哈希，`score.py` 计算指标。
- `multihand.py` 按可见关键点匹配多只手并评估左右手分类。

<a id="environment"></a>
## 环境

- **板端**：使用 RDK Ubuntu 22.04 或 24.04 镜像、自带 SDK、`hbm_runtime`、Python 3.10+、NumPy 和 OpenCV 4。[下载对应模型](../model/README_cn.md)。
- **主机**：按[导出步骤](../conversion/README_cn.md#export)准备 ONNX Runtime 1.19.2 和对应的 FP32 双模型。

<a id="command"></a>
## 命令

两端均从仓库根目录执行，设置相同的变量并使用相同的只读图像和标注。

1. 主机生成 `set.json`，再运行 FP32 推理。将推理输出的 SHA-256 记为 `F`。
2. 将 `set.json` 复制到 X5，运行板端推理。将输出的 SHA-256 记为 `B`。
3. 将 `board.json` 和 `B` 传回主机。设置 `F` 和 `B` 后执行 `compare`。

```bash
O="$HOME/hand_landmark_outputs"
D="$HOME/datasets/freihand"
E=samples.vision.hand_landmark.evaluator

# 主机
python3 -m "$E.freihand" --root "$D" --output "$O/set.json" --start 0 --count 100
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/float.json" predict \
  --target onnx --palm-model "$O/palm_11.onnx" --landmark-model "$O/landmark_11.onnx"

# X5
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/board.json" predict \
  --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin"

# 主机
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" \
  --output "$O/metrics.json" compare --fp32 "$O/float.json" --fp32-sha256 "$F" \
  --board "$O/board.json" --board-sha256 "$B"
```

仅 `--start`（0）、`--count`（100）和 `--palm-model`（已摆正裁剪图可两端同时省略）可选。耗时随图像数变化。

<a id="metrics"></a>
## 指标

取最高分手掌，检测与手部存在阈值均为 0.5，NMS IoU 为 0.3。各点的 XY 欧氏误差除以真值关键点包围框长边，得到归一化误差。

| 指标 | 定义 | 漏检处理 |
| --- | --- | --- |
| PCK@0.2 | 归一化误差 ≤ 0.2 的点占比 | 计零 |
| AUC | PCK 曲线在 [0, 0.2] 上的积分除以 0.2 | 计零 |
| `EPE_px` | 检出帧的平均关键点误差，单位为像素 | 排除漏检，全部漏检时为 `null` |

<a id="outputs"></a>
## 输出

清单包含图像路径、SHA-256 和 21 对 XY。预测 JSON 按顺序保存点位与数据集、模型哈希。`metrics.json` 分别报告两端指标、检出数和总数。

<a id="reference-results"></a>
## 参考结果

### 板端延迟与吞吐量

每帧使用预先解码的双手图，运行 1 次手掌检测和 2 次关键点回归。计时不含文件读写和绘图。

- **C++**：每路预热 10 帧，再测 100 帧。双路 FPS 为两路吞吐量之和。
- **Python**：单路预热 5 帧，再测 50 帧。
- **数据来源**：点击板卡名称查看运行环境、回归结果及两个模型各 500 帧的单线程和双线程测试。OE 列链接到原始转换报告。

| RDK | C++ 1× mean / P95 (ms) | 1× FPS | C++ 2× mean / P95 (ms) | 2× FPS | Python mean (ms) | OE |
|---|---:|---:|---:|---:|---:|---|
| [X5](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/pair_6aa49bbb30b6_94a3256166c9/v1/board.json) | 22.88 / 22.99 | 43.68 | 27.19 / 27.42 | 73.45 | 28.70 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_palm_x5/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_landmark_x5/v2/oe_report.html) |
| [S100](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/pair_ca5f6b994f06_bdf4fab6a7d3/v1/board.json) | 16.03 / 16.38 | 62.36 | 18.45 / 18.84 | 108.30 | 19.79 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_palm_s100/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_landmark_s100/v2/oe_report.html) |
| [S100P](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/pair_f79a37f40241_0af17e1ae0f4/v1/board.json) | 13.60 / 13.90 | 73.53 | 16.25 / 16.55 | 122.96 | 16.53 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_palm_s100p/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_landmark_s100p/v2/oe_report.html) |
| [S600](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/pair_815ee3eaeb6d_5f2578289b53/v1/board.json) | 8.30 / 8.53 | 120.51 | 8.74 / 9.19 | 226.92 | 12.75 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_palm_s600/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_landmark_s600/v2/oe_report.html) |

精度对比请按上方命令在同一批图像上分别生成 FP32 和板端结果。

<a id="boundaries"></a>
## 适用范围

100 帧对比使用每图一只手的完整标注，按 MediaPipe 顺序评测 XY。相对 Z 见全量评测，左右手分类见多手评测。

### FreiHAND 全量评测

使用 [FreiHAND v2 评测包](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html)的全部 3,960 张图。

数据仅限非商业研究，请引用 Zimmermann 等人发表于 ICCV 2019 的 FreiHAND 论文。

归档保持只读，标注、图像、预测和测量结果放在 Git 仓库外。评测图不得用于校准。

#### 1. 主机准备清单与基线

清单只生成一次，每个 opset 运行一次基线。X5 使用 `T=x5`、`V=11`、`EXT=bin`。S100、S100P、S600 将 `T` 设为板卡小写名称，使用 `V=17`、`EXT=hbm`。

```bash
O="$HOME/hand_landmark_outputs"
D="$HOME/datasets/FreiHAND_pub_v2_eval.zip"
E=samples.vision.hand_landmark.evaluator
R="$O/evaluation"
mkdir -p "$R"
python3 -m "$E.full" prepare --archive "$D" --output "$R/labels.json" >"$R/prepare.log"
T=x5
V=11
EXT=bin
mkdir -p "$R/$T"
python3 -m "$E.pins" --dataset "$R/labels.json" --target "$T" --export-dir "$O" \
  --output "$R/$T/default.pins.json"
python3 -m "$E.full" predict --dataset "$R/labels.json" --root "$D" --target onnx \
  --palm "$O/palm_$V.onnx" --landmark "$O/landmark_$V.onnx" --output "$R/fp$V"
(cd "$R" && sha256sum "fp$V"/*.json.gz >"fp$V.sha256")
```

`pins` 默认读取发布清单。评估混合精度模型时，在主机推理前给 `pins` 加上 `--local-models "$PALM" "$LANDMARK"`，先传手掌模型，再传关键点模型。

每次实验单独保存输出和校验文件，板端使用同一对模型。

#### 2. 板端运行

将 `labels.json` 传至板端，设置相同变量。`$D` 可指向压缩包或含 `evaluation/rgb` 的临时目录。脚本逐张校验 JPEG。

每批 100 帧，整批写入后再替换目标文件。仅在可信目录中续跑，跨机器恢复前请先核对原始校验值。

```bash
python3 -m "$E.full" predict --dataset "$R/labels.json" --root "$D" --target "$T" \
  --palm "$O/$T/palm/palm.$EXT" --landmark "$O/$T/landmark/landmark.$EXT" \
  --output "$R/$T/default"
(cd "$R/$T" && sha256sum default/*.json.gz >default.sha256)
```

#### 3. 主机评分

将 `default/` 和 `default.sha256` 传回主机。保留原始校验文件，供 `score.py` 核对模型、批次、图像顺序和预测哈希。

```bash
python3 -m "$E.score" --target "$T" --dataset "$R/labels.json" \
  --pins "$R/$T/default.pins.json" --fp32 "$R/fp$V" --board "$R/$T/default" \
  --output "$R/$T/default.metrics.json" >"$R/$T/default.digest"
```

#### 解读全量报告

- `pipeline` 沿用上方阈值，选最高分手掌。保留低分预测可区分手掌漏检与手部存在分数不足。
- `oracle_roi` 单独评估关键点模型。沿手腕到中指掌指关节的方向对齐真值点，以对齐后的包围框中心为中心，取长边的 1.5 倍裁成正方形。
- 两个分支分别统计漏检。检出率是返回有效手的帧占比。PCK 另计 0.05 和 0.1 两档阈值。
- EPE 分别统计各自检出集和共同检出集。
- `relative_z_mae` 以手腕为原点，各自按 20 根指骨长度的均方根归一化 Z，再计算非腕点的平均绝对偏差。该值无量纲，仅用于诊断，有别于官方 3D 榜单指标。

与相同 opset 的 FP32 基线相比，`limits` 允许 PCK@0.2、PCK@0.1、AUC 和检出率分别下降最多 4 个百分点（0.04）。`epe_limit` 允许各自检出集的 EPE 增长最多 15%。

### 多手评测

运行 `multihand.py` 时指定 `--root`、`--dataset`、`--target`、`--palm`、`--landmark` 和 `--output`。

JSON 数组每项含 `image`、`sha256` 和 `hands`。每只手提供 `xy`、镜像约定的 `label` 和可选的 `visible` 掩码。

- 每图最多预测两只手。可见点平均归一化距离 ≤ 0.2 时允许匹配，先最大化匹配数，再最小化总距离。
- 匹配时忽略左右手标签。分类准确率仅统计匹配成功的手。
- 使用单独授权的 COCO-WholeBody 标注时添加 `--wholebody`。脚本跳过 crowd 和无有效手标注的图像，并为未镜像原图交换解剖学左右手标签。
- 评估无手帧误报时，在自定义清单中加入 `hands: []` 的负样本。
