[English](README.md) | 简体中文

# 本地模型组合

<a id="artifacts"></a>
## 制品

默认双模型可从 OSS 下载或自行编译。以下路径相对于 `$O`。v2 用同一张双手图的 12 张增强图校准 Palm，用两个裁剪区域校准 Landmark。从 v1 升级请换用空目录。未提供可公开的全量精度结论。部署前请参考[配对评测协议](../evaluator/README_cn.md)。

| 目标 | OE / march | 手掌 | 关键点 | 运行时 |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="directory"></a>
## 目录结构

本目录的两份说明文档列出外部制品。

<a id="preparation"></a>
## 准备步骤

在板端仓库根目录执行。下载器依赖 PyYAML，校验两份 SHA-256，已有文件不覆盖。自行编译时跳过下载步骤。以下以 X5 为例。

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
mkdir -p "$O"
curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"
echo "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12  $O/hand.jpg" | sha256sum -c -
python3 samples/vision/hand_landmark/model/download.py --target x5 --output-dir "$O"
test -s "$O/x5/palm/palm.bin" && test -s "$O/x5/landmark/landmark.bin"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result"
python3 -m json.tool "$O/result/hands.json"
```

<a id="accompanying-files"></a>
## 伴随文件

无需标签文件。请保留导出清单以便追溯。

<a id="local-paths"></a>
## 本地路径

通过 `--palm-model` 和 `--landmark-model` 显式提供路径，使用 `--skip-palm` 时可省略检测模型。

<a id="formats-checksums"></a>
## 校验值

公开制品的 SHA-256 来自发布清单。下表链接至原始 OE 报告与板测记录。

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
cd "$O/x5"
sha256sum palm/palm.bin landmark/landmark.bin > SHA256SUMS
sha256sum -c SHA256SUMS
```

预解码双手图，每帧执行一次 Palm、两次 Landmark，不含读取、绘图和保存。C++ 每路预热 10 帧后测 100 帧，双路 FPS 为总吞吐。Python 单路预热 5 帧后测 50 帧。点击平台名查看两阶段各 500 帧的单线程和双线程测试、环境及回归结果。

| RDK | C++ 1× mean / P95 (ms) | 1× FPS | C++ 2× mean / P95 (ms) | 2× FPS | Python mean (ms) | OE |
|---|---:|---:|---:|---:|---:|---|
| [X5](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/pair_6aa49bbb30b6_94a3256166c9/v1/board.json) | 22.88 / 22.99 | 43.68 | 27.19 / 27.42 | 73.45 | 28.70 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_palm_x5_v2_6aa49bbb30b6/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_landmark_x5_v2_94a3256166c9/v2/oe_report.html) |
| [S100](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/pair_ca5f6b994f06_bdf4fab6a7d3/v1/board.json) | 16.03 / 16.38 | 62.36 | 18.45 / 18.84 | 108.30 | 19.79 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_palm_s100_v2_ca5f6b994f06/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_landmark_s100_v2_bdf4fab6a7d3/v2/oe_report.html) |
| [S100P](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/pair_f79a37f40241_0af17e1ae0f4/v1/board.json) | 13.60 / 13.90 | 73.53 | 16.25 / 16.55 | 122.96 | 16.53 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_palm_s100p_v2_f79a37f40241/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_landmark_s100p_v2_0af17e1ae0f4/v2/oe_report.html) |
| [S600](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/pair_815ee3eaeb6d_5f2578289b53/v1/board.json) | 8.30 / 8.53 | 120.51 | 8.74 / 9.19 | 226.92 | 12.75 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_palm_s600_v2_815ee3eaeb6d/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_landmark_s600_v2_5f2578289b53/v2/oe_report.html) |

```bash
python3 samples/vision/hand_landmark/model/download.py --target x5 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100 --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s100p --output-dir "$O"
python3 samples/vision/hand_landmark/model/download.py --target s600 --output-dir "$O"
```
