[English](README.md) | 简体中文

# 手部关键点

<a id="overview"></a>
## 模型与来源

本样例使用 [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) 定位手掌，再对每个裁剪区域估计 21 个关键点与左右手。两个网络在同一流水线中执行。

<a id="directory"></a>
## 目录结构

`conversion/` 负责导出与编译，`model/` 说明制品映射，`runtime/` 提供 Python 和 C++ 入口，`test_data/` 说明输入，`evaluator/` 计算指标，`tests/` 验证几何和 SDK 行为。

<a id="support-matrix"></a>
## 目标组合

默认双模型可从 OSS 下载或自行编译。以下路径相对于 `$O`。v2 用同一张双手图的 12 张增强图校准 Palm，用两个裁剪区域校准 Landmark。从 v1 升级请换用空目录。

Web 仅提供部署模型、运行性能与转换报告。精度评测在代码库中按[配对评测协议](evaluator/README_cn.md)复现。端到端评测使用同一批原图，比较匹配的 FP32 ONNX 与板端双模型。检出率、PCK@0.2、PCK@0.1 和 AUC 的降幅分别不得超过 4 个百分点，EPE 增幅不得超过 15%。这些阈值仅用于本地验收。单手数据不能验证多手或左右手分类。

| 目标 | OE / march | 手掌 | 关键点 | 运行时 |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="prerequisites"></a>
## 前置条件

使用与板卡匹配的 RDK Ubuntu 22.04 或 24.04 镜像、Python 3.10+、NumPy、OpenCV 4 及镜像自带的板端 `hbm_runtime`，保留系统 SDK。

<a id="quickstart"></a>
## 快速体验

以下命令从仓库根目录执行。主机 FP32 快速体验使用 Python 3.11 虚拟环境。

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
python3 -m pip install numpy==1.26.4 onnx==1.16.2 onnxruntime==1.19.2 tflite==2.18.0 tflite-runtime==2.14.0 opencv-python-headless==4.10.0.84 PyYAML
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$O"
mkdir -p "$O"
curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"
echo "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12  $O/hand.jpg" | sha256sum -c -
export O
python3 - <<'END'
import os, cv2
from pathlib import Path
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline
root = Path(os.environ["O"])
model = HandPipeline(root/"palm_11.onnx", root/"landmark_11.onnx", "onnx")
try:
    print(model.predict(cv2.imread(str(root/"hand.jpg"))))
finally:
    model.close()
END
```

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

<a id="expected-results"></a>
## 输出与骨架

成功退出码为 0，打印 JSON 数组并默认保存到 `outputs/hands.json`。每只手含存在概率 `hand_flag`、右手概率 `handedness`、标签 `label`（≥ 0.5 为 Right，否则为 Left）与 `landmarks`（21 组 XYZ）。XY 是以原图左上角为原点的像素坐标，Z 为按 ROI 边长 / 224 缩放的相对深度，越小越靠近相机。标签沿用 MediaPipe 镜像自拍约定，非镜像相机若需要解剖学左右手应交换标签。空数组表示没有通过阈值的手，错误返回非零。

192×192 等比例缩放采用连续尺度与黑边。SSD 在步长 8 和 16 的每个网格分别放 2 和 6 个锚点。经 sigmoid 与稳定排序的贪心 NMS 后，用手腕指向中指掌指关节的向量计算 θ = atan2(dx, −dy)。中心沿此方向偏移半个框高，边长取长边的 2.6 倍。仿射逆映射以双线性插值和黑边采样 224×224。先按分数取最多 `--max-hands` 个候选，再过滤存在概率。

| 区域 | 顺序相连的索引 |
| --- | --- |
| 掌骨 | 0–5–9–13–17–0 |
| 拇指 | 0–1–2–3–4 |
| 食指 | 5–6–7–8 |
| 中指 | 9–10–11–12 |
| 无名指 | 13–14–15–16 |
| 小指 | 17–18–19–20 |

<a id="entry-points"></a>
## 使用指南

[model](model/README_cn.md) · [conversion](conversion/README_cn.md) · [runtime/python](runtime/python/README_cn.md) · [runtime/cpp](runtime/cpp/README_cn.md) · [test_data](test_data/README_cn.md) · [evaluator](evaluator/README_cn.md)

```bash
python3 -m unittest discover -s samples/vision/hand_landmark/tests -v
```

<a id="license"></a>
## 许可

[Apache-2.0](../../../LICENSE) · [MediaPipe](conversion/UPSTREAM_NOTICE.md)
