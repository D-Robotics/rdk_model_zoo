[English](README.md) | 简体中文

# 手部关键点

<a id="overview"></a>
## 算法与来源

手部关键点模型从一张图中定位每只手的 21 个关键点，覆盖手腕、指关节和指尖。可用这些点判断捏合等手势，驱动 XR/AR 交互或遥操作机器人。

第一阶段检测手掌，根据手腕和中指根部的位置确定手的朝向，裁出旋转对齐的手部区域。第二阶段回归 21 个关键点的二维像素坐标和相对深度，并判断左右手。

- **模型来源**：[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)（[v1 任务包](conversion/UPSTREAM_NOTICE.md)）
- **支持板卡**：RDK X5、S100、S100P、S600
- **运行语言**：Python、C++

<a id="directory"></a>
## 目录结构

```text
hand_landmark/
├── model/            # 双模型下载与 SHA-256 校验
├── runtime/python/   # Python 命令行与推理类
├── runtime/cpp/      # C++ 接口、SDK 适配与 CMake 构建
├── conversion/       # ONNX 导出、校准与编译
├── test_data/        # 样图获取与输入说明
├── evaluator/        # 板端性能与配对精度评测
└── tests/            # 几何变换、命令行与 SDK 适配测试
```

<a id="support-matrix"></a>
## 支持矩阵

按板卡下载或自行编译一对模型。下表路径相对于输出目录 `$O`。

| 目标 | OE / march | 手掌 | 关键点 | 运行时 |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="prerequisites"></a>
## 前置条件

- 板端使用匹配的 RDK Ubuntu 22.04 或 24.04 镜像及随附 SDK。
- Python 推理需要 Python 3.10+、NumPy、OpenCV 4 和板端 `hbm_runtime`。下载脚本需要 PyYAML。
- C++ 构建需要 CMake ≥ 3.16、C++17 编译器和 OpenCV 4 开发包。

<a id="quickstart"></a>
## 快速体验

在 X5 板端仓库根目录执行以下命令。下载脚本会校验两份模型和 MediaPipe 样图的 SHA-256。

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result"
```

<a id="expected-results"></a>
## 输出与骨架

推理成功后退出码为 0，终端打印 JSON 数组。打开 `$O/result/hands.json` 可查看每只手的 21 组 XYZ、存在概率和左右手标签。空数组表示没有手通过阈值筛选。

按下表索引依次连线即可在原图上绘制骨架。四款板卡的延迟和吞吐量见[性能表](evaluator/README_cn.md#reference-results)。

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

- [模型准备](model/README_cn.md) — 下载命令、文件名和校验值
- [Python 推理](runtime/python/README_cn.md) — 命令行、阶段接口与集成示例
- [C++ 推理](runtime/cpp/README_cn.md) — 构建、运行与资源管理
- [模型转换](conversion/README_cn.md) — 导出、校准与编译
- [测试输入](test_data/README_cn.md) — 示例照片与自有图像
- [评测](evaluator/README_cn.md) — 板端性能与 FP32 配对精度对比

<a id="license"></a>
## 许可

示例代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。模型授权与再分发要求见 [MediaPipe 许可说明](conversion/UPSTREAM_NOTICE.md)。
