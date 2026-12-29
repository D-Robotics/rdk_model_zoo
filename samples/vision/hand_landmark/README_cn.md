[English](README.md) | 简体中文

# Hand Landmark（21 点手部关键点估计）

<a id="overview"></a>
## 算法与来源

**手部关键点估计（Hand Landmark Estimation）** 从单张图像中实时检测每只手的 21 个解剖学关节点（覆盖手腕、指节与指尖）并判别左右手，常用于隔空手势识别、XR/AR 交互控制以及机器人灵巧手遥操作。

本 Sample 采用经典的 **手掌检测 + 关键点回归** 两阶段串联流水线：第一阶段手掌检测模型先定位手掌位置与朝向并裁出旋转对齐的手部区域，第二阶段关键点模型在对齐裁剪图上精细回归 21 点二维坐标、相对深度与左右手置信度，大幅提升任意手部角度下的定位稳定性。

- **双阶段串联**：192×192 手掌检测 + 224×224 手部关键点回归，支持单图多手（默认最多 2 只手）。
- **支持平台与语言**：覆盖 RDK X5 / S100 / S100P / S600 全系列 BPU 推理，提供 Python 与 C++ 双语言实现。
- **官方来源**：[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)（[v1 任务包声明](conversion/UPSTREAM_NOTICE.md)）

<a id="directory"></a>
## 目录结构

```text
hand_landmark/
├── model/            # 双模型下载与 SHA-256 校验
├── runtime/
│   ├── python/       # Python 命令行入口与双阶段流水线
│   └── cpp/          # C++ 接口、SDK 适配与 CMake 构建
├── conversion/       # ONNX 导出、校准与 OE 编译
├── evaluator/        # FreiHAND 精度评测与全平台性能表
├── test_data/        # 样图获取与输入说明
└── tests/            # 几何变换、命令行与模拟 SDK 测试
```

<a id="support-matrix"></a>
## 支持矩阵

按目标板卡下载或本地编译配对的 `palm` 与 `landmark` 模型，下表路径相对于输出目录 `$O`：

| 板卡 | OE / march | 手掌检测模型 | 关键点回归模型 | 运行时 |
| --- | --- | --- | --- | --- |
| `x5` | 1.2.8 / bayes-e | `x5/palm/palm.bin` | `x5/landmark/landmark.bin` | Python / C++ |
| `s100` | 3.7.0 / nash-e | `s100/palm/palm.hbm` | `s100/landmark/landmark.hbm` | Python / C++ |
| `s100p` | 3.7.0 / nash-m | `s100p/palm/palm.hbm` | `s100p/landmark/landmark.hbm` | Python / C++ |
| `s600` | 3.7.0 / nash-p | `s600/palm/palm.hbm` | `s600/landmark/landmark.hbm` | Python / C++ |

<a id="prerequisites"></a>
## 环境前提

- **板卡与系统**：匹配板卡的 RDK Ubuntu 22.04 或 24.04 镜像及随附 DNN/UCP SDK。
- **Python 依赖**：Python 3.10+、NumPy、OpenCV 4、板端 `hbm_runtime`，下载脚本需 PyYAML。
- **C++ 依赖**：CMake ≥ 3.16、C++17 编译器与 OpenCV 4 开发包。

<a id="quickstart"></a>
## 快速体验

在 RDK X5 的仓库根目录下载配对模型与 MediaPipe 样图并运行推理（脚本自动校验三份文件的 SHA-256）：

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark

# 1. 下载手掌检测 + 关键点回归双模型与样图
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image

# 2. 运行 Python 双阶段手部关键点估计
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result"
```

<a id="expected-results"></a>
## 预期结果

推理成功后退出码为 0，终端打印 JSON 数组并保存至 `$O/result/hands.json`，包含每只手的 21 组 `(x, y, z)` 坐标、存在置信度与左右手标签（未检出手部时为空数组）。

按下方 21 点索引依次连线即可在原图绘制手部骨架；四款板卡的[板端延迟与吞吐量（FPS）实测表](evaluator/README_cn.md#reference-results)及 [FreiHAND 精度对比命令](evaluator/README_cn.md#command)见评测说明。

| 区域 | 顺序相连的索引 |
| --- | --- |
| 掌骨 | 0–5–9–13–17–0 |
| 拇指 | 0–1–2–3–4 |
| 食指 | 5–6–7–8 |
| 中指 | 9–10–11–12 |
| 无名指 | 13–14–15–16 |
| 小指 | 17–18–19–20 |

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md) —— 双模型下载命令、目录路径与 SHA-256 校验值。
- [Python 推理](runtime/python/README_cn.md) —— CLI 参数、三阶段接口与集成示例。
- [C++ 推理](runtime/cpp/README_cn.md) —— CMake 构建、运行与资源生命周期管理。
- [模型转换](conversion/README_cn.md) —— ONNX 导出、校准数据与 OE 编译配方。
- [评测](evaluator/README_cn.md) —— 四款板卡延迟/吞吐表与 FreiHAND 精度对比。
- [测试输入](test_data/README_cn.md) —— 示例照片与自定义手部图像说明。

<a id="license"></a>
## 许可说明

示例代码遵循仓库 [Apache-2.0 许可](../../../LICENSE)。模型授权与再分发要求见 [MediaPipe 许可说明](conversion/UPSTREAM_NOTICE.md)。
