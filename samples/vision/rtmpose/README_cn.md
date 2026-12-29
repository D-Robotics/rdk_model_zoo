[English](README.md) | 简体中文

# RTMPose（自顶向下二维姿态估计）

<a id="overview"></a>
## 算法与来源

**自顶向下二维姿态估计（Top-Down 2D Pose Estimation）** 通常接在目标检测器之后，对单个人体或手部裁剪区域回归关键点坐标与置信度，广泛应用于动作识别、健身指导、手势交互与人机协作等端侧视觉场景。

RTMPose 采用轻量化 CSPNeXt 主干提取框内特征，并通过 **SimCC（Simple Coordinate Classification）** 将关键点定位转化为水平与垂直方向的一维分类，省去高分辨率二维热力图解码开销，在保持高精度的同时更适合边缘 BPU 实时部署。

- **三种任务变体**：人体 17 点 `body-17`（默认）、手部 21 点 `hand-21`、全身 133 点 `wholebody-133`。
- **支持平台与语言**：覆盖 RDK X5 / S100 / S100P / S600 全系列，提供 Python 与 C++ 双语言推理。
- **官方来源**：[OpenMMLab MMPose v1.3.2](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose)

<a id="directory"></a>
## 目录结构

```text
rtmpose/
├── model/           # 板端模型清单与下载脚本
├── runtime/
│   ├── python/      # Python 命令行入口与 RTMPose 类
│   └── cpp/         # C++ 接口、CMake 构建与启动脚本
├── conversion/      # 权重获取、ONNX 导出与 OE 量化编译
├── evaluator/       # 精度评测、板端测速与基准表
├── test_data/       # 样图与示例人体框坐标
├── tests/           # 主机回归测试与板端测速源码
└── NOTICE           # OpenMMLab 版权声明
```

<a id="support-matrix"></a>
## 支持矩阵

四款板卡均通过 Python 与 C++ 支持以下三种变体。S 系列可直接[下载 HBM](model/README_cn.md)，X5 需按指南[本地编译 BIN](conversion/README_cn.md)。

| 板卡 | march | opset | NV12 输入 | 模型文件 |
| --- | --- | --- | --- | --- |
| `x5` | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| `s100` | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| `s100p` | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| `s600` | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| `--variant` | id | 输入 H × W | `simcc_x` | `simcc_y` |
| --- | --- | --- | --- | --- |
| `hand-21` | `hand_21` | 256 × 256 | 1×21×512 | 1×21×512 |
| `body-17` | `body_17` | 256 × 192 | 1×17×384 | 1×17×512 |
| `wholebody-133` | `wholebody_133` | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="prerequisites"></a>
## 环境前提

- **板卡与系统**：配备 X5 DNN 1.24.5 或 S 系列 UCP/DNN 3.13.6 的 RDK OS 镜像。
- **Python 依赖**：Python 3.10、NumPy 1.23、OpenCV 4.6、板端 `hbm_runtime` 与 PyYAML（`python3 -m pip install PyYAML`）。
- **C++ 依赖**：CMake 3.16+、C++17、OpenCV 4.6 与对应板卡 DNN/UCP SDK。
- **本地编译**：X5 OE 1.2.8 或 S 系列 OE 3.7.0（为工具链、模型和校准图片预留数 GB 磁盘空间）。

<a id="quickstart"></a>
## 快速体验

在 RDK S100 的仓库根目录下载 `body-17`，并对样图公交车左侧人物进行姿态推理（S100P/S600 将 `TARGET` 改为 `s100p` 或 `s600`）：

```bash
export D="$HOME/rtmpose-work" TARGET=s100

# 1. 下载模型并校验 SHA-256
bash samples/vision/rtmpose/model/download.sh --target "$TARGET" --variant body-17 \
  --output-dir "$D/models"

# 2. 运行 Python 姿态估计
bash samples/vision/rtmpose/runtime/python/run.sh --target "$TARGET" --variant body-17 \
  --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 \
  --model-path "$D/models/rtmpose_body_17_${TARGET}.hbm" --output-dir "$D/results"
```

X5 用户请先按[转换指南](conversion/README_cn.md#toolchain-targets)导出、校准并编译 `.bin`，再使用相同样图与检测框运行。

<a id="expected-results"></a>
## 预期结果

运行成功后退出码为 0，终端输出 `1 × 17 × 3` 的 JSON 数组（每个关键点为原图像素坐标与置信度 `[x, y, score]`），并在 `$D/results/pose.png` 保存关键点叠加可视化图。

各板卡与三种变体的[精度指标与板端吞吐量](evaluator/README_cn.md#reference-results)见评测说明。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md) —— S 系列 HBM 下载与 SHA-256 校验。
- [Python 推理](runtime/python/README_cn.md) —— 命令行参数与 `RTMPose` 三阶段 API 示例。
- [C++ 推理](runtime/cpp/README_cn.md) —— CMake 构建、运行参数与 C++ 接口。
- [模型转换](conversion/README_cn.md) —— 上游权重获取、ONNX 导出、校准与 OE 编译。
- [评测](evaluator/README_cn.md) —— 数据集精度评测、板端测速与完整参考结果表。
- [示例输入](test_data/README_cn.md) 与 [主机测试](tests/README_cn.md) —— 测试框坐标与离线回归检查。

<a id="license"></a>
## 许可说明

示例代码遵循仓库 [Apache-2.0 许可](../../../LICENSE)，上游声明见 [NOTICE](NOTICE)。再分发前请单独核对权重与训练数据条款。
