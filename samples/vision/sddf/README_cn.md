[English](README.md) | 简体中文

# SDDF（开放词汇伪装目标检测）

<a id="overview"></a>
## 算法与来源

**开放词汇伪装目标检测（OVCOD）** 旨在复杂背景中发现颜色、纹理与环境高度融合的隐蔽目标（如藏在岩石或草丛间的野生动物、伪装障碍物等），并支持按文本词表扩展检测类别，适用于野外生态监测、安防巡检与特种机器人感知。

SDDF（Specificity-Driven Dynamic Focusing）通过对比文本语义与局部区域及整图上下文的匹配特异性，强化前景与背景的区分。板端模型在导出阶段将 OVCOD-D 的 87 类文本特征直接固化进网络，无需在板端运行文本编码器，即可在三尺度特征图上实时预测类别分数与边界框。

- **三档规模**：提供 `s`（默认）、`m`、`l` 三档模型，覆盖轻量实时检测到更高精度。
- **开箱即用**：内置 87 类 OVCOD-D 词表，自定义新类别时按[模型转换指南](conversion/README_cn.md)重新导出编译即可。
- **平台与语言**：面向 RDK X5，提供 Python 与 C++ 双语言 BPU 推理（INT8 + INT16 混合量化）。
- **官方来源**：[CVPR 2026 论文](https://arxiv.org/abs/2603.26109) · [SDDF](https://github.com/Zh1fen/SDDF) · [SDDF-RDKX5](https://github.com/Zh1fen/SDDF-RDKX5)

<a id="directory"></a>
## 目录结构

```text
sddf/
├── model/           # 预编译模型清单与下载脚本
├── runtime/
│   ├── python/      # Python 检测器与命令行入口
│   └── cpp/         # C++ 检测器、命令行入口与 CMake 构建
├── conversion/      # ONNX 导出与 X5 量化编译
├── evaluator/       # OVCOD-D 精度与板端吞吐量评测
├── test_data/       # 猫头鹰样图、类别表与实测效果图
└── tests/           # 主机单元测试与板端 Python/C++ 比对
```

<a id="support-matrix"></a>
## 支持矩阵

| 模型 | 板卡 | `--variant` | 运行语言 | 量化精度 |
| --- | --- | --- | --- | --- |
| SDDF-S | `x5` | `s`（默认） | Python / C++ | INT8 + INT16 |
| SDDF-M | `x5` | `m` | Python / C++ | INT8 + INT16 |
| SDDF-L | `x5` | `l` | Python / C++ | INT8 + INT16 |

<a id="prerequisites"></a>
## 环境前提

- **板卡与系统**：RDK X5（RDK OS ≥ 3.5.0）；单个 `.bin` 约占用 16–50 MB 磁盘空间。
- **Python 依赖**：系统 Python 3.10、板载 `hbm_runtime`、OpenCV、NumPy 与 PyYAML。
- **C++ 依赖**：CMake 3.16+、C++17、OpenCV 与 X5 DNN SDK。

<a id="quickstart"></a>
## 快速体验

在 RDK X5 的仓库根目录下载 SDDF-S，并检测内置[猫头鹰样图](test_data/owl.jpg)：

```bash
# 1. 下载模型并校验 SHA-256
bash samples/vision/sddf/model/download.sh --target x5 --variant s

# 2. 运行 Python 推理
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant s
```

切换 M 或 L 规模时，将两条命令的 `--variant` 同步改为 `m` 或 `l`。在无板卡的开发机上可运行 `bash samples/vision/sddf/runtime/python/run.sh --dry-run` 检查预处理流程。

<a id="expected-results"></a>
## 预期结果

推理成功后退出码为 0，默认在 `sddf-results/` 下输出可视化结果与结构化检测框：

- `sddf-results/result.jpg`：叠加伪装目标检测框与置信度的预览图。
- `sddf-results/detections.json`：保留检测框的原图像素坐标、类别 ID 与置信度。

![RDK X5 上的 SDDF-S 猫头鹰检测结果](test_data/inference.jpg)

三档规模的 [OVCOD-D 精度（AP）与 X5 吞吐量（FPS）](evaluator/README_cn.md#reference-results) 见评测说明。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md) —— 制品清单、下载脚本与 SHA-256 校验。
- [Python 推理](runtime/python/README_cn.md) —— 命令行参数与 `SDDFDetector` 调用示例。
- [C++ 推理](runtime/cpp/README_cn.md) —— CMake 构建、运行参数与 C++ 接口。
- [模型转换](conversion/README_cn.md) —— 自定义词表导出 ONNX 与 X5 量化编译。
- [评测](evaluator/README_cn.md) —— OVCOD-D 精度评估、板端测速与完整参考基准表。
- [上游训练指南](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.zh-CN.md) —— 训练到端侧部署完整参考。

<a id="license"></a>
## 许可说明

Model Zoo 适配代码遵循仓库 [Apache-2.0 许可](../../../LICENSE)，样图沿用 OVCOD-D 条款。

SDDF 上游代码与[部署脚本](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/LICENSE)采用 GPL-3.0，[SDDF 权重](https://huggingface.co/Zhan1fen/SDDF)采用 [GPL-3.0-only](https://www.gnu.org/licenses/gpl-3.0.html)。
