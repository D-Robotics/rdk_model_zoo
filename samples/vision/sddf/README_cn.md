[English](README.md) | 简体中文

# SDDF（开放词汇伪装目标检测）

<a id="overview"></a>
## 算法与来源

SDDF（Specificity-Driven Dynamic Focusing）用于开放词汇伪装目标检测。在野生动物监测中，它能找出与背景颜色、纹理相近的动物，例如藏在岩石间的猫头鹰。

SDDF 比较类别描述与局部区域、整幅图像的匹配程度，突出目标所在区域。X5 模型在导出时嵌入 OVCOD-D 的 87 类文本特征，在三个尺度上预测类别分数和边框偏移量。

- **输入输出** · 输入单张 640 × 640 NV12 图像，输出类别、分数和检测框的原图像素坐标。
- **运行平台** · RDK X5，支持 Python 和 C++。更换词表后需[重新导出并编译](conversion/README_cn.md)。
- **官方来源** · [CVPR 2026 论文](https://arxiv.org/abs/2603.26109) · [SDDF](https://github.com/Zh1fen/SDDF) · [SDDF-RDKX5](https://github.com/Zh1fen/SDDF-RDKX5)

<a id="directory"></a>
## 目录结构

```text
sddf/
├── model/           # 预编译模型清单与下载脚本
├── runtime/
│   ├── python/      # Python 检测器与命令行入口
│   └── cpp/         # C++ 检测器、命令行入口与 CMake 构建
├── conversion/      # ONNX 导出与 X5 量化编译
├── evaluator/       # 精度与吞吐量评测
├── test_data/       # 猫头鹰样图、类别表与效果图
└── tests/           # 主机单元测试与板端 Python/C++ 结果比对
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

- RDK X5，RDK OS ≥ 3.5.0。每个 BIN 预留 16–50 MB 磁盘空间。
- 系统 Python 3.10、板载 `hbm_runtime`、OpenCV、NumPy 和 PyYAML。

<a id="quickstart"></a>
## 快速体验

在 X5 的仓库根目录下载 SDDF-S，检测[样图](test_data/owl.jpg)中的猫头鹰。使用 M 或 L 时，将两条命令的 `--variant` 同时改为 `m` 或 `l`。

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant s
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant s
```

在开发机上可运行 `bash samples/vision/sddf/runtime/python/run.sh --dry-run` 检查图像预处理，无需下载模型。

<a id="expected-results"></a>
## 预期结果

推理成功后退出码为 0。打开 `sddf-results/result.jpg` 查看猫头鹰的位置，`sddf-results/detections.json` 保存全部保留框和分数。

![RDK X5 上的 SDDF-S 猫头鹰检测结果](test_data/inference.jpg)

三个尺寸的 OVCOD-D 精度与 X5 吞吐量见[评测结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口索引

- [模型下载与校验](model/README_cn.md) · [Python 调用](runtime/python/README_cn.md) · [C++ 构建与调用](runtime/cpp/README_cn.md)
- [量化编译](conversion/README_cn.md) · [精度与速度评测](evaluator/README_cn.md) · [训练到部署指南](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.zh-CN.md)

<a id="license"></a>
## 许可说明

Model Zoo 适配代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。样图沿用 OVCOD-D 的许可。

SDDF 上游代码和[部署脚本](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/LICENSE)使用 GPL-3.0。[SDDF 权重](https://huggingface.co/Zhan1fen/SDDF)采用 [GPL-3.0-only](https://www.gnu.org/licenses/gpl-3.0.html)。
