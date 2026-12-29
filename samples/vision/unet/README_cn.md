[English](README.md) | 简体中文

# UNet 模型说明

<!-- public-specification-20261105 -->
本次新增的独立 S100 规格、下载与运行命令见 [公开转换规格](conversion/public-20261105.md)。以下旧规格及测试记录保留原含义。

<a id="overview"></a>
## 算法与来源

UNet 使用带跳跃连接的编码器与解码器，结合高层语义与精细空间信息。本示例采用 ResNet 主干，在 RDK X5 上进行 Pascal VOC 21 类语义分割，提供五种主干的模型、转换配方与 Python 推理。

- UNet 论文：[U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- ResNet 论文：[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- 参考实现：[bubbliiiing/unet-pytorch](https://github.com/bubbliiiing/unet-pytorch)

<a id="directory"></a>
## 目录结构

```text
unet/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

训练工具与生成的中间产物维护在本示例之外。仓库不提交权重文件、ONNX、
校准数据、编译后的 BIN 或完整评测数据集；预编译 BIN 通过 `model/` 中的脚本下载。

<a id="support-matrix"></a>
## 支持的模型

| Target | Variants | Python | C++ |
| --- | --- | --- | --- |
| x5 | resnet18/34/50/101/152 | supported | not-supported |
| s100 / s100p / s600 | — | not-supported | not-supported |

### 部署合同

| 项目 | 约定 |
| --- | --- |
| 目标平台 | RDK X5，`bayes-e` |
| 训练输入 | RGB float32 NCHW `[1, 3, 512, 512]`，缩放系数 `1/255` |
| Runtime 输入 | 512 × 512 packed NV12 |
| 输出 | float32 NCHW logits `[1, 21, 512, 512]` |
| 后处理 | 沿类别维执行 `argmax` |

### 主干支持状态

| Backbone | 当前状态 |
| --- | --- |
| ResNet18 | X5 预编译 BIN；Python 推理、ONNX 导出与 PTQ 配置 |
| ResNet34 | X5 预编译 BIN；Python 推理、ONNX 导出与 PTQ 配置 |
| ResNet50 | X5 预编译 BIN；Python 推理、ONNX 导出与 PTQ 配置 |
| ResNet101 | X5 预编译 BIN；Python 推理、ONNX 导出与 PTQ 配置 |
| ResNet152 | X5 预编译 BIN；Python 推理、ONNX 导出与 PTQ 配置 |

上游 ResNet50 VOC 权重文件可从
[`unet-pytorch` v1.0 release](https://github.com/bubbliiiing/unet-pytorch/releases/download/v1.0/unet_resnet_voc.pth)
下载，SHA256 为
`556a74b8379c40cbc76af7a1faab84d1316f02b7d93290b5f1f724ff922faacb`。
新训练变体使用 torchvision ImageNet 编码器初始化；训练收据必须记录准确的
torchvision 版本与权重标识。

<a id="prerequisites"></a>
## 环境前提

RDK X5、RDK OS 3.5.0+、板端配套 hbm_runtime、Python 3.10+，以及 NumPy、OpenCV、PyYAML；评估另需 Pillow，PyTorch/ONNX 后端依各自环境安装。最低内存/磁盘预算以实际运行为准；请预留所选 BIN、输出以及自行准备的数据集空间。

<a id="quickstart"></a>
## 快速体验

在仓库根目录显式准备模型后运行，不再隐式下载。输入图片已随仓库提供。

```bash
# cwd: repository root
bash samples/vision/unet/model/download.sh --target x5 --variant resnet18
python3 samples/vision/unet/runtime/python/main.py --target x5 --variant resnet18
```

退出 0 后查看 `unet_mask.png`、`unet_result.png` 和 `unet_runtime_report.json`。

<a id="expected-results"></a>
## 预期结果

掩码是固定 512×512 uint8 类别 ID 0..20，不自动恢复原图尺寸；叠加图也在模型分辨率。JSON 包含制品身份、实际元数据、出现类别、输出路径和包括前后处理的耗时。该耗时不是纯 BPU 延迟。

<a id="entry-points"></a>
## 模型转换（Model Conversion）

仓库已经提供五个 backbone 的预编译模型，普通用户可以跳过转换。需要复现权重文件
导出、校准、checker 和 makertbin 的开发者请阅读[转换文档](./conversion/README_cn.md)。

## 模型推理（Runtime）

本示例当前提供基于 `hbm_runtime` 的 Python 实现。环境配置、默认路径、CLI 参数、
输出文件和可复用接口见
[runtime/python/README_cn.md](./runtime/python/README_cn.md)。

## 模型评估

统一 evaluator 可以使用同一份 Pascal VOC 清单评测 PyTorch 权重文件、
ONNX 或 X5 BIN，详见[evaluator/README_cn.md](./evaluator/README_cn.md)。

## 参考结果

ResNet18 在 Pascal VOC 验证集的 1,449 张图片上使用 RDK X5 PTQ 得到 0.617198 mIoU，详见[各骨干网络的精度与测速条件](evaluator/README_cn.md#reference-results)。

<a id="license"></a>
## License

本示例遵循仓库顶层 [Apache License 2.0](../../../LICENSE)。参考 UNet 实现派生自
[`bubbliiiing/unet-pytorch`](https://github.com/bubbliiiing/unet-pytorch) 的
commit `5bcd6b4c832648beed1b92e78ed1e85c56343eca`，并保留其 MIT 条款。

<details>
<summary>UNet 派生代码的 MIT 声明</summary>

```text
MIT License

Copyright (c) 2021 Bubbliiiing

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
