[English](README.md) | 简体中文

# GoogLeNet 图像分类

<a id="overview"></a>
## 算法与来源

GoogLeNet 是 2014 年 ImageNet 分类竞赛的冠军模型。它在 22 层主干网络中使用 Inception 模块，融合多个尺度的特征，适合识别画面中大小不同的物体。

本示例使用 Python 对单张图片进行 ImageNet-1k 分类，可将排名前五的标签标注在图片上。

- **论文**: [Going Deeper with Convolutions](https://arxiv.org/abs/1409.4842)
- **参考实现**: [torchvision/models/googlenet.py](https://github.com/pytorch/vision/blob/main/torchvision/models/googlenet.py)

![Inception](./test_data/GoogLeNet_architecture.png)

论文图 2 展示了 Inception 的四条并行分支。模块在 3×3 和 5×5 卷积前以及池化后用 1×1 卷积降维，再拼接各分支的输出。

<a id="directory"></a>
## 目录结构

```text
googlenet/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评测步骤与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── tests/  # 自动化测试
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── requirements-host.txt  # Python 依赖
```

<a id="support-matrix"></a>
## 支持矩阵

| 目标板卡 | Python `--variant` | 模型输入 | 格式 |
| --- | --- | --- | --- |
| `x5` | `googlenet`（默认） | 打包 NV12 224×224 | `.bin` |
| `s100` / `s100p` / `s600` | `torchvision-021-crop224-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |

S 系列板卡需同时指定 `--target` 和表中的完整 `--variant`，命令见[模型准备](model/README_cn.md#preparation)。

S 系列 HBM 可下载并通过 `--dry-run` 查看配置。Python 分类器未传入中心裁剪所需的短边尺寸 256，以下推理示例使用 X5。

<a id="prerequisites"></a>
## 前提

请使用完整仓库和板卡镜像自带的 Python 环境，准备 `hbm_runtime`、NumPy、OpenCV 和 PyYAML，并为模型和输出图片预留空间。

在开发机上，从仓库根目录安装主机工具依赖。仅重新转换模型时需要 OpenExplorer（OE）。

```bash
# 在仓库根目录运行
python3 -m venv .venv-googlenet
source .venv-googlenet/bin/activate
python3 -m pip install -r samples/vision/googlenet/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速开始

在 X5 上进入仓库根目录，下载模型并对随附图片进行分类。

```bash
# 在仓库根目录运行
bash samples/vision/googlenet/model/download.sh x5 googlenet
python3 samples/vision/googlenet/runtime/python/main.py \
  --target x5 --variant googlenet \
  --test-img samples/vision/googlenet/test_data/indigo_bunting.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --img-save-path googlenet-result.jpg
```

<a id="expected-results"></a>
## 预期结果

成功时程序以退出码 0 结束，打印前五名的类别 ID、softmax 分数和标签，并保存 `googlenet-result.jpg`。省略 `--img-save-path` 时只在终端显示结果。

在 X5 发布示例中，`indigo_bunting.JPEG` 的首选类别为 14 (indigo bunting)。

![X5 Top-5 — 14 (indigo bunting)](./test_data/inference.png)

<a id="performance"></a>
## 性能数据

x5-v1.1.3 的 Top-1 精度、延迟、帧率和测试条件见 [X5 参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口

- [模型文件与下载](model/README_cn.md)
- [Python 命令与接口](runtime/python/README_cn.md)
- [导出与量化](conversion/README_cn.md)
- [数据集与评测](evaluator/README_cn.md)

<a id="license"></a>
## 许可

示例代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。再分发前请核对转换配置中的原始声明以及各模型权重的上游许可。另见 [TorchVision 声明](conversion/UPSTREAM_NOTICE.md)。
