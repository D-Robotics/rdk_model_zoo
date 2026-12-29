[English](README.md) | 简体中文

# ViT 图像分类

<a id="overview"></a>
## 算法与来源

视觉 Transformer（ViT）将图像划分为小块，通过自注意力关联相距较远的区域，识别图中的主要物体。在 S100 上，请根据分类任务选择 Python 入口。

- **CIFAR-10** 使用 `main.py`，搭配已发布的 INT8 或 INT16 NV12 模型和 10 类标签。
- **ImageNet-1k** 使用 [`imagenet.py`](runtime/python/imagenet.py)，搭配 TorchVision ViT-B/16 模型、归一化 RGB 特征图和 1,000 类标签。

[论文](https://arxiv.org/abs/2010.11929) · [官方实现](https://github.com/google-research/vision_transformer)

![ViT](test_data/readme_img/vitnet.png)

<a id="directory"></a>
## 目录结构

```text
vit/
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

| 目标板卡 | 数据集 | Python 入口 | 变体 | 模型输入 |
| --- | --- | --- | --- | --- |
| `s100` | CIFAR-10 | `main.py` | `int8`（默认）、`int16` | NV12 Y/UV 224×224 |
| `s100` | ImageNet-1k | `imagenet.py` | `tv-b16-imagenet1k-224-featuremap-int16-cpuptq-o1-20261105` | float32 RGB `[1,3,224,224]` |

两个入口均按单张图片推理。ImageNet 模型使用独立的下载和推理命令，见 [ViT-B/16 运行说明](runtime/python/README_cn.md#usage)。

<a id="prerequisites"></a>
## 前提

请使用完整仓库和板卡镜像自带的 Python 环境，准备 `hbm_runtime`、NumPy、OpenCV 和 PyYAML，并为模型和输出图片预留空间。ViT-B/16 还需安装 `Pillow>=9.1`。

在开发机上，从仓库根目录安装主机工具依赖。仅重新转换模型时需要 OpenExplorer（OE）。

```bash
# 在仓库根目录运行
python3 -m venv .venv-vit
source .venv-vit/bin/activate
python3 -m pip install -r samples/vision/vit/requirements-host.txt
```

<a id="quickstart"></a>
## 快速开始

在 S100 上进入仓库根目录，下载模型并对随附图片进行分类。

```bash
# 在仓库根目录运行
bash samples/vision/vit/model/download.sh s100 int8
python3 samples/vision/vit/runtime/python/main.py --target s100 --variant int8 \
  --test-img samples/vision/vit/test_data/airplane_0000.png \
  --label-file samples/vision/vit/test_data/cifar10_classes.names --top-k 5 \
  --img-save-path vit-result.jpg
```

<a id="expected-results"></a>
## 预期结果

成功时程序以退出码 0 结束，打印前五名的类别 ID、softmax 分数和标签，并保存 `vit-result.jpg`。省略 `--img-save-path` 时只在终端显示结果。

使用 `airplane_0000.png` 时，前五名中应包含 `airplane`。

<a id="performance"></a>
## 性能数据

ONNX 和 HBM 的 Top-1、Top-5 精度见 [CIFAR-10 参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口

- [模型文件与下载](model/README_cn.md)
- [Python 命令与接口](runtime/python/README_cn.md)
- [导出与量化](conversion/README_cn.md)
- [数据集与评测](evaluator/README_cn.md)

<a id="license"></a>
## 许可

示例代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。再分发前请核对转换配置中的原始声明以及各模型权重的上游许可。另见 [TorchVision 许可](conversion/LICENSE-TorchVision-0.23.0)。
