[English](README.md) | 简体中文

# VargConvNet 图像分类

<a id="overview"></a>
## 算法与来源

VargConvNet 可在 RDK X5 上识别 ImageNet 的 1,000 类物体。它固定每组的通道数，随网络宽度调整卷积分组数，使不同层在嵌入式硬件上能复用相似的计算方式。

该分组方法见 Zhang 等人的论文 [VarGNet: Variable Group Convolutional Neural Network for Efficient Embedded Computing](https://arxiv.org/abs/1907.05653)。

<a id="directory"></a>
## 目录结构

```text
vargconvnet/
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
| `x5` | `vargconvnet`（默认） | 打包 NV12 224×224 | `.bin` |

<a id="prerequisites"></a>
## 前提

请使用完整仓库和板卡镜像自带的 Python 环境，准备 `hbm_runtime`、NumPy、OpenCV 和 PyYAML，并为模型和输出图片预留空间。

在开发机上，从仓库根目录安装主机工具依赖。仅重新转换模型时需要 OpenExplorer（OE）。

```bash
# 在仓库根目录运行
python3 -m venv .venv-vargconvnet
source .venv-vargconvnet/bin/activate
python3 -m pip install -r samples/vision/vargconvnet/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在 X5 上进入仓库根目录，下载模型并对随附图片进行分类。

```bash
# 在仓库根目录运行
bash samples/vision/vargconvnet/model/download.sh x5 vargconvnet
python3 samples/vision/vargconvnet/runtime/python/main.py \
  --target x5 --variant vargconvnet \
  --test-img samples/vision/vargconvnet/test_data/box_turtle.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --img-save-path vargconvnet-result.jpg
```

<a id="expected-results"></a>
## 预期结果

成功时程序以退出码 0 结束，打印前五名的类别 ID、softmax 分数和标签，并保存 `vargconvnet-result.jpg`。省略 `--img-save-path` 时只在终端显示结果。

在 X5 发布示例中，`box_turtle.JPEG` 的首选类别为 37 (box turtle, box tortoise)，分数为 0.8582。

![X5 Top-5 — 37 (box turtle, box tortoise)](./test_data/inference.png)

<a id="performance"></a>
## 性能数据

ImageNet 精度与延迟的测量方法见[评测指南](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口

- [模型文件与下载](model/README_cn.md)
- [Python 命令与接口](runtime/python/README_cn.md)
- [导出与量化](conversion/README_cn.md)
- [数据集与评测](evaluator/README_cn.md)

<a id="license"></a>
## 许可

示例代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。再分发前请核对转换配置中的原始声明以及各模型权重的上游许可。
