[English](README.md) | 简体中文

# MobileNetV4 图像分类

<a id="overview"></a>
## 算法与来源

MobileNetV4 使用通用倒瓶颈（UIB）进行移动端图像分类。通过组合两个可选的逐通道卷积层，UIB 可构成倒瓶颈、ConvNeXt、FFN 或 ExtraDW 模块。

论文还介绍了混合模型使用的移动端多查询注意力（Mobile Multi-Query Attention）。本示例提供三个卷积版本。

- **模型变体**包括 Conv-Small、Conv-Medium 和 Conv-Large（timm 检查点，INT8）。
- **分类输出**为 ImageNet-1k 的 Top-K 类别 ID、标签和置信度。
- **Python** 支持 X5、S100、S100P 和 S600。
- **来源**包括 [timm/models/mobilenetv3.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/mobilenetv3.py) · [MobileNetV4 -- Universal Models for the Mobile Ecosystem](https://arxiv.org/abs/2404.10518)

![MobileNetV4 UIB 块](./test_data/MobileNetV4_architecture.png)

*Universal Inverted Bottleneck 块（论文图 4）：带两个可选 depthwise
层的 UIB 块、其
Extra-DW / Inverted Bottleneck / ConvNeXt / FFN 实例化，以及替代的
fused IB。*

<a id="directory"></a>
## 目录结构

```text
mobilenetv4/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── tests/  # 自动化测试
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── requirements-host.txt  # Python 依赖
```

<a id="support-matrix"></a>
## 支持范围

下表列出本 Sample 已发布的模型；`—` 表示该组合未发布。

| 模型 | 输入 | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| MobileNetV4-conv-small | 224x224 | ✓ | ✓ | ✓ | ✓ |
| MobileNetV4-conv-medium | 224x224 | ✓ | ✓ | ✓ | ✓ |
| MobileNetV4-conv-large | 256x256 | ✓ | ✓ | ✓ | ✓ |

运行时覆盖：Python CLI 通过 `--target auto|x5|s100|s100p|s600` 和
`--variant small|medium|large`（默认 `small`）覆盖上表全部组合。X5 发布
`mobilenetv4_conv_<size>_bayese_<input>_nv12.bin`；S 系列在 `s100/`、`s100p/`、
`s600/` 目录下发布
`mobilenetv4_conv_<size>_nashe/nashm/nashp_<input>_nv12.hbm`。

<a id="prerequisites"></a>
## 环境前提

板端 Python 运行需要镜像中与板卡匹配的 `hbm_runtime`、NumPy、OpenCV-Python
和 Pillow（已发布模型要求抗锯齿双三次的短边缩放，由 Pillow 完成）；
只有真正执行模型时才导入 SDK（`--help`、`--list-models`、
`--dry-run` 均不需要 SDK）。读取 Manifest 还需要 PyYAML。开发主机
可从 `requirements-host.txt` 安装用户态依赖：

```bash
# cwd：仓库根目录 — 预期输出 "host dependencies: ok"
python3 -m venv .venv-mobilenetv4
source .venv-mobilenetv4/bin/activate
python3 -m pip install -r samples/vision/mobilenetv4/requirements-host.txt
python3 -c "import cv2, numpy, yaml, PIL; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在 X5 板卡上的一条完整路径（命令在仓库根目录执行）。前置条件：带
`hbm_runtime` 的板卡镜像与可访问 Manifest 模型服务器的网络。

```bash
# 1. 准备制品（输入：Manifest 行 x5:mobilenetv4:mobilenetv4_conv_small_bayese_224x224_nv12.bin）
#    输出：samples/vision/mobilenetv4/model/mobilenetv4_conv_small_bayese_224x224_nv12.bin
#    输出：退出码 0 并打印文件摘要
bash samples/vision/mobilenetv4/model/download.sh x5 small

# 2. 运行分类（输入：上一步制品与内置测试图）
#    输出：stdout 上的 Top-5 类别 ID、分数、标签
#    输出：退出码 0 且打印 Top-5 列表
python3 samples/vision/mobilenetv4/runtime/python/main.py \
  --target x5 \
  --asset-id x5:mobilenetv4:mobilenetv4_conv_small_bayese_224x224_nv12.bin \
  --model-path samples/vision/mobilenetv4/model/mobilenetv4_conv_small_bayese_224x224_nv12.bin \
  --test-img samples/vision/mobilenetv4/test_data/great_grey_owl.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

S100、S100P、S600 换用对应的 `s:` 引用（见 `--list-models`）与根目录
`datasets/imagenet/` 标签。完整命令见
[runtime/python/README_cn.md](runtime/python/README_cn.md)。

<a id="expected-results"></a>
## 预期结果

运行成功后，Python 程序打印 Top-K（默认 5）类别 ID、分数和标签，退出码为 0。使用 `--img-save-path` 可保存标注图。

[支持矩阵](#support-matrix)中各板卡和变体的预期 Top-1 结果如下。

- `great_grey_owl.JPEG` 对应类别 24（`great grey owl`）。
- `zebra_cls.jpg` 对应类别 340（`zebra`）。

![推理结果](./test_data/inference.png)

*Small 模型在 RDK X5 上的参考推理结果，由 `--img-save-path` 写出：随仓
[great_grey_owl.JPEG](test_data/great_grey_owl.JPEG) 的 Rank-1 为
`great grey owl`（分数 0.957），其后依次为 vulture、cheetah、lynx、
prairie chicken。*

<a id="performance"></a>
## 性能数据

各模型的参数量、ImageNetV2 Top-1 / Top-5 精度、板端推理延迟和吞吐量见[评测参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口

- 模型准备：[model/README_cn.md](model/README_cn.md)
- Python 运行：[runtime/python/README_cn.md](runtime/python/README_cn.md)
- 转换：[conversion/README_cn.md](conversion/README_cn.md)
- 评估：[evaluator/README_cn.md](evaluator/README_cn.md)

<a id="license"></a>
## 许可

样例代码遵循仓库顶层的 [Apache-2.0 许可](../../../LICENSE)。平台发布清单中的模型和权重遵循[上游项目](#overview)的许可条款，再分发前请核对适用条款。
