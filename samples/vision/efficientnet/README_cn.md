[English](README.md) | 简体中文

# EfficientNet 图像分类

<a id="overview"></a>
## 算法与来源

EfficientNet 以神经架构搜索得到的网络为基础，按固定比例同时调整深度、宽度和输入分辨率。面向边缘设备的 Lite 系列提供多种输入尺寸。

本示例可用于照片自动标注。Python 程序从 ImageNet 的 1,000 个类别中选出最可能的 K 个，返回类别 ID、名称和分数。

- [论文](https://arxiv.org/abs/1905.11946)
- [TensorFlow TPU EfficientNet-Lite](https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet)
- [EfficientNet-PyTorch](https://github.com/lukemelas/EfficientNet-PyTorch)

![模型缩放](./test_data/efficientnet_architecture.png)

*复合缩放（论文图 2）：基础网络 (a)、传统单维缩放 (b)–(d)，以及按
固定比例统一缩放宽度、深度和分辨率的复合缩放 (e)。*

<a id="directory"></a>
## 目录结构

```text
efficientnet/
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
## 支持矩阵

| 目标板卡 | Python `--variant` | NV12 输入 |
| --- | --- | --- |
| `x5` | `b2`<br>`b3`<br>`b4` | 224×224 |
| `x5` | `timm-b2-ra-in1k`<br>`timm-b3-ra2-in1k`<br>`timm-b4-ra2-in1k` | 224×224 |
| `s100` / `s100p` / `s600` | `timm-b2-ra-in1k-s-int16-o1-20261103`<br>`timm-b3-ra2-in1k-s-int16-o1-20261103`<br>`timm-b4-ra2-in1k-s-int16-o1-20261103` | 224×224 |
| `s100` / `s600` | `lite0` | 224×224 |
| `s100` / `s600` | `lite1` | 240×240 |
| `s100` / `s600` | `lite2` | 260×260 |
| `s100` / `s600` | `lite3` | 300×300 |
| `s100` / `s600` | `lite4` | 380×380 |

X5 默认使用 `b2`，S100 和 S600 默认使用 `lite0`。在 S100P 上，请用 `--variant` 指定对应的 `timm-` 版本。

[下载模型](model/README_cn.md#preparation)和运行推理时，请选择相同的板卡和版本。

<a id="prerequisites"></a>
## 环境前提

- 在板端使用镜像自带的 `hbm_runtime`，并准备 NumPy、OpenCV 和 PyYAML。使用中心裁剪的模型还需要 Pillow。
- 在开发机上用 `--list-models` 或 `--dry-run` 检查模型配置时，请在仓库根目录安装依赖。

```bash
python3 -m venv .venv-efficientnet
source .venv-efficientnet/bin/activate
python3 -m pip install -r samples/vision/efficientnet/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在可联网的 X5 板卡上，从仓库根目录运行以下命令，对示例图片 `Scottish_deerhound.JPEG` 进行分类。

```bash
bash samples/vision/efficientnet/model/download.sh x5 b2
python3 samples/vision/efficientnet/runtime/python/main.py --target x5 --variant b2 \
  --img-save-path efficientnet-result.jpg
```

<a id="expected-results"></a>
## 预期结果

成功时退出码为 0，终端显示前 5 个类别的 ID、分数和标签，当前目录下生成标注图 `efficientnet-result.jpg`。省略 `--img-save-path` 时只输出文本。

默认样图的前 5 个结果中应包含鹿猎犬。下方 X5 示例使用 `--test-img samples/vision/efficientnet/test_data/redshank.JPEG`。

![推理结果](./test_data/inference.png)

*X5 发布的参考推理结果：随仓 [redshank.JPEG](test_data/redshank.JPEG)
的 Rank-1 为 `redshank`，其后依次为 ruddy turnstone、water ouzel、
oystercatcher、dowitcher。*

<a id="performance"></a>
各版本已发布的 Top-1 精度、延迟、吞吐量及测试条件见[评估参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口

- 模型准备：[model/README_cn.md](model/README_cn.md)
- Python 运行时：[runtime/python/README_cn.md](runtime/python/README_cn.md)
- 转换：[conversion/README_cn.md](conversion/README_cn.md)
- 评估：[evaluator/README_cn.md](evaluator/README_cn.md)

<a id="license"></a>
## 许可说明

示例代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。模型和权重遵循上游项目及[各权重版本](conversion/README_cn.md#source-model)的许可条款。
