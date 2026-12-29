[English](README.md) | 简体中文

# EfficientFormerV2 图像分类

<a id="overview"></a>
## 算法与来源

EfficientFormerV2 在搜索分类网络时同时考虑精度、延迟和参数量。四个阶段采用统一的前馈网络，在高分辨率特征上计算注意力，并用注意力实现下采样。

本示例可用于照片自动标注。Python 程序从 ImageNet 的 1,000 个类别中选出最可能的 K 个，返回类别 ID、名称和分数。

[论文](https://arxiv.org/abs/2212.08059) · [snap-research/EfficientFormer](https://github.com/snap-research/EfficientFormer)

![EfficientFormerV2 架构](./test_data/EfficientFormerV2_architecture.png)

*网络结构（论文图 2）：(a) EfficientFormer
基线网络，(b) 统一 FFN，(c) 改进的 MHSA，(d)(e) 更高分辨率上的注意力，
(f) 注意力下采样。*

<a id="directory"></a>
## 目录结构

```text
efficientformerv2/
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
| `x5` | `s0`<br>`s1`<br>`s2` | 224×224 |
| `x5` | `timm-s0-snap-dist-in1k`<br>`timm-s1-snap-dist-in1k`<br>`timm-s2-snap-dist-in1k` | 224×224 |
| `s100` / `s100p` / `s600` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103`<br>`timm-s1-snap-dist-in1k-s-int16-o1-20261103`<br>`timm-s2-snap-dist-in1k-s-int16-o1-20261103` | 224×224 |

X5 默认使用 `s0`。在 S 系列板卡上，请用 `--variant` 指定对应版本。

[下载模型](model/README_cn.md#preparation)和运行推理时，请选择相同的板卡和版本。

<a id="prerequisites"></a>
## 环境前提

- 在板端使用镜像自带的 `hbm_runtime`，并准备 NumPy、OpenCV 和 PyYAML。使用中心裁剪的模型还需要 Pillow。
- 在开发机上用 `--list-models` 或 `--dry-run` 检查模型配置时，请在仓库根目录安装依赖。

```bash
python3 -m venv .venv-efficientformerv2
source .venv-efficientformerv2/bin/activate
python3 -m pip install -r samples/vision/efficientformerv2/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在可联网的 X5 板卡上，从仓库根目录运行以下命令，对示例图片 `goldfish.JPEG` 进行分类。

```bash
bash samples/vision/efficientformerv2/model/download.sh x5 s0
python3 samples/vision/efficientformerv2/runtime/python/main.py --target x5 --variant s0 \
  --img-save-path efficientformerv2-result.jpg
```

<a id="expected-results"></a>
## 预期结果

成功时退出码为 0，终端显示前 5 个类别的 ID、分数和标签，当前目录下生成标注图 `efficientformerv2-result.jpg`。省略 `--img-save-path` 时只输出文本。

![推理结果](./test_data/inference.png)

*X5 发布的参考推理结果：随仓 [goldfish.JPEG](test_data/goldfish.JPEG) 的
Rank-1 为 `goldfish`，其后依次为 tench、axolotl、rock beauty、
coral reef。*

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
