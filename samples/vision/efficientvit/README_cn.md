[English](README.md) | 简体中文

# EfficientViT 图像分类

<a id="overview"></a>
## 算法与来源

微软亚洲研究院的 EfficientViT 通过级联组注意力减少视觉 Transformer 的访存开销。各注意力头处理不同的通道组，并将输出传给下一个头。批归一化便于推理时融合算子。

本示例可用于照片自动标注。Python 程序从 ImageNet 的 1,000 个类别中选出最可能的 K 个，返回类别 ID、名称和分数。

[论文](https://arxiv.org/abs/2305.07027) · [microsoft/Cream/EfficientViT](https://github.com/microsoft/Cream/tree/main/EfficientViT)

![运行时剖析](./test_data/comparison_between_transformer_and_cnn.png)

*运行时剖析（论文图 2）：访存受限算子（红色标注）在
Swin-T/DeiT-T 延迟中占比很大 — 正是 EfficientViT 要削减的开销。*

![MHSA 占比研究](./test_data/mhsa_computation.jpg)

*MHSA 占比研究（论文图 3）：降尺度的 Swin-T/DeiT-T 基线在不同 MHSA 层
占比下的 top-1 精度 — 单纯减少 MHSA 层并不能直接得到高效设计，这正是
改用级联组注意力的动机。*

![EfficientViT 架构](./test_data/efficientvit_msra_architecture.png)

*EfficientViT 总览（论文图 6）：(a) 带重叠 patch embedding 的三阶段
网络，(b) 三明治布局块，(c) 逐头级联、拼接投影的级联组注意力。*

<a id="directory"></a>
## 目录结构

```text
efficientvit/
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
| `x5` | `m5` | 224×224 |
| `x5` | `timm-m5-r224-in1k` | 224×224 |
| `s100` / `s100p` / `s600` | `timm-m5-r224-in1k-s-int16-o1-20261103` | 224×224 |

X5 默认使用 `m5`。在 S 系列板卡上，请用 `--variant` 指定对应版本。

[下载模型](model/README_cn.md#preparation)和运行推理时，请选择相同的板卡和版本。

<a id="prerequisites"></a>
## 环境前提

- 在板端使用镜像自带的 `hbm_runtime`，并准备 NumPy、OpenCV 和 PyYAML。使用中心裁剪的模型还需要 Pillow。
- 在开发机上用 `--list-models` 或 `--dry-run` 检查模型配置时，请在仓库根目录安装依赖。

```bash
python3 -m venv .venv-efficientvit
source .venv-efficientvit/bin/activate
python3 -m pip install -r samples/vision/efficientvit/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在可联网的 X5 板卡上，从仓库根目录运行以下命令，对示例图片 `hook.JPEG` 进行分类。

```bash
bash samples/vision/efficientvit/model/download.sh x5 m5
python3 samples/vision/efficientvit/runtime/python/main.py --target x5 --variant m5 \
  --img-save-path efficientvit-result.jpg
```

<a id="expected-results"></a>
## 预期结果

成功时退出码为 0，终端显示前 5 个类别的 ID、分数和标签，当前目录下生成标注图 `efficientvit-result.jpg`。省略 `--img-save-path` 时只输出文本。

![推理结果](./test_data/inference.png)

*X5 发布的参考推理结果：随仓 [hook.JPEG](test_data/hook.JPEG) 的
Rank-1 为 `hook`，其后依次为 crane、chain、seashore、dock。*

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
