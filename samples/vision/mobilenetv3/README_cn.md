[English](README.md) | 简体中文

# MobileNetV3 图像分类

<a id="overview"></a>
## 算法与来源

MobileNetV3 通过神经架构搜索和 NetAdapt 选择适合移动端图像分类的模块。倒残差块中的 SE 注意力机制会调整各通道的权重，h-swish 激活函数则降低了计算开销。

- **模型变体**包括 MobileNetV3-Large-100、MobileNetV3-Small-100（timm 检查点，INT16 激活、INT8 权重）。
- **分类输出**为 ImageNet-1k 的 Top-K 类别 ID、标签和置信度。
- **Python** 支持 S100、S100P 和 S600。
- **来源**包括 [timm/models/mobilenetv3.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/mobilenetv3.py) · [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244)

![MobileNetV3 块](./test_data/MobileNetV3_architecture.png)

*MobileNetV3 块：在残差路径上施加
squeeze-and-excite 的倒残差块 — 在 NL depthwise 3×3 之后，全局池化加
FC-ReLU / FC-hard-sigmoid 门控作用于扩展通道，门控结果再经最后的 NL 1×1
投影输出（非线性按层选择）。*

<a id="directory"></a>
## 目录结构

```text
mobilenetv3/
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
| MobileNetV3-Large | 224x224 | — | ✓ | ✓ | ✓ |
| MobileNetV3-Small | 224x224 | — | ✓ | ✓ | ✓ |

运行时覆盖：Python CLI 通过 `--target auto|s100|s100p|s600` 和
`--variant large|small`（默认 `large`）覆盖上表全部已发布组合。S 系列在
`s100/`、`s100p/`、`s600/` 目录下发布
`mobilenetv3_<block>_100_nashe/nashm/nashp_224x224_nv12.hbm`。

<a id="prerequisites"></a>
## 环境前提

板端 Python 运行需要镜像中与板卡匹配的 `hbm_runtime`、NumPy、OpenCV-Python
和 Pillow（已发布模型要求抗锯齿双三次的短边缩放，由 Pillow 完成）；
只有真正执行模型时才导入 SDK（`--help`、`--list-models`、
`--dry-run` 与主机测试均不需要 SDK）。读取 Manifest 还需要 PyYAML。开发主机
可从 `requirements-host.txt` 安装用户态依赖：

```bash
# cwd：仓库根目录 — 成功判据：输出 "host dependencies: ok"
python3 -m venv .venv-mobilenetv3
source .venv-mobilenetv3/bin/activate
python3 -m pip install -r samples/vision/mobilenetv3/requirements-host.txt
python3 -c "import cv2, numpy, yaml, PIL; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在 S100 板卡上的一条完整路径（命令在仓库根目录执行）。前置条件：带
`hbm_runtime` 的板卡镜像与可访问 Manifest 模型服务器的网络。

```bash
# 1. 准备制品（输入：Manifest 行 s:mobilenetv3:s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm）
#    输出：samples/vision/mobilenetv3/model/s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm
#    成功判据：退出码 0 并打印文件摘要
bash samples/vision/mobilenetv3/model/download.sh s100 large

# 2. 运行分类（输入：上一步制品与内置测试图）
#    输出：stdout 上的 Top-5 类别 ID、分数、标签
#    成功判据：退出码 0 且打印 Top-5 列表
python3 samples/vision/mobilenetv3/runtime/python/main.py \
  --target s100 \
  --asset-id s:mobilenetv3:s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm \
  --model-path samples/vision/mobilenetv3/model/s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm \
  --test-img samples/vision/mobilenetv3/test_data/kit_fox.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

S100P、S600 换用对应的 `s:` 引用（见 `--list-models`）与根目录
`datasets/imagenet/` 标签。完整命令见
[runtime/python/README_cn.md](runtime/python/README_cn.md)。

<a id="expected-results"></a>
## 预期结果

运行成功后，Python 程序打印 Top-K（默认 5）类别 ID、分数和标签，退出码为 0。使用 `--img-save-path` 可保存标注图。

[支持矩阵](#support-matrix)中各板卡和变体的预期 Top-1 结果如下。

- `kit_fox.JPEG` 对应类别 278（`kit fox`）。
- `zebra_cls.jpg` 对应类别 340（`zebra`）。

![推理结果](./test_data/inference.png)

*MobileNetV3-large 模型在 RDK S100 上的参考推理结果，由 `--img-save-path` 写出：随仓
[kit_fox.JPEG](test_data/kit_fox.JPEG) 的 Rank-1 为 `kit fox`（分数 0.855），其后依次为 red fox、dingo、grey fox、lion。*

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
