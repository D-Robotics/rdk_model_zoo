[English](README.md) | 简体中文

# MobileNetV2 图像分类

<a id="overview"></a>
## 算法与来源

MobileNetV2 用倒残差块实现轻量图像分类。每个块先用 1×1 卷积扩展通道，再做 3×3 逐通道卷积，最后经线性 1×1 瓶颈投影回低维空间。

线性投影能保留低维空间中 ReLU 可能丢弃的信息。步长为 2 的块省去快捷连接。

- **模型变体**包括 MobileNetV2-100、MobileNetV2-140（timm 检查点，INT8）。
- **分类输出**为 ImageNet-1k 的 Top-K 类别 ID、标签和置信度。
- **Python** 支持 X5、S100、S100P 和 S600，**C++** 支持 S100、S100P 和 S600。
- **来源**包括 [timm/models/efficientnet.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/efficientnet.py) · [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)

![MobileNetV2 架构](./test_data/mobilenetv2_architecture.png)

*倒残差块：stride-1 块（左）保留相加快捷
连接；stride-2 块（右）无快捷连接直接下采样，且仅最后的 1×1 投影为
线性。*

随附论文的可分离卷积演化图：

![可分离卷积块的演化](./test_data/seperated_conv.png)

*MobileNetV2 论文图 2：从标准卷积 (a) 到可分离块 (b)、带线性瓶颈的可分
离块 (c)、带扩展层的瓶颈块 (d)；斜线纹理表示不含非线性层的层。*

<a id="directory"></a>
## 目录结构

```text
mobilenetv2/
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
| MobileNetV2 (1.00) | 224x224 | ✓ | ✓ | ✓ | ✓ |
| MobileNetV2 (1.40) | 224x224 | ✓ | ✓ | ✓ | ✓ |

运行时覆盖：

- Python 覆盖上表全部组合：`--target auto|x5|s100|s100p|s600` 加
  `--variant 100|140`（默认 100）。X5 发布
  `mobilenetv2_<width>_bayese_224x224_nv12.bin`；S 系列在 `s100/`、`s100p/`、
  `s600/` 目录下发布 `mobilenetv2_<width>_nashe/nashm/nashp_224x224_nv12.hbm`。
- C++（[runtime/cpp](runtime/cpp/README_cn.md)）覆盖两个变体，仅限 S100、S100P、
  S600（`VARIANT=100|140`，默认 100）。

<a id="prerequisites"></a>
## 环境前提

板端 Python 运行需要镜像中与板卡匹配的 `hbm_runtime`、NumPy、OpenCV-Python
和 Pillow（已发布模型要求抗锯齿双三次的短边缩放，由 Pillow 完成）；
只有真正执行模型时才导入 SDK（`--help`、`--list-models`、
`--dry-run` 均不需要 SDK）。读取 Manifest 还需要 PyYAML。开发主机
可从 `requirements-host.txt` 安装用户态依赖：

```bash
# cwd：仓库根目录 — 预期输出 "host dependencies: ok"
python3 -m venv .venv-mobilenetv2
source .venv-mobilenetv2/bin/activate
python3 -m pip install -r samples/vision/mobilenetv2/requirements-host.txt
python3 -c "import cv2, numpy, yaml, PIL; print('host dependencies: ok')"
```

C++ 构建需要 CMake、C++17 编译器、OpenCV 和 `fmt` 开发包，以及板卡 SDK 的 DNN 和 UCP 头文件与库。
交叉编译时请按目标板卡传入 `-DRDK_TARGET=s100`、`-DRDK_TARGET=s100p` 或 `-DRDK_TARGET=s600`，详见 [C++ 构建说明](runtime/cpp/README_cn.md#build)。

<a id="quickstart"></a>
## 快速体验

在 X5 板卡上的一条完整路径（命令在仓库根目录执行）。前置条件：带
`hbm_runtime` 的板卡镜像与可访问 Manifest 模型服务器的网络。

```bash
# 1. 准备制品（输入：Manifest 行 x5:mobilenetv2:mobilenetv2_100_bayese_224x224_nv12.bin）
#    输出：samples/vision/mobilenetv2/model/mobilenetv2_100_bayese_224x224_nv12.bin
#    输出：退出码 0 并打印文件摘要
bash samples/vision/mobilenetv2/model/download.sh x5 100

# 2. 运行分类（输入：上一步制品与内置测试图）
#    输出：stdout 上的 Top-5 类别 ID、分数、标签
#    输出：退出码 0 且打印 Top-5 列表
python3 samples/vision/mobilenetv2/runtime/python/main.py \
  --target x5 \
  --asset-id x5:mobilenetv2:mobilenetv2_100_bayese_224x224_nv12.bin \
  --model-path samples/vision/mobilenetv2/model/mobilenetv2_100_bayese_224x224_nv12.bin \
  --test-img samples/vision/mobilenetv2/test_data/Scottish_deerhound.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

S100、S100P、S600 换用对应的 `s:` 引用（见 `--list-models`）与根目录
`datasets/imagenet/` 标签。完整命令见
[runtime/python/README_cn.md](runtime/python/README_cn.md)。
C++ 流程（S100、S100P、S600）使用 `bash samples/vision/mobilenetv2/runtime/cpp/run.sh`。

<a id="expected-results"></a>
## 预期结果

运行成功后，Python 程序打印 Top-K（默认 5）类别 ID、分数和标签，退出码为 0。使用 `--img-save-path` 可保存标注图。

[支持矩阵](#support-matrix)中各板卡和变体的预期 Top-1 结果如下。

- `Scottish_deerhound.JPEG` 对应类别 177（`Scottish deerhound`）。
- `zebra_cls.jpg` 对应类别 340（`zebra`）。

![推理结果](./test_data/inference.png)

*MobileNetV2-100 模型在 RDK X5 上的参考推理结果，由 `--img-save-path` 写出：随仓
[Scottish_deerhound.JPEG](test_data/Scottish_deerhound.JPEG) 的 Rank-1 为 `Scottish deerhound`（分数 0.930），其后依次为 Irish wolfhound、Afghan hound、Bouvier des Flandres、hyena。*

<a id="performance"></a>
## 性能数据

各模型的参数量、ImageNetV2 Top-1 / Top-5 精度、板端推理延迟和吞吐量见[评测参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口

- 模型准备：[model/README_cn.md](model/README_cn.md)
- Python 运行：[runtime/python/README_cn.md](runtime/python/README_cn.md)
- 转换：[conversion/README_cn.md](conversion/README_cn.md)
- 评估：[evaluator/README_cn.md](evaluator/README_cn.md)
- C++ 运行（S100/S100P/S600）：[runtime/cpp/README_cn.md](runtime/cpp/README_cn.md)

<a id="license"></a>
## 许可

样例代码遵循仓库顶层的 [Apache-2.0 许可](../../../LICENSE)。平台发布清单中的模型和权重遵循[上游项目](#overview)的许可条款，再分发前请核对适用条款。
