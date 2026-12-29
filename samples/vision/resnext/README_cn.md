[English](README.md) | 简体中文

# ResNeXt 图像分类

<a id="overview"></a>
## 算法与来源

ResNeXt-50 32×4d 适合在板端识别图像中的物体。它将残差块中的 3×3 卷积分成 32 组并行计算，在接近 ResNet-50 的计算量下学习更多种特征变换。

本示例使用 Python 对单张图片进行 ImageNet-1k 分类，可将排名前五的标签标注在图片上。

- **论文地址**: [Aggregated Residual Transformations for Deep Neural Networks](https://arxiv.org/abs/1611.05431)
- **参考实现**: [facebookresearch/ResNeXt](https://github.com/facebookresearch/ResNeXt)

![ResNeXt-50 / ResNet-50](./test_data/ResNeXt_architecture.png)

论文表 1 对比了 ResNeXt-50 和 ResNet-50。两者的参数量分别为 25.0 M 和 25.5 M，计算量分别为 4.2 G 和 4.1 G FLOPs。

<a id="directory"></a>
## 目录结构

```text
resnext/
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
| `x5` | `50_32x4d`（默认） | 打包 NV12 224×224 | `.bin` |
| `x5` | `timm-50-32x4d-a1h-in1k` | 打包 NV12 224×224 | `.bin` |
| `s100` / `s100p` / `s600` | `timm-50-32x4d-a1h-in1k-s-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |

S 系列板卡需同时指定 `--target` 和表中的完整 `--variant`，命令见[模型准备](model/README_cn.md#preparation)。

<a id="prerequisites"></a>
## 前提

请使用完整仓库和板卡镜像自带的 Python 环境，准备 `hbm_runtime`、NumPy、OpenCV 和 PyYAML，并为模型和输出图片预留空间。timm 变体还需安装 `Pillow>=9.1`。

在开发机上，从仓库根目录安装主机工具依赖。仅重新转换模型时需要 OpenExplorer（OE）。

```bash
# 在仓库根目录运行
python3 -m venv .venv-resnext
source .venv-resnext/bin/activate
python3 -m pip install -r samples/vision/resnext/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在 X5 上进入仓库根目录，下载模型并对随附图片进行分类。

```bash
# 在仓库根目录运行
bash samples/vision/resnext/model/download.sh x5 50_32x4d
python3 samples/vision/resnext/runtime/python/main.py \
  --target x5 --variant 50_32x4d \
  --test-img samples/vision/resnext/test_data/bee_eater.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --img-save-path resnext-result.jpg
```

<a id="expected-results"></a>
## 预期结果

成功时程序以退出码 0 结束，打印前五名的类别 ID、softmax 分数和标签，并保存 `resnext-result.jpg`。省略 `--img-save-path` 时只在终端显示结果。

在 X5 发布示例中，`bee_eater.JPEG` 的首选类别为 92 (bee eater)。

![X5 Top-5 — 92 (bee eater)](./test_data/inference.png)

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

示例代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。再分发前请核对转换配置中的原始声明以及各模型权重的上游许可。
