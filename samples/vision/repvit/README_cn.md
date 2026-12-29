[English](README.md) | 简体中文

# RepViT 图像分类

<a id="overview"></a>
## 算法与来源

RepViT 是面向移动设备的卷积网络，可用于识别照片中的物体。它借鉴 ViT 的模块设计，先用深度卷积提取空间特征，再用 1×1 卷积融合通道信息。

本示例使用 Python 对单张图片进行 ImageNet-1k 分类，可将排名前五的标签标注在图片上。

- **论文**：[RepViT: Revisiting Mobile CNN From ViT Perspective](http://arxiv.org/abs/2307.09283)
- **参考实现**：[THU-MIG/RepViT](https://github.com/THU-MIG/RepViT)

![RepViT](./test_data/RepViT_architecture.png)

论文图 3 展示了四个阶段。橙色模块将特征图的宽高减半，绿色模块在空间与通道混合之间加入 SE 单元。

![RepViT DW](./test_data/RepViT_DW.png)

论文图 4 展示了结构重参数化过程。部署时，训练阶段并行的 3×3 和 1×1 深度卷积分支合并为一个 3×3 深度卷积。

<a id="directory"></a>
## 目录结构

```text
repvit/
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
| `x5` | `m0_9`（默认） | 打包 NV12 224×224 | `.bin` |
| `x5` | `m1_0` | 打包 NV12 224×224 | `.bin` |
| `x5` | `m1_1` | 打包 NV12 224×224 | `.bin` |
| `x5` | `timm-m0-9-dist-450e-in1k` | 打包 NV12 224×224 | `.bin` |
| `x5` | `timm-m1-0-dist-450e-in1k` | 打包 NV12 224×224 | `.bin` |
| `x5` | `timm-m1-1-dist-450e-in1k` | 打包 NV12 224×224 | `.bin` |
| `s100` / `s100p` / `s600` | `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |
| `s100` / `s100p` / `s600` | `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |
| `s100` / `s100p` / `s600` | `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |

S 系列板卡需同时指定 `--target` 和表中的完整 `--variant`，命令见[模型准备](model/README_cn.md#preparation)。

<a id="prerequisites"></a>
## 前提

请使用完整仓库和板卡镜像自带的 Python 环境，准备 `hbm_runtime`、NumPy、OpenCV 和 PyYAML，并为模型和输出图片预留空间。timm 变体还需安装 `Pillow>=9.1`。

在开发机上，从仓库根目录安装主机工具依赖。仅重新转换模型时需要 OpenExplorer（OE）。

```bash
# 在仓库根目录运行
python3 -m venv .venv-repvit
source .venv-repvit/bin/activate
python3 -m pip install -r samples/vision/repvit/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在 X5 上进入仓库根目录，下载模型并对随附图片进行分类。

```bash
# 在仓库根目录运行
bash samples/vision/repvit/model/download.sh x5 m0_9
python3 samples/vision/repvit/runtime/python/main.py \
  --target x5 --variant m0_9 \
  --test-img samples/vision/repvit/test_data/yurt.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --img-save-path repvit-result.jpg
```

<a id="expected-results"></a>
## 预期结果

成功时程序以退出码 0 结束，打印前五名的类别 ID、softmax 分数和标签，并保存 `repvit-result.jpg`。省略 `--img-save-path` 时只在终端显示结果。

在 X5 发布示例中，`yurt.JPEG` 的首选类别为 915 (yurt)。

![X5 Top-5 — 915 (yurt)](./test_data/inference.png)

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
