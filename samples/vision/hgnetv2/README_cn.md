[English](README.md) | 简体中文

# HGNetV2 图像分类

<a id="overview"></a>
## 算法与来源

HGNetV2 的 HG-Block 融合浅层与深层特征，适合识别大小不同的物体。输入端堆叠的 2×2 卷积与可学习下采样有助于保留局部细节。该骨干网络也可用于检测和分割。

- **任务**　用 Python 对单张图片进行 ImageNet-1k 分类，按分数返回 1,000 个类别中的前 K 个。
- **来源**　[HGNetV2 官方文档](https://github.com/PaddlePaddle/PaddleClas/blob/develop/docs/zh_CN/models/ImageNet1k/PP-HGNetV2.md)

<a id="directory"></a>
## 目录结构

```text
hgnetv2/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评测方法与参考结果
├── model/  # 模型文件与下载脚本
├── runtime/python/  # 推理程序
├── test_data/  # 示例输入
├── tests/  # 自动化测试
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── requirements-host.txt  # Python 依赖
```

<a id="support-matrix"></a>
## 支持矩阵

| 板卡（`--target`） | 模型规格（`--variant`） | 运行语言 | 模型输入 |
| --- | --- | --- | --- |
| `x5` | `b0`, `b1`, `b2`, `b3`, `b4` | Python | 224×224 打包 NV12 |
| `x5` | `timm-b0-ssld-stage2-ft-in1k` | Python | 224×224 打包 NV12 |
| `x5` | `timm-b1-ssld-stage2-ft-in1k` | Python | 224×224 打包 NV12 |
| `x5` | `timm-b2-ssld-stage2-ft-in1k` | Python | 224×224 打包 NV12 |
| `x5` | `timm-b3-ssld-stage2-ft-in1k` | Python | 224×224 打包 NV12 |
| `x5` | `timm-b4-ssld-stage2-ft-in1k` | Python | 224×224 打包 NV12 |
| `s100` / `s100p` / `s600` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |
| `s100` / `s100p` / `s600` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |
| `s100` / `s100p` / `s600` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |
| `s100` / `s100p` / `s600` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |
| `s100` / `s100p` / `s600` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |

X5 默认使用 `b0`。在 S 系列板卡上，[下载模型](model/README_cn.md#preparation)和运行推理时都要指定完整的规格名。

<a id="prerequisites"></a>
## 环境前提

- 板端使用系统 Python 3，需安装匹配板卡的 `hbm_runtime`、NumPy、OpenCV 和 PyYAML。`timm-` 规格还需要 Pillow。
- 从发布服务器下载模型，或将模型复制到板端的[指定目录](model/README_cn.md#local-paths)。

如需在主机上查看可选模型，在仓库根目录安装依赖。

```bash
python3 -m venv .venv-hgnetv2
source .venv-hgnetv2/bin/activate
python3 -m pip install -r samples/vision/hgnetv2/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在 X5 的仓库根目录下载 `b0` 模型，运行随附测试图 `sandbar.JPEG`。

```bash
bash samples/vision/hgnetv2/model/download.sh x5 b0
python3 samples/vision/hgnetv2/runtime/python/main.py --target x5 --variant b0 \
  --img-save-path hgnetv2-result.jpg
```

<a id="expected-results"></a>
## 预期结果

下载器打印模型路径和 SHA-256。推理成功时退出码为 0，终端列出前五个类别的 ID、名称和分数，标注图保存为 `hgnetv2-result.jpg`。省略 `--img-save-path` 时只在终端显示结果。

下图为 X5 发布时的示例，排名第一的类别为 977 (sandbar, sand bar)。

![X5 分类结果 · sandbar.JPEG](./test_data/result.jpg)

<a id="performance"></a>
## 性能数据

各规格的 Top-1 精度、延迟、帧率和测试条件见 [X5 参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口索引

- [下载模型与核对 SHA-256](model/README_cn.md)
- [使用 Python 命令行或调用 `predict`](runtime/python/README_cn.md)
- [导出 ONNX 模型、校准与编译](conversion/README_cn.md)
- [在 ImageNet 上评测并解读指标](evaluator/README_cn.md)

<a id="license"></a>
## 许可说明

示例代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。再分发前，请查看转换 YAML 中的原始许可声明以及上游模型和权重的使用条款。
