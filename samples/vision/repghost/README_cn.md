[English](README.md) | 简体中文

# RepGhost 图像分类

<a id="overview"></a>
## 算法与来源

RepGhost 适合在内存受限的设备上做图像识别。训练时通过相加分支复用特征，部署时将分支融合到卷积权重中，省去显式拼接特征图所需的内存拷贝。

- **任务**　用 Python 对单张图片进行 ImageNet-1k 分类，按分数返回 1,000 个类别中的前 K 个。
- **来源**　[RepGhost 论文](https://arxiv.org/abs/2211.06088) · [ChengpengChen/RepGhost](https://github.com/ChengpengChen/RepGhost)

![论文图 4，Ghost 瓶颈模块与融合前后的 RepGhost 瓶颈模块](./test_data/RepGhost_architecture.png)

*论文图 4，Ghost 瓶颈模块与融合前后的 RepGhost 瓶颈模块*

<a id="directory"></a>
## 目录结构

```text
repghost/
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
| `x5` | `100`, `111`, `130`, `150`, `200` | Python | 224×224 打包 NV12 |
| `x5` | `timm-100-in1k` | Python | 224×224 打包 NV12 |
| `x5` | `timm-111-in1k` | Python | 224×224 打包 NV12 |
| `x5` | `timm-130-in1k` | Python | 224×224 打包 NV12 |
| `x5` | `timm-150-in1k` | Python | 224×224 打包 NV12 |
| `x5` | `timm-200-in1k` | Python | 224×224 打包 NV12 |
| `s100` / `s100p` / `s600` | `timm-100-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |
| `s100` / `s100p` / `s600` | `timm-111-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |
| `s100` / `s100p` / `s600` | `timm-130-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |
| `s100` / `s100p` / `s600` | `timm-150-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |
| `s100` / `s100p` / `s600` | `timm-200-in1k-s-int16-o1-20261103` | Python | 224×224 分平面 NV12 |

X5 默认使用 `100`。在 S 系列板卡上，[下载模型](model/README_cn.md#preparation)和运行推理时都要指定完整的规格名。

<a id="prerequisites"></a>
## 环境前提

- 板端使用系统 Python 3，需安装匹配板卡的 `hbm_runtime`、NumPy、OpenCV 和 PyYAML。`timm-` 规格还需要 Pillow。
- 从发布服务器下载模型，或将模型复制到板端的[指定目录](model/README_cn.md#local-paths)。

如需在主机上查看可选模型，在仓库根目录安装依赖。

```bash
python3 -m venv .venv-repghost
source .venv-repghost/bin/activate
python3 -m pip install -r samples/vision/repghost/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## 快速体验

在 X5 的仓库根目录下载 `100` 模型，运行随附测试图 `ibex.JPEG`。

```bash
bash samples/vision/repghost/model/download.sh x5 100
python3 samples/vision/repghost/runtime/python/main.py --target x5 --variant 100 \
  --img-save-path repghost-result.jpg
```

<a id="expected-results"></a>
## 预期结果

下载器打印模型路径和 SHA-256。推理成功时退出码为 0，终端列出前五个类别的 ID、名称和分数，标注图保存为 `repghost-result.jpg`。省略 `--img-save-path` 时只在终端显示结果。

下图为 X5 发布时的示例，排名第一的类别为 350 (ibex, Capra ibex)。

![X5 分类结果 · ibex.JPEG](./test_data/inference.png)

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
