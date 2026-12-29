[English](README.md) | 简体中文

# ViT 转换

<a id="source-model"></a>
## 源模型

CIFAR-10 模型按 [ViT_PyTorch](https://github.com/xiongqi123123/ViT_PyTorch.git) 训练，导出 `vit_cifar10_batch1.onnx`，配合 [config_vit_nv12.yaml](config_vit_nv12.yaml) 编译。

ImageNet-1k 使用 TorchVision 0.23.0 的 [ViT-B/16 权重](https://download.pytorch.org/models/vit_b_16-c867db91.pth)。权重 SHA-256 和 SDK 镜像摘要见[转换记录](converted_targets_20261105.json)。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── converted_targets_20261105.json  # ImageNet 模型与校验值
├── LICENSE-TorchVision-0.23.0  # TorchVision 许可
├── recipes/  # ViT-B/16 编译配置
├── public-20261105.md  # ImageNet 操作指南
└── config_vit_nv12.yaml  # 配置
```

<a id="toolchain-targets"></a>
## 工具链与目标

两份配置均面向 S100（`nash-e`），在 x86 Linux 主机上准备 [OE 环境](https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview)。详情见[工具链手册](https://toolchain.d-robotics.cc/)。

| 模型 | hb_compile | HMCT | HBDK |
| --- | --- | --- | --- |
| CIFAR-10 | 3.3.22 | 2.4.1 | 4.2.11 |
| ViT-B/16 | 3.5.3 | 2.6.5 | 4.7.5 |

<a id="export"></a>
## 导出

### CIFAR-10

请准备模型定义、训练权重及匹配的 PyTorch 导出脚本，将导出的模型保存为 `conversion/vit_cifar10_batch1.onnx`。

### ViT-B/16

在 x86 Linux 主机上使用 Python 3.10、Torch 2.8.0、TorchVision 0.23.0 和 ONNX Runtime 1.19.2。在仓库根目录执行以下命令，指定权重、包含 200 张 COCO 训练图片的目录和新的输出路径。

```bash
python3 -m utils.tools.torchvision_conversion --task vit \
  --checkpoint /path/to/trained.pth --images /path/to/frozen-coco-train200 \
  --output /path/to/new/export \
  --native-commit e3374646ac035a85fce07b21379c1b06e2f9b66d
```

<a id="calibration"></a>
## 校准

### CIFAR-10

将 50 张 CIFAR-10 图片转为 float32 RGB/NCHW 数据，放入 `calibration_data_rgb/`。原编译日志从另一目录读取 `calibration_*.npy` 原始缓冲区。生成数据前，请核对加载路径、数值范围和文件是否含 NumPy 文件头。

- `mean_value` = `0.4914/0.4822/0.4465`
- `scale_value` = `4.943153707865546/5.014042553191489/4.975124378109453`
- `softmax` → `qtype=int32`

### ViT-B/16

导出脚本在 `export/calibration/` 中生成 200 个已归一化的 float32 NCHW `.npy` 张量。[特征图配置](recipes/vit-public-s100-20261105.yaml)保留 `norm_type: no_preprocess`，避免重复归一化。

<a id="compile"></a>
## 编译

### CIFAR-10

在 OE 环境中从仓库根目录执行。

```bash
cd samples/vision/vit/conversion
hb_compile --config config_vit_nv12.yaml
```

编译器使用延迟优先模式、O2 优化和 8 个并行任务。检查退出码和编译日志。

### ViT-B/16

在 CPU SDK 镜像中，从仓库根目录复制配置。编译前，将 `onnx_model` 设为 `/path/to/new/export/model.onnx`，`cal_data_dir` 设为 `/path/to/new/export/calibration`，`working_dir` 设为 `/path/to/new/output`。

```bash
hb_config_generator -f -m /path/to/new/export/model.onnx --march nash-e
cp samples/vision/vit/conversion/recipes/vit-public-s100-20261105.yaml /path/to/new/config.yaml
# 先修改 config.yaml 中的三个路径，再编译
hb_compile -c /path/to/new/config.yaml
```

使用 INT16 最大值校准，分位数为 0.9999，编译配置为 O1、单核、两个并行任务。

<a id="validation"></a>
## 验证

- CIFAR-10 输入为 uint8 Y `[1,224,224,1]` 和 UV `[1,112,112,2]`，输出为 float32 `[1,10]`。用相同输入对照 ONNX 预测结果，再评估 CIFAR-10 精度。
- ViT-B/16 在 `export.json` 中记录三张真实图片和固定随机输入的对照结果。检查 HBM 的输入 `images [1,3,224,224]` 和输出 `logits [1,1000]`，两者均为 float32。

<a id="artifacts"></a>
## 产物

- CIFAR-10 生成 `vit_cifar10_batch1/vit_cifar10_batch1.hbm`。请分别配置 INT8 和 INT16 量化精度，将编译结果保存在不同目录中。
- ViT-B/16 在 `working_dir` 下生成 `vit_tv_b16_imagenet1k_224_featuremap_int16_cpuptq_o1_20261105_nashe.hbm`。

<a id="known-gaps"></a>
## 补充准备

请按模型保存训练权重版本和校准图片清单。使用发布模型时，参见[模型准备](../model/README_cn.md#preparation)和 [ViT-B/16 示例](public-20261105.md)。
