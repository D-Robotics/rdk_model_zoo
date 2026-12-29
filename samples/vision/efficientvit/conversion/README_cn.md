[English](README.md) | 简体中文

# EfficientViT 转换

本目录提供 `EfficientViT_MSRA_m5_config.yaml` PTQ 配置。按下文导出步骤准备 ONNX，并按 YAML 指定的路径、格式和归一化值准备校准数据，再执行 OE 编译；具体准备要求见[补充准备](#known-gaps)。

<a id="source-model"></a>
## 源模型

EfficientViT-MSRA m5（论文 [EfficientViT: Memory Efficient Vision
Transformer with Cascaded Group
Attention](https://arxiv.org/abs/2305.07027)）。

参考实现见 [microsoft/Cream/EfficientViT](https://github.com/microsoft/Cream/tree/main/EfficientViT)。

YAML 期望 `./efficientvit_m5.onnx`；导出时将匹配的 m5 模型图保存至此路径。

### 固定版本的 timm 权重

从下表链接的版本下载 `model.safetensors`。根据 [converted.json](converted.json) 核对模型名、权重和 YAML 配置。

| timm 模型 | 权重版本 | X5 配置 |
| --- | --- | --- |
| `efficientvit_m5.r224_in1k` | [`e45d80f65cd8`](https://huggingface.co/timm/efficientvit_m5.r224_in1k/blob/e45d80f65cd8ef0964ab526dd4f8025abbff4e19/README.md) | [timm-m5-r224-in1k](recipes/timm-m5-r224-in1k_x5.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── recipes/                      # 各板卡的 timm 配置
├── converted.json                # X5 权重与导出配置
├── converted_targets_20261103.json  # S 系列模型与校验值
├── EfficientViT_MSRA_m5_config.yaml  # 配置
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

模型转换在 x86 Linux 主机上的 RDK X5 OpenExplorer Docker（march
`bayes-e`）中执行。请准备含 `hb_mapper`、`hb_perf`、
`hrt_model_exec` 的工具链；离线 Docker 镜像可从 D-Robotics 开发者论坛
（[topic 35229](https://forum.d-robotics.cc/t/topic/35229)）获取。

S 系列的 timm 配置使用 SDK 3.7.0、hb_compile 3.5.3、HMCT 2.6.5 和 HBDK 4.7.5。S100、S100P 和 S600 的 `march` 分别为 `nash-e`、`nash-m` 和 `nash-p`。

<a id="export"></a>
## 导出

目录不含导出脚本。原始 EfficientViT_MSRA 流程从 `timm` 实现导出
ONNX，导出参考如下：

1. 安装所需 Python 包，如 `timm`、`onnx`、`onnxsim`。
2. 创建预训练的 `efficientvit_m5` 模型。
3. 用 `1x3x224x224` 虚拟输入，通过 `torch.onnx.export` 导出模型。
4. 用 `onnxsim` 化简导出的 ONNX 模型。
5. 在 OE 环境中编译化简后的 ONNX 模型（见"编译"）。

产物必须命名为 `efficientvit_m5.onnx` 并放在本目录
（或修改 YAML 的 `onnx_model`）。

### 导出指定版本的 timm 权重

每个权重版本使用独立的工作目录。准备 200 张 JPEG 或 PNG 图片，将示例路径替换为本地路径后，在仓库根目录运行[通用导出工具](../../../../utils/tools/classification_conversion/README.md)。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model efficientvit_m5.r224_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

导出工具检查重参数化结果，并用固定随机输入和一张校准图对比 PyTorch 与 ONNX Runtime 在 CPU 上的输出。请保留 `model.onnx` 和同目录的 `model.export.json`，供校准时使用。

<a id="calibration"></a>
## 校准

准备 `./calibration_data_rgb_f32` 作为 224x224 输入的 float32 RGB `.npy`
数据。YAML 使用 `calibration_type: 'max'` 与
`max_percentile: 0.99999`，并按 YAML 归一化：mean `123.675 116.28
103.53`，scale `0.01712475 0.017507 0.01742919`。

### 固定版本权重的校准

- X5 使用导出步骤生成的原始 RGB/NCHW float32 `.rgb` 文件。Mapper 会融合权重对应的归一化操作。
- S 系列量化使用按 ONNX 输入要求归一化的 `.npy` 张量。请使用同一权重的导出记录，并保留运行时 NV12 配置中的 mean 和 scale。

在仓库根目录执行以下命令，单独准备 S100 的校准数据。使用 S100P 或 S600 时相应修改 `--target`。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/s-run/calibration/normalized
```

<a id="compile"></a>
## 编译

在 OE 环境中，两个输入就绪后：

```bash
# 工作目录为当前转换目录
# 输入：./efficientvit_m5.onnx + ./calibration_data_rgb_f32
# 输出：working_dir 'EfficientViT_msra_224x224_nv12'，产出
#       EfficientViT_msra_224x224_nv12.bin；部署时使用 Manifest 文件名
hb_mapper checker --config EfficientViT_MSRA_m5_config.yaml
hb_mapper makertbin --config EfficientViT_MSRA_m5_config.yaml
```

YAML 设置 `compile_mode: 'latency'` / `optimize_level: 'O3'`，并通过
`node_info` 将 28 个注意力 `Softmax` 节点以 int16 I/O 部署到 BPU（级联组
注意力结构）。本配置不带 `debug_mode`，也没有 `set_all_nodes_int16`
优化。

### X5 的 timm 配置

在仓库根目录复制 YAML，再进入 X5 OE 容器的 `/path/to/run` 目录运行 Mapper。

```bash
cp samples/vision/efficientvit/conversion/recipes/timm-m5-r224-in1k_x5.yaml /path/to/run/compile.yaml
# 在 X5 OE 容器中进入 /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S 系列 INT16 编译

按板卡和版本选择 YAML。每个目标分别执行训练后量化（PTQ），生成独立的 BC、NodeInfo 和 OE 报告。配置采用 INT16 激活和 O1 优化，模型输出为 float32 logits。

| S 系列版本 | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-m5-r224-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_m5_r224_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_m5_r224_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_m5_r224_in1k_s_int16_o1_20261103_s600_model.yaml) |

以 S100 的 `timm-m5-r224-in1k-s-int16-o1-20261103` 为例。在仓库根目录复制文件，再将工作目录挂载到 S 系列 SDK 容器内的相同路径，执行编译。

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/efficientvit/conversion/recipes/timm_m5_r224_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# 在 S 系列 SDK 容器中执行
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/efficientvit_m5_r224_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## 检查编译产物

使用 `hb_perf` 和 `hrt_model_exec` 检查 X5 的 BIN，或用 `hb_model_info` 检查 HBM。固定版本的模型应接收 224×224 NV12 输入，输出 1,000 个 float32 分类分数。可结合 OE 报告和 NodeInfo 排查转换问题。

在目标板卡上，从仓库根目录运行 [Python 示例](../runtime/python/README_cn.md#usage)。将路径替换为 `m5` 的编译产物，检查前 5 个类别及其分数。

```bash
python3 samples/vision/efficientvit/runtime/python/main.py --target x5 \
  --asset-id x5:efficientvit:EfficientViT_m5_224x224_nv12.bin \
  --model-path /path/to/EfficientViT_m5_224x224_nv12.bin
```

<a id="artifacts"></a>
## 配方文件

可用以下 SHA-256 核对本地的 X5 参考配置。

| 文件 | SHA-256 |
| --- | --- |
| `EfficientViT_MSRA_m5_config.yaml` | `65915fea82515c66457d1ac48051bd8172f97155e89dc9b9a65499dfcb13312c` |

固定版本配置将 X5 文件写入 `compiled/*.bin`，S 系列文件写入 `compiled/model/*.hbm`。部署路径见[模型清单](../model/README_cn.md#artifacts)，配置摘要、校准图片数量和校验值见 [S 系列转换记录](converted_targets_20261103.json)。

<a id="known-gaps"></a>
## 补充准备

- 将 ONNX 图准备为 `./efficientvit_m5.onnx`，并在 `./calibration_data_rgb_f32` 准备 224x224 输入的 float32 RGB `.npy` 校准数据。
- 使用 `calibration_type: 'max'`、`max_percentile: 0.99999`、mean `123.675 116.28 103.53` 和 scale `0.01712475 0.017507 0.01742919`。
- YAML 产出 `EfficientViT_msra_224x224_nv12.bin`；部署前将文件命名为与 Manifest 一致的 `EfficientViT_m5_224x224_nv12.bin`。
- 使用上文命令运行 checker 与编译。
