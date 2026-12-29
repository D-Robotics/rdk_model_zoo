[English](README.md) | 简体中文

# EdgeNeXt 转换

本目录提供四份参考 PTQ YAML
（`EdgeNeXt_{base,small,x_small,xx_small}_config.yaml`）。按所选变体准备
YAML 指定的 ONNX 图与校准数据，再使用对应配置编译；每份 YAML 都指定
该变体的 ONNX 输入名和输出前缀。

<a id="source-model"></a>
## 源模型

EdgeNeXt base/small/x-small/xx-small（论文 [EdgeNeXt: Efficiently
Amalgamated CNN-Transformer Architecture for Mobile Vision
Applications](https://arxiv.org/abs/2206.10589)）。

参考实现见 [mmaaz60/EdgeNeXt](https://github.com/mmaaz60/EdgeNeXt)。

各 YAML 要求
`./edgenext_{base,small,x_small,xx_small}.onnx`；按所选变体导出匹配
模型，并记录所用权重修订。

### 固定版本的 timm 权重

从下表链接的版本下载 `model.safetensors`。根据 [converted.json](converted.json) 核对模型名、权重和 YAML 配置。

| timm 模型 | 权重版本 | X5 配置 |
| --- | --- | --- |
| `edgenext_xx_small.in1k` | [`e10d04b6e70f`](https://huggingface.co/timm/edgenext_xx_small.in1k/blob/e10d04b6e70f33cfb54ebd4bce2ede078f4c9ba2/README.md) | [timm-xx-small-in1k](recipes/timm-xx-small-in1k_x5.yaml) |
| `edgenext_x_small.in1k` | [`8525b3ecc3c7`](https://huggingface.co/timm/edgenext_x_small.in1k/blob/8525b3ecc3c7a25c07406163de827d8814f5f1ef/README.md) | [timm-x-small-in1k](recipes/timm-x-small-in1k_x5.yaml) |
| `edgenext_small.usi_in1k` | [`81bd8f2ee563`](https://huggingface.co/timm/edgenext_small.usi_in1k/blob/81bd8f2ee56330bdf6a7a2e47e1b2b82eb34f978/README.md) | [timm-small-usi-in1k](recipes/timm-small-usi-in1k_x5.yaml) |
| `edgenext_base.usi_in1k` | [`ce0946556d0e`](https://huggingface.co/timm/edgenext_base.usi_in1k/blob/ce0946556d0ed93eaa61c686955e3118814573bb/README.md) | [timm-base-usi-in1k](recipes/timm-base-usi-in1k_x5.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── recipes/                      # 各板卡的 timm 配置
├── converted.json                # X5 权重与导出配置
├── converted_targets_20261103.json  # S 系列模型与校验值
├── EdgeNeXt_base_config.yaml  # 配置
├── EdgeNeXt_small_config.yaml  # 配置
├── EdgeNeXt_x_small_config.yaml  # 配置
├── EdgeNeXt_xx_small_config.yaml  # 配置
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

模型转换在 x86 Linux 主机的 RDK X5 OpenExplorer Docker 内执行
（march `bayes-e`）。请准备含 `hb_mapper`、`hb_perf`、`hrt_model_exec` 的工具链；离线 Docker 镜像可从地瓜机器人开发者论坛（[topic 35229](https://forum.d-robotics.cc/t/topic/35229)）获取。

S 系列的 timm 配置使用 SDK 3.7.0、hb_compile 3.5.3、HMCT 2.6.5 和 HBDK 4.7.5。S100、S100P 和 S600 的 `march` 分别为 `nash-e`、`nash-m` 和 `nash-p`。

<a id="export"></a>
## 导出

使用上游 EdgeNeXt 流程和 `timm` 导出 ONNX：

1. 用 `timm.models.create_model` 创建目标 EdgeNeXt 模型，如
   `edgenext_base`、`edgenext_small`、`edgenext_x_small`、
   `edgenext_xx_small`。
2. 用 `torch.onnx.export` 导出模型。
3. 用 `onnxsim.simplify` 化简 ONNX 模型。
4. 在 OE 环境中编译化简后的 ONNX 模型（见"编译"）。

产物须命名为 `edgenext_<variant>.onnx` 并放在本目录（或调整 YAML 的
`onnx_model`）。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

安装 timm 和 ONNX。

```shell
pip install timm onnx
```

下面以 `edgenext_xx_small` 为例，其余三个版本的导出步骤相同。

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.edgenext import edgenext_small, edgenext_base, edgenext_x_small, edgenext_xx_small

def count_parameters(onnx_model_path):
    # 加载 ONNX 模型
    model = onnx.load(onnx_model_path)
    # 读取模型的权重张量
    initializer = model.graph.initializer

    # 统计参数总量
    total_params = 0
    for tensor in initializer:
        # 读取权重张量的各维长度
        dims = tensor.dims
        # 将各维长度相乘，得到该张量的参数量
        params = 1
        for dim in dims:
            params *= dim
        total_params += params

    return total_params

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model('edgenext_xx_small', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "edgenext_xx_small.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        opset_version=11,
        verbose=True,
        input_names=["data"],  # 输入名称
        output_names=["output"],  # 输出名称
    )

    # 简化 ONNX 模型
    model_simp, check = simplify(onnx_file_path)

    if check:
        print("Simplified model is valid.")
        simplified_onnx_file_path = "edgenext_xx_small.onnx"
        onnx.save(model_simp, simplified_onnx_file_path)
        print(f"Simplified model saved to {simplified_onnx_file_path}")
    else:
        print("Simplified model is invalid!")

    onnx_model_path = simplified_onnx_file_path  # 替换为实际的 ONNX 路径
    total_params = count_parameters(onnx_model_path)
    print(f"Total number of parameters in the model: {total_params}")
```

### 导出指定版本的 timm 权重

每个权重版本使用独立的工作目录。准备 200 张 JPEG 或 PNG 图片，将示例路径替换为本地路径后，在仓库根目录运行[通用导出工具](../../../../utils/tools/classification_conversion/README.md)。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model edgenext_xx_small.in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

导出工具检查重参数化结果，并用固定随机输入和一张校准图对比 PyTorch 与 ONNX Runtime 在 CPU 上的输出。请保留 `model.onnx` 和同目录的 `model.export.json`，供校准时使用。

<a id="calibration"></a>
## 校准

四份 YAML 均要求 `./calibration_data_rgb_f32`
（float32 RGB `.npy`），`calibration_type: 'max'`、
`max_percentile: 0.999`。准备 224x224 数据时按 YAML 数值处理：mean
`123.675 116.28 103.53`，scale `0.01712475 0.017507 0.01742919`。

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

在 OE 环境内、两个输入就绪后（以 base 为例；其余变体换用各自配置）：

```bash
# 工作目录为本转换目录
# 输入：./edgenext_base.onnx + ./calibration_data_rgb_f32
# 输出：working_dir 'EdgeNeXt_base_224x224_nv12'，产出
#       EdgeNeXt_base_224x224_nv12.bin——与清单名一致，无需重命名
hb_mapper checker --config EdgeNeXt_base_config.yaml
hb_mapper makertbin --config EdgeNeXt_base_config.yaml
```

四份 YAML 均设 `compile_mode: 'latency'` / `optimize_level: 'O3'`，并通过
`node_info` 将交叉协方差注意力（xca）Softmax 节点以 int16 I/O 部署到 BPU
——每份 3 处（stages 1/2/3）；xx-small 另加 13 处（共 16 处）。均不带
`debug_mode` 与 `set_all_nodes_int16`。

### X5 的 timm 配置

在仓库根目录复制 YAML，再进入 X5 OE 容器的 `/path/to/run` 目录运行 Mapper。

```bash
cp samples/vision/edgenext/conversion/recipes/timm-xx-small-in1k_x5.yaml /path/to/run/compile.yaml
# 在 X5 OE 容器中进入 /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S 系列 INT16 编译

按板卡和版本选择 YAML。每个目标分别执行训练后量化（PTQ），生成独立的 BC、NodeInfo 和 OE 报告。配置采用 INT16 激活和 O1 优化，模型输出为 float32 logits。

| S 系列版本 | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-base-usi-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_base_usi_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_base_usi_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_base_usi_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-small-usi-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_small_usi_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_small_usi_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_small_usi_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-x-small-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_x_small_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_x_small_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_x_small_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-xx-small-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_xx_small_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_xx_small_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_xx_small_in1k_s_int16_o1_20261103_s600_model.yaml) |

以 S100 的 `timm-xx-small-in1k-s-int16-o1-20261103` 为例。在仓库根目录复制文件，再将工作目录挂载到 S 系列 SDK 容器内的相同路径，执行编译。

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/edgenext/conversion/recipes/timm_xx_small_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# 在 S 系列 SDK 容器中执行
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/edgenext_xx_small_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## 检查编译产物

使用 `hb_perf` 和 `hrt_model_exec` 检查 X5 的 BIN，或用 `hb_model_info` 检查 HBM。固定版本的模型应接收 224×224 NV12 输入，输出 1,000 个 float32 分类分数。可结合 OE 报告和 NodeInfo 排查转换问题。

在目标板卡上，从仓库根目录运行 [Python 示例](../runtime/python/README_cn.md#usage)。将路径替换为 `base` 的编译产物，检查前 5 个类别及其分数。

```bash
python3 samples/vision/edgenext/runtime/python/main.py --target x5 \
  --asset-id x5:edgenext:EdgeNeXt_base_224x224_nv12.bin \
  --model-path /path/to/EdgeNeXt_base_224x224_nv12.bin
```

<a id="artifacts"></a>
## 产物

按变体使用对应的 YAML、ONNX 图与校准目录。

固定版本配置将 X5 文件写入 `compiled/*.bin`，S 系列文件写入 `compiled/model/*.hbm`。部署路径见[模型清单](../model/README_cn.md#artifacts)，配置摘要、校准图片数量和校验值见 [S 系列转换记录](converted_targets_20261103.json)。

<a id="known-gaps"></a>
## 补充准备

- 为所选变体准备 YAML 指定的 ONNX 文件（`edgenext_<variant>.onnx`），输入为 RGB/NCHW 224x224。
- 准备 `./calibration_data_rgb_f32` float32 RGB `.npy` 数据，使用 YAML mean `123.675 116.28 103.53` 与 scale `0.01712475 0.017507 0.01742919`。
- 输出前缀携带变体名，生成的 `.bin` 使用已发布文件名。
- 使用对应变体的 YAML 执行上文 checker 与编译命令。
