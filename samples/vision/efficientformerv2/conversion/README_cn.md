[English](README.md) | 简体中文

# EfficientFormerV2 转换

本目录提供转换资产：三份参考 PTQ YAML
（`EfficientFormerv2_s0_config.yaml`、`EfficientFormerv2_s1_config.yaml`、
`EfficientFormerv2_s2_config.yaml`）。按下文导出步骤准备 ONNX，并按 YAML 要求生成校准数据；文件路径和归一化配置见[补充准备](#known-gaps)。

<a id="source-model"></a>
## 源模型

EfficientFormerV2-S0/S1/S2（论文 [EfficientFormerV2: Rethinking Vision
Transformers for MobileNet Size and
Speed](https://arxiv.org/abs/2212.08059)）。

三份 YAML 期望
`./efficientformerv2_s0.onnx`、`./efficientformerv2_s1.onnx`、
`./efficientformerv2_s2.onnx`。按下文导出步骤生成所选变体的 ONNX，并记录权重版本。

### 固定版本的 timm 权重

从下表链接的版本下载 `model.safetensors`。根据 [converted.json](converted.json) 核对模型名、权重和 YAML 配置。

| timm 模型 | 权重版本 | X5 配置 |
| --- | --- | --- |
| `efficientformerv2_s0.snap_dist_in1k` | [`aa226e91a076`](https://huggingface.co/timm/efficientformerv2_s0.snap_dist_in1k/blob/aa226e91a076e760bc7957e5990f19f6ae322c5f/README.md) | [timm-s0-snap-dist-in1k](recipes/timm-s0-snap-dist-in1k_x5.yaml) |
| `efficientformerv2_s1.snap_dist_in1k` | [`0c1fc60a0e89`](https://huggingface.co/timm/efficientformerv2_s1.snap_dist_in1k/blob/0c1fc60a0e89b6309d9de451cdacc11ac0a8b987/README.md) | [timm-s1-snap-dist-in1k](recipes/timm-s1-snap-dist-in1k_x5.yaml) |
| `efficientformerv2_s2.snap_dist_in1k` | [`1c56a7635500`](https://huggingface.co/timm/efficientformerv2_s2.snap_dist_in1k/blob/1c56a76355000c79568559d34ba3fa24416b5107/README.md) | [timm-s2-snap-dist-in1k](recipes/timm-s2-snap-dist-in1k_x5.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── recipes/                      # 各板卡的 timm 配置
├── converted.json                # X5 权重与导出配置
├── converted_targets_20261103.json  # S 系列模型与校验值
├── EfficientFormerv2_s0_config.yaml  # 配置
├── EfficientFormerv2_s1_config.yaml  # 配置
├── EfficientFormerv2_s2_config.yaml  # 配置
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

目录不含导出脚本。上游 EfficientFormerV2 流程使用 `timm` 导出 ONNX：

1. 安装所需 Python 包，如 `timm`、`onnx`、`onnxsim`。
2. 用 `timm.models.create_model` 创建目标 EfficientFormerV2 模型，如
   `efficientformerv2_s0`、`efficientformerv2_s1`、`efficientformerv2_s2`。
3. 用 `1x3x224x224` 虚拟输入，通过 `torch.onnx.export` 导出模型。
4. 用 `onnxsim.simplify` 化简 ONNX 模型。
5. 在 OE 环境中编译化简后的 ONNX 模型（见"编译"）。

产物必须命名为 `efficientformerv2_s0.onnx`、
`efficientformerv2_s1.onnx`、`efficientformerv2_s2.onnx` 并放在本目录
（或修改 YAML 的 `onnx_model`）。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

安装 timm 和 ONNX。

```shell
pip install timm onnx
```

模型转换以 efficientformerv2_s0 为例，其余两个模型同理：

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.efficientformer_v2 import efficientformerv2_s0, efficientformerv2_s1, efficientformerv2_s2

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
    model = create_model('efficientformerv2_s0', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "efficientformerv2_s0.onnx"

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
        simplified_onnx_file_path = "efficientformerv2_s0.onnx"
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
python3 utils/tools/classification_conversion/export.py --model efficientformerv2_s0.snap_dist_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

导出工具检查重参数化结果，并用固定随机输入和一张校准图对比 PyTorch 与 ONNX Runtime 在 CPU 上的输出。请保留 `model.onnx` 和同目录的 `model.export.json`，供校准时使用。

<a id="calibration"></a>
## 校准

三份 YAML 均使用
`./calibration_data_rgb_f32`（float32 RGB `.npy`），使用
`calibration_type: 'max'` 且逐变体 `max_percentile`：S0 与 S1 为
`0.999`，S2 为 `0.9995`。

等价数据必须遵循 YAML 数值（mean
`123.675 116.28 103.53`，scale `0.01712475 0.017507 0.01742919`，
224x224）。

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

在 OE 环境中，两个输入就绪后编译对应变体：

```bash
# 工作目录为当前转换目录
# 输入：./efficientformerv2_s0.onnx + ./calibration_data_rgb_f32
# 输出：working_dir 'EfficientFormerv2_s0_int16_model_output'，
#       产出的 .bin 按 output_model_file_prefix 命名（见下文）
hb_mapper checker --config EfficientFormerv2_s0_config.yaml
hb_mapper makertbin --config EfficientFormerv2_s0_config.yaml
```

这里每份 YAML 都指定了模型版本：`output_model_file_prefix` 为
`EfficientFormerv2_s{0,1,2}_224x224_nv12`，产出的 `.bin` 名称直接复现
Manifest 基名（`EfficientFormerv2_s0_224x224_nv12.bin`……），无需改名，
且每个变体编译进各自的 `working_dir`，无冲突。

三份 YAML 均设置
`compile_mode: 'latency'` / `optimize_level: 'O3'`，并携带 `node_info`
Softmax int16 配置（S0/S1 为 5 个节点，S2 为 10 个）。S0 额外设置
`debug_mode: "dump_calibration_data"` 与
`optimization: "set_all_nodes_int16"`；S1/S2 未设置这两项。

### X5 的 timm 配置

在仓库根目录复制 YAML，再进入 X5 OE 容器的 `/path/to/run` 目录运行 Mapper。

```bash
cp samples/vision/efficientformerv2/conversion/recipes/timm-s0-snap-dist-in1k_x5.yaml /path/to/run/compile.yaml
# 在 X5 OE 容器中进入 /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S 系列 INT16 编译

按板卡和版本选择 YAML。每个目标分别执行训练后量化（PTQ），生成独立的 BC、NodeInfo 和 OE 报告。配置采用 INT16 激活和 O1 优化，模型输出为 float32 logits。

| S 系列版本 | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_s0_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s0_snap_dist_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s0_snap_dist_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_s1_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s1_snap_dist_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s1_snap_dist_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_s2_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s2_snap_dist_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s2_snap_dist_in1k_s_int16_o1_20261103_s600_model.yaml) |

以 S100 的 `timm-s0-snap-dist-in1k-s-int16-o1-20261103` 为例。在仓库根目录复制文件，再将工作目录挂载到 S 系列 SDK 容器内的相同路径，执行编译。

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/efficientformerv2/conversion/recipes/timm_s0_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# 在 S 系列 SDK 容器中执行
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/efficientformerv2_s0_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## 检查编译产物

使用 `hb_perf` 和 `hrt_model_exec` 检查 X5 的 BIN，或用 `hb_model_info` 检查 HBM。固定版本的模型应接收 224×224 NV12 输入，输出 1,000 个 float32 分类分数。可结合 OE 报告和 NodeInfo 排查转换问题。

在目标板卡上，从仓库根目录运行 [Python 示例](../runtime/python/README_cn.md#usage)。将路径替换为 `s0` 的编译产物，检查前 5 个类别及其分数。

```bash
python3 samples/vision/efficientformerv2/runtime/python/main.py --target x5 \
  --asset-id x5:efficientformerv2:EfficientFormerv2_s0_224x224_nv12.bin \
  --model-path /path/to/EfficientFormerv2_s0_224x224_nv12.bin
```

<a id="artifacts"></a>
## 配方文件

三份参考 YAML 的 SHA-256 如下，可用于核对本地副本。

| 文件 | SHA-256 |
| --- | --- |
| `EfficientFormerv2_s0_config.yaml` | `a0415f8a4a3f75976be1c8a5a0bf30aa9874b95ee5f61ec10d6ee7147c5d4351` |
| `EfficientFormerv2_s1_config.yaml` | `530d78e7d2e28eb57832b2f8d48d7d1d8f4de5359b127eac915922be6353fcc9` |
| `EfficientFormerv2_s2_config.yaml` | `b35d73d6059f5e7765f415eac1863a72792d0e090d6c04640e1164b4814ad699` |

固定版本配置将 X5 文件写入 `compiled/*.bin`，S 系列文件写入 `compiled/model/*.hbm`。部署路径见[模型清单](../model/README_cn.md#artifacts)，配置摘要、校准图片数量和校验值见 [S 系列转换记录](converted_targets_20261103.json)。

<a id="known-gaps"></a>
## 补充准备

- 为每个 `efficientformerv2_s*.onnx` 输入准备对应模型图，并在 `./calibration_data_rgb_f32` 准备 float32 RGB `.npy` 数据，按所选 YAML 的 224x224 归一化处理（mean `123.675 116.28 103.53`、scale `0.01712475 0.017507 0.01742919`）。
- S0 设置 `debug_mode: "dump_calibration_data"` 与 `optimization: "set_all_nodes_int16"`；S1/S2 未设置这两项。
- S0 使用 `working_dir: 'EfficientFormerv2_s0_int16_model_output'`，S1/S2 使用 `EfficientFormerv2_s{1,2}_224x224_nv12`。
- 按各 YAML 的输出目录分别构建，并运行上文命令。
