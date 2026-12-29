[English](README.md) | 简体中文

# EfficientFormer 转换

本目录提供转换资产：两份参考 PTQ YAML
（`EfficientFormer_l1_config.yaml`、`EfficientFormer_l3_config.yaml`）。
编译前，按 YAML 指定路径准备模型 ONNX 图与校准数据，再使用下文 OE 命令。

<a id="source-model"></a>
## 源模型

EfficientFormer-L1 与 EfficientFormer-L3（论文 [EfficientFormer:
Vision Transformers at MobileNet
Speed](https://arxiv.org/abs/2206.01191)）。

YAML 期望
`./efficientformer_l1.onnx` / `./efficientformer_l3.onnx`；导出时按模型变体准备匹配权重，并将图保存至对应 YAML 路径。

其他参考：[arXiv:2206.00171](https://arxiv.org/abs/2206.00171).

### 固定版本的 timm 权重

从下表链接的版本下载 `model.safetensors`。根据 [converted.json](converted.json) 核对模型名、权重和 YAML 配置。

| timm 模型 | 权重版本 | X5 配置 |
| --- | --- | --- |
| `efficientformer_l1.snap_dist_in1k` | [`8738a5819080`](https://huggingface.co/timm/efficientformer_l1.snap_dist_in1k/blob/8738a58190800aaf5995f453b05f643df453a565/README.md) | [timm-l1-snap-dist-in1k](recipes/timm-l1-snap-dist-in1k_x5.yaml) |
| `efficientformer_l3.snap_dist_in1k` | [`ca929ef48f05`](https://huggingface.co/timm/efficientformer_l3.snap_dist_in1k/blob/ca929ef48f056232098ad9226a69e4c29a00cc46/README.md) | [timm-l3-snap-dist-in1k](recipes/timm-l3-snap-dist-in1k_x5.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── recipes/                      # 各板卡的 timm 配置
├── converted.json                # X5 权重与导出配置
├── converted_targets_20261103.json  # S 系列模型与校验值
├── EfficientFormer_l1_config.yaml  # 配置
├── EfficientFormer_l3_config.yaml  # 配置
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

模型转换在 x86 Linux 主机上的 RDK X5 OpenExplorer Docker 内执行
（march `bayes-e`）。

请准备含 `hb_mapper`、
`hb_perf`、`hrt_model_exec` 的工具链；离线
Docker 镜像可从 D-Robotics 开发者论坛
（[topic 35229](https://forum.d-robotics.cc/t/topic/35229)）获取。

S 系列的 timm 配置使用 SDK 3.7.0、hb_compile 3.5.3、HMCT 2.6.5 和 HBDK 4.7.5。S100、S100P 和 S600 的 `march` 分别为 `nash-e`、`nash-m` 和 `nash-p`。

<a id="export"></a>
## 导出

使用上游 EfficientFormer 流程和 `timm` 导出 ONNX：

1. 用 `timm.models.create_model` 创建目标 EfficientFormer 模型，如
   `efficientformer_l1` 或 `efficientformer_l3`。
2. 用 `torch.onnx.export` 导出模型。
3. 用 `onnxsim.simplify` 化简 ONNX 模型。
4. 在 OE 环境中编译化简后的 ONNX 模型（见"编译"）。

产物必须命名为 `efficientformer_l1.onnx` /
`efficientformer_l3.onnx` 并放在本目录（或修改 YAML 的 `onnx_model`）。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

**ONNX文件下载**：

安装 timm 和 ONNX。

```shell
pip install timm onnx
```

模型转换以 efficientformer_l1 为例：

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.efficientformer import efficientformer_l1, efficientformer_l3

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
    model = create_model('efficientformer_l1', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "efficientformer_l1.onnx"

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
        simplified_onnx_file_path = "efficientformer_l1.onnx"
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
python3 utils/tools/classification_conversion/export.py --model efficientformer_l1.snap_dist_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

导出工具检查重参数化结果，并用固定随机输入和一张校准图对比 PyTorch 与 ONNX Runtime 在 CPU 上的输出。请保留 `model.onnx` 和同目录的 `model.export.json`，供校准时使用。

<a id="calibration"></a>
## 校准

按 YAML 准备校准数据： `./calibration_data_rgb_f32`
（float32 RGB `.npy`）。在 224x224 尺寸下按 YAML 数值处理数据：mean
`123.675 116.28 103.53`、scale `0.01712475 0.017507 0.01742919`。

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

在 OE 环境内、两个输入就绪后，编译对应变体：

```bash
# 输入：./efficientformer_l1.onnx + ./calibration_data_rgb_f32
# 输出前缀：EfficientFormer_224x224_nv12
hb_mapper checker --config EfficientFormer_l1_config.yaml
hb_mapper makertbin --config EfficientFormer_l1_config.yaml
```

两份 YAML 均使用 `calibration_type: 'default'` 加
`optimization: "set_all_nodes_int16"`、`compile_mode: 'latency'` /
`optimize_level: 'O3'`；L3 另设 `jobs: 64`，且比 L1 携带更多
`node_info` Softmax int16 配置。

### X5 的 timm 配置

在仓库根目录复制 YAML，再进入 X5 OE 容器的 `/path/to/run` 目录运行 Mapper。

```bash
cp samples/vision/efficientformer/conversion/recipes/timm-l1-snap-dist-in1k_x5.yaml /path/to/run/compile.yaml
# 在 X5 OE 容器中进入 /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S 系列 INT16 编译

按板卡和版本选择 YAML。每个目标分别执行训练后量化（PTQ），生成独立的 BC、NodeInfo 和 OE 报告。配置采用 INT16 激活和 O1 优化，模型输出为 float32 logits。

| S 系列版本 | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_l1_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_l1_snap_dist_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_l1_snap_dist_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_l3_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_l3_snap_dist_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_l3_snap_dist_in1k_s_int16_o1_20261103_s600_model.yaml) |

以 S100 的 `timm-l1-snap-dist-in1k-s-int16-o1-20261103` 为例。在仓库根目录复制文件，再将工作目录挂载到 S 系列 SDK 容器内的相同路径，执行编译。

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/efficientformer/conversion/recipes/timm_l1_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# 在 S 系列 SDK 容器中执行
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/efficientformer_l1_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## 检查编译产物

使用 `hb_perf` 和 `hrt_model_exec` 检查 X5 的 BIN，或用 `hb_model_info` 检查 HBM。固定版本的模型应接收 224×224 NV12 输入，输出 1,000 个 float32 分类分数。可结合 OE 报告和 NodeInfo 排查转换问题。

在目标板卡上，从仓库根目录运行 [Python 示例](../runtime/python/README_cn.md#usage)。将路径替换为 `l1` 的编译产物，检查前 5 个类别及其分数。

```bash
python3 samples/vision/efficientformer/runtime/python/main.py --target x5 \
  --asset-id x5:efficientformer:EfficientFormer_l1_224x224_nv12.bin \
  --model-path /path/to/EfficientFormer_l1_224x224_nv12.bin
```

<a id="artifacts"></a>
## 产物

使用 `EfficientFormer_l1_config.yaml` 或 `EfficientFormer_l3_config.yaml`
及其匹配的 ONNX 图和校准目录。

固定版本配置将 X5 文件写入 `compiled/*.bin`，S 系列文件写入 `compiled/model/*.hbm`。部署路径见[模型清单](../model/README_cn.md#artifacts)，配置摘要、校准图片数量和校验值见 [S 系列转换记录](converted_targets_20261103.json)。

<a id="known-gaps"></a>
## 补充准备

- 从匹配的上游权重与导出流程准备 `efficientformer_l1.onnx` 或 `efficientformer_l3.onnx`。
- 按所选 YAML 的 RGB/NCHW 归一化准备 `./calibration_data_rgb_f32`（mean `123.675 116.28 103.53`、scale `0.01712475 0.017507 0.01742919`）。
- 两份 YAML 共用 `working_dir: 'EfficientFormer_224x224_nv12_int16'` 与 `output_model_file_prefix: 'EfficientFormer_224x224_nv12'`；每次在独立工作目录构建一个变体，并在部署前使用对应 Manifest 文件名。
- 使用匹配 YAML 执行上文 OE 命令。
