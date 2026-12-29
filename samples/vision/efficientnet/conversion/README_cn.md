[English](README.md) | 简体中文

# EfficientNet 转换

Lite 配方可直接使用下文的导出脚本、校准脚本与逐变体 YAML。
X5 B2/B3/B4 需先准备匹配的 ONNX 图与[补充准备](#known-gaps)
列出的校准输入，再用对应 X5 YAML 编译。

<a id="source-model"></a>
## 源模型

- S（lite0..lite4）：经 `timm` 导出的 EfficientNet-Lite 权重
  （`tf_efficientnet_lite0.in1k`.. `tf_efficientnet_lite4.in1k`），即
  TensorFlow TPU EfficientNet-Lite 系列
  （<https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet>）。
- X5（b2/b3/b4）：EfficientNet B2/B3/B4。使用 timm 的
  `create_model → torch.onnx.export → onnxsim.simplify` 导出所选变体，
  并记录 ONNX 图使用的权重修订。

### 固定版本的 timm 权重

从下表链接的版本下载 `model.safetensors`。根据 [converted.json](converted.json) 核对模型名、权重和 YAML 配置。

| timm 模型 | 权重版本 | X5 配置 |
| --- | --- | --- |
| `efficientnet_b2.ra_in1k` | [`3577c4a7d847`](https://huggingface.co/timm/efficientnet_b2.ra_in1k/blob/3577c4a7d84723645311bb5a9e5086f1b62ec8e2/README.md) | [timm-b2-ra-in1k](recipes/timm-b2-ra-in1k_x5.yaml) |
| `efficientnet_b3.ra2_in1k` | [`0366a7551862`](https://huggingface.co/timm/efficientnet_b3.ra2_in1k/blob/0366a75518620e0f2077789202073759f2d61393/README.md) | [timm-b3-ra2-in1k](recipes/timm-b3-ra2-in1k_x5.yaml) |
| `efficientnet_b4.ra2_in1k` | [`442c00e15609`](https://huggingface.co/timm/efficientnet_b4.ra2_in1k/blob/442c00e15609ff467772913d230768706a406aca/README.md) | [timm-b4-ra2-in1k](recipes/timm-b4-ra2-in1k_x5.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── recipes/                      # 各板卡的 timm 配置
├── converted.json                # X5 权重与导出配置
├── converted_targets_20261103.json  # S 系列模型与校验值
├── EfficientNet_B2_config.yaml  # 配置
├── EfficientNet_B3_config.yaml  # 配置
├── EfficientNet_B4_config.yaml  # 配置
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── efficientnet_lite0_config.yaml  # 配置
├── efficientnet_lite1_config.yaml  # 配置
├── efficientnet_lite2_config.yaml  # 配置
├── efficientnet_lite3_config.yaml  # 配置
├── efficientnet_lite4_config.yaml  # 配置
├── get_calibration_data.py  # Python 脚本
├── get_efficientnet_lite0_onnx.py  # Python 脚本
├── get_efficientnet_lite1_onnx.py  # Python 脚本
├── get_efficientnet_lite2_onnx.py  # Python 脚本
├── get_efficientnet_lite3_onnx.py  # Python 脚本
├── get_efficientnet_lite4_onnx.py  # Python 脚本
├── timm2onnx_local.py  # Python 脚本
└── x86_inference.py  # Python 脚本
```

<a id="toolchain-targets"></a>
## 工具链与目标

在 x86 Linux 主机上的目标平台 OpenExplorer Docker 内执行模型转换。

- S100：march `nash-e`（交付 YAML 中的取值）。
- S600：同一配置将 march 改为 `nash-p`（改 YAML 或传工具链的 march
  覆盖参数）；量化配置其余不变。
- X5：march `bayes-e`。

- OE 资源入口（Docker + 开发包）：
  <https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview>
- OE 工具链手册：<https://toolchain.d-robotics.cc/>

工具链资源:

- [OE Docker 环境](https://forum.d-robotics.cc/t/topic/35229)

S 系列的 timm 配置使用 SDK 3.7.0、hb_compile 3.5.3、HMCT 2.6.5 和 HBDK 4.7.5。S100、S100P 和 S600 的 `march` 分别为 `nash-e`、`nash-m` 和 `nash-p`。

<a id="export"></a>
## 导出

### EfficientNet-Lite

工作目录为本 `conversion/` 目录。先安装导出依赖（在合适的 Python 3 环境中
`pip install timm onnx onnxsim`），再运行对应变体的导出脚本，例如：

```bash
# 输入：timm 权重 tf_efficientnet_lite0.in1k（由 timm 下载）
# 输出：./tf_efficientnet_lite0.onnx（opset 11，经 onnxsim 化简）
# 输出：脚本打印参数量并输出 "Simplified model is valid."
python3 get_efficientnet_lite0_onnx.py
```

| 变体 | 导出脚本 | ONNX 文件 | 前缀（== Manifest 文件名） | 输入 |
| --- | --- | --- | --- | --- |
| lite0 | `get_efficientnet_lite0_onnx.py` | `tf_efficientnet_lite0.onnx` | `efficientnet_lite0_224x224_nv12` | 224x224 |
| lite1 | `get_efficientnet_lite1_onnx.py` | `tf_efficientnet_lite1.onnx` | `efficientnet_lite1_240x240_nv12` | 240x240 |
| lite2 | `get_efficientnet_lite2_onnx.py` | `tf_efficientnet_lite2.onnx` | `efficientnet_lite2_260x260_nv12` | 260x260 |
| lite3 | `get_efficientnet_lite3_onnx.py` | `tf_efficientnet_lite3.onnx` | `efficientnet_lite3_300x300_nv12` | 300x300 |
| lite4 | `get_efficientnet_lite4_onnx.py` | `tf_efficientnet_lite4.onnx` | `efficientnet_lite4_380x380_nv12` | 380x380 |

`timm2onnx_local.py` 是替代辅助脚本：从本地下载的权重文件
（而非 timm hub）导出；需按目标变体修改其中的 `model_name`。

### X5 B2/B3/B4 ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

安装 timm 和 ONNX。

```shell
pip install timm onnx
```

模型转换以 efficientnet_b2 为例，其余两个模型同理：

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.efficientnet import efficientnet_b2, efficientnet_b3, efficientnet_b4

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
    model = create_model('efficientnet_b2', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "efficientnet_b2.onnx"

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
        simplified_onnx_file_path = "efficientnet_b2.onnx"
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
python3 utils/tools/classification_conversion/export.py --model efficientnet_b2.ra_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

导出工具检查重参数化结果，并用固定随机输入和一张校准图对比 PyTorch 与 ONNX Runtime 在 CPU 上的输出。请保留 `model.onnx` 和同目录的 `model.export.json`，供校准时使用。

<a id="calibration"></a>
## 校准

### EfficientNet-Lite

工作目录为本 `conversion/` 目录。一个脚本服务全部五个变体：

```bash
# 输入：ILSVRC2012_val_*.JPEG 图像（脚本使用排序后的前 100 张）
# 输出：./calibration_data_rgb/*.npy（float32），与 YAML 的 cal_data_dir 一致
# 输出：打印 "成功生成 ... 个校准数据文件"（列出 100 个文件）
python3 get_calibration_data.py
```

预处理链为 `ShortSideResize(224) → CenterCrop(224) → HWC2CHW →
Scale(255.0) → Mean([127,127,127]) → Scale(0.007843)`，已与每份 YAML 的
`mean_value: 127 127 127` / `scale_value: 0.007843 0.007843 0.007843`
一致——脚本与 YAML 数值吻合。

运行前请检查以下两项。

1. 脚本默认的 `src_image_dir` 指向原 OpenExplorer 校准目录
   （`../../../open_explorer/samples/ai_toolchain/.../calibration_data/imagenet/`）。
   运行前请把
   `src_image_dir` 改为你自己的 ILSVRC2012 验证集 JPEG 目录。
2. resize/crop 对**所有**变体固定为 224（包括 240/260/300/380 的
   lite1..lite4）；配方对全部变体复用同一套校准数据。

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

### EfficientNet-Lite

工作目录为本 `conversion/` 目录，位于 OE Docker 内，且已完成导出与校准：

```bash
# S100 构建（输入：./tf_efficientnet_lite0.onnx + ./calibration_data_rgb）
# 输出：./model_output/efficientnet_lite0_224x224_nv12.hbm
hb_compile --config efficientnet_lite0_config.yaml
```

S600 需先把 YAML 中 `march` 从 `nash-e` 改为 `nash-p`（或传工具链的
march 覆盖参数）。输出前缀与 Manifest 文件名完全一致，产出的 `.hbm`
无需改名即可复制到 `model/s100/` 或 `model/s600/`。只有修改源模型或
转换配置时才需要重新构建——运行时 sample 下载的是已发布制品。

X5 YAML 用对应的 X5 OE 流程编译（`hb_mapper`/`hb_compile` + 配置
文件）；未固定的部分见[补充准备](#known-gaps)。

### X5 的 timm 配置

在仓库根目录复制 YAML，再进入 X5 OE 容器的 `/path/to/run` 目录运行 Mapper。

```bash
cp samples/vision/efficientnet/conversion/recipes/timm-b2-ra-in1k_x5.yaml /path/to/run/compile.yaml
# 在 X5 OE 容器中进入 /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S 系列 INT16 编译

按板卡和版本选择 YAML。每个目标分别执行训练后量化（PTQ），生成独立的 BC、NodeInfo 和 OE 报告。配置采用 INT16 激活和 O1 优化，模型输出为 float32 logits。

| S 系列版本 | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-b2-ra-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_b2_ra_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b2_ra_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b2_ra_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b3-ra2-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_b3_ra2_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b3_ra2_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b3_ra2_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b4-ra2-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_b4_ra2_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b4_ra2_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b4_ra2_in1k_s_int16_o1_20261103_s600_model.yaml) |

以 S100 的 `timm-b2-ra-in1k-s-int16-o1-20261103` 为例。在仓库根目录复制文件，再将工作目录挂载到 S 系列 SDK 容器内的相同路径，执行编译。

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/efficientnet/conversion/recipes/timm_b2_ra_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# 在 S 系列 SDK 容器中执行
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/efficientnet_b2_ra_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## 检查编译产物

在安装了 `horizon_tc_ui` 的 x86 OE 环境中运行 `x86_inference.py`，比较 Lite 的 ONNX、HBIR 和 HBM 输出。

使用 `hb_perf` 和 `hrt_model_exec` 检查 X5 的 BIN，或用 `hb_model_info` 检查 HBM。固定版本的模型应接收 224×224 NV12 输入，输出 1,000 个 float32 分类分数。可结合 OE 报告和 NodeInfo 排查转换问题。

在目标板卡上，从仓库根目录运行 [Python 示例](../runtime/python/README_cn.md#usage)。将路径替换为 `lite0` 的编译产物，检查前 5 个类别及其分数。

```bash
python3 samples/vision/efficientnet/runtime/python/main.py --target s100 \
  --asset-id s:efficientnet:s100/efficientnet_lite0_224x224_nv12.hbm \
  --model-path /path/to/efficientnet_lite0_224x224_nv12.hbm
```

<a id="artifacts"></a>
## 配方文件

基础配方包括三份 X5 YAML、五份 S YAML、五个逐变体导出脚本、
校准脚本、`timm2onnx_local.py` 和 `x86_inference.py`，共 16 个配方文件。

S YAML 使用 `working_dir: './model_output'`、
`calibration_type: 'max'`、`optimize_level: 'O2'`。

X5 YAML 使用
`calibration_type: 'default'`、`compile_mode: 'latency'`、
`optimize_level: 'O3'`，且 B2/B4 携带 B3 没有的 `node_info` int16
配置。

固定版本配置将 X5 文件写入 `compiled/*.bin`，S 系列文件写入 `compiled/model/*.hbm`。部署路径见[模型清单](../model/README_cn.md#artifacts)，配置摘要、校准图片数量和校验值见 [S 系列转换记录](converted_targets_20261103.json)。

<a id="known-gaps"></a>
## 补充准备

- X5 构建需准备 B2/B3/B4 ONNX 图及 `./calibration_data_rgb_f32` float32 RGB `.npy` 输入。
- 按 YAML 数值处理：mean `123.675 116.28 103.53`、scale `0.01712475 0.017507 0.01742919`、输入 224x224。
- 三份 X5 YAML 均使用 `output_model_file_prefix: 'EfficientNet_224x224_nv12'` 与 `debug_mode: 'dump_calibration_data'`；B3 使用 `working_dir: 'model_output'`，B2/B4 使用 `'EfficientNet_224x224_nv12'`。
- 各变体在独立目录构建，并用对应 Manifest 文件名保存产物。
- 使用上文 checker/编译命令和 X5 OE 工具链。
- S100/S600 按本指南前文完整 `hb_compile` 配方操作。
