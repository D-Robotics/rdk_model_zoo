[English](README.md) | 简体中文

# MobileOne 转换

<a id="source-model"></a>
## 源模型

使用 apple/ml-mobileone 上游流程：加载匹配的未融合权重，执行 `reparameterize_model(model)`，再导出并简化 ONNX。构建时记录上游修订、包版本与权重摘要。

### 固定版本的 timm 权重与配置

转换 `timm-` 规格时，请按 [timm 转换步骤](#timm-conversion)操作。从下表的指定版本下载 `model.safetensors`，对照 [converted.json](converted.json) 核对 SHA-256。其他 X5 规格使用本目录下的基础配置。

在下表 X5 规格名后加上 `-s-int16-o1-20261103`，即可得到 S 系列规格名。按板卡选择 YAML，ONNX、校准集、编译配置和产物摘要见 [S 系列转换记录](converted_targets_20261103.json)。

| X5 规格 | 权重版本 | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-s0-apple-in1k` | [2f1da1a4433b](https://huggingface.co/timm/mobileone_s0.apple_in1k/blob/2f1da1a4433b0636bace873cab611c9ee90d40de/README.md) | [YAML](recipes/timm-s0-apple-in1k_x5.yaml) | [YAML](recipes/timm_s0_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s0_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s0_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s1-apple-in1k` | [c4a13fe645a4](https://huggingface.co/timm/mobileone_s1.apple_in1k/blob/c4a13fe645a42cbb683439dfb1934c815155f2a0/README.md) | [YAML](recipes/timm-s1-apple-in1k_x5.yaml) | [YAML](recipes/timm_s1_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s1_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s1_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s2-apple-in1k` | [0cd6548c3117](https://huggingface.co/timm/mobileone_s2.apple_in1k/blob/0cd6548c311753d2dd525d414c22fce35738264c/README.md) | [YAML](recipes/timm-s2-apple-in1k_x5.yaml) | [YAML](recipes/timm_s2_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s2_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s2_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s3-apple-in1k` | [29a687f5d735](https://huggingface.co/timm/mobileone_s3.apple_in1k/blob/29a687f5d735adb9ee23667dce14b60e8eaa6e88/README.md) | [YAML](recipes/timm-s3-apple-in1k_x5.yaml) | [YAML](recipes/timm_s3_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s3_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s3_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s4-apple-in1k` | [f4dfe4c260ea](https://huggingface.co/timm/mobileone_s4.apple_in1k/blob/f4dfe4c260ea8d7d07ac6c06042fe254efdd329a/README.md) | [YAML](recipes/timm-s4-apple-in1k_x5.yaml) | [YAML](recipes/timm_s4_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s4_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s4_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── converted.json  # 固定权重与 X5 导出记录
├── converted_targets_20261103.json  # S 系列编译记录
├── recipes/  # 各板卡的 timm 配置
├── MobileOne_S0_config.yaml  # 配置
├── MobileOne_S1_config.yaml  # 配置
├── MobileOne_S2_config.yaml  # 配置
├── MobileOne_S3_config.yaml  # 配置
├── MobileOne_S4_config.yaml  # 配置
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

以下导出、校准和编译示例使用 X5 基础配置。`timm-` 模型请参阅 [X5 和 S 系列转换步骤](#timm-conversion)。

5 份 YAML 面向 X5 `march: bayes-e`。构建时记录使用的 OE 版本。

| 配置 | ONNX 输入路径 | 工作目录 | 编译产物文件名 |
| --- | --- | --- | --- |
| `MobileOne_S0_config.yaml` | `./mobileone_s0.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |
| `MobileOne_S1_config.yaml` | `./mobileone_s1.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |
| `MobileOne_S2_config.yaml` | `./mobileone_s2.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |
| `MobileOne_S3_config.yaml` | `./mobileone_s3.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |
| `MobileOne_S4_config.yaml` | `./mobileone_s4.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |

[下载 OE Docker 环境](https://forum.d-robotics.cc/t/topic/35229)

<a id="export"></a>
## ONNX 导出

使用 apple/ml-mobileone 上游流程：加载匹配的未融合权重，执行 `reparameterize_model(model)`，再导出并简化 ONNX。构建时记录上游修订、包版本与权重摘要。

按上表路径保存 ONNX 图，输入为 RGB NCHW 1×3×224×224，输出为 ImageNet-1k 分类分数。YAML 的 `input_shape` 和 `input_name` 为空，编译前请核对图中的输入尺寸和名称。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

在 PyTorch 环境中安装导出依赖。

```shell
pip install timm onnx
```

下载上游模型源码。

```shell
git clone https://github.com/apple/ml-mobileone.git
```

模型转换以 mobileone_s0 为例，其余四个模型同理：

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify

from mobileone import *

def count_parameters(onnx_model_path):
    # 加载 ONNX 模型
    model = onnx.load(onnx_model_path)
    # 读取初始化张量（模型权重）
    initializer = model.graph.initializer

    # 计算参数总量
    total_params = 0
    for tensor in initializer:
        # 获取权重张量的维度
        dims = tensor.dims
        # 各维度相乘，得到当前张量的参数量
        params = 1
        for dim in dims:
            params *= dim
        total_params += params

    return total_params

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = "mobileone_s0_unfused.pth.tar"
    model = mobileone(variant='s0')
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model = reparameterize_model(model)

    # print(model)

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "mobileone_s0.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        opset_version=11,
        verbose=True,
        input_names=["data"],  # 输入名
        output_names=["output"],  # 输出名
        keep_initializers_as_inputs=True
    )

    # 简化 ONNX 模型
    model_simp, check = simplify(onnx_file_path)

    if check:
        print("Simplified model is valid.")
        simplified_onnx_file_path = "mobileone_s0.onnx"
        onnx.save(model_simp, simplified_onnx_file_path)
        print(f"Simplified model saved to {simplified_onnx_file_path}")
    else:
        print("Simplified model is invalid!")

    onnx_model_path = simplified_onnx_file_path  # 替换为本地 ONNX 路径
    total_params = count_parameters(onnx_model_path)
    print(f"Total number of parameters in the model: {total_params}")
```

<a id="calibration"></a>
## 校准

所有 YAML 需要 `./calibration_data_rgb_f32`（float32、校准 default），训练输入 RGB/NCHW、运行输入 NV12。mean 为 123.675/116.28/103.53，scale 为 0.01712475/0.017507/0.01742919。

自行选择代表性图片，按模型输入和归一化配置生成 RGB 浮点校准数据。

<a id="compile"></a>
## 编译

准备好 ONNX 图和校准数据后，在 OE 环境中执行以下命令。

```bash
# 从仓库根目录进入转换目录
cd samples/vision/mobileone/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./mobileone_s0.onnx
hb_mapper makertbin --model-type onnx --config MobileOne_S0_config.yaml
```

该配置预期输出为 `MobileOne_224x224_nv12_int8/MobileOne_224x224_nv12.bin`，各配置均使用 latency/O3。所有变体共用 `MobileOne_224x224_nv12_int8` 目录及 `MobileOne_224x224_nv12` 前缀，必须隔离构建并保留变体身份。YAML 设置 32 个编译 jobs，需要匹配构建主机资源；未设置删节点覆盖项或 debug_mode。

<a id="timm-conversion"></a>
### 转换固定版本的 timm 模型

每个模型使用独立的工作目录。在仓库根目录运行，先将示例路径替换为本地图片目录、权重文件和工作目录。导出依赖及 SDK 设置见[分类模型转换指南](../../../../utils/tools/classification_conversion/README.md)。

**导出与 X5 编译**　准备 200 张图片。Pillow 用双三次插值将短边缩放到 256 像素，再居中裁剪为 224×224。X5 使用未经归一化的 RGB float32 NCHW 二进制数据，由 Mapper 融合权重对应的归一化参数。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model mobileone_s0.apple_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/mobileone/conversion/recipes/timm-s0-apple-in1k_x5.yaml /path/to/run/compile.yaml
# 在 X5 OE 容器中执行
cd /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

导出工具分别用随机输入和一张校准图对比 PyTorch 与 ONNX 输出。将 `model.onnx` 和 `model.export.json` 一起保存。X5 的 `.bin` 生成在 `compiled/` 下。

**S100 / S100P / S600**　使用同一权重导出的模型及归一化参数。在仓库根目录执行以下命令，生成符合 ONNX 输入要求的归一化 `.npy` 校准数据。板端 NV12 输入仍使用配置中的均值和缩放系数。

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/mobileone/conversion/recipes/timm_s0_apple_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/s-run/calibration/normalized
```

使用 S SDK 3.7.0（hb_compile 3.5.3、HMCT 2.6.5、HBDK 4.7.5）。切换到 S100P 或 S600 时，同时替换 YAML 和 `--target`。各目标分别执行 PTQ、生成 BC，并保留完整的 NodeInfo 和 OE 报告。

按[分阶段编译步骤](../../../../utils/tools/classification_conversion/README.md)将工作目录挂载到 `/work`。复制 `compile.yaml` 为 `ptq.yaml`，将后者的 `working_dir` 设为 `/work/ptq-output`。

将 `compile.yaml` 的 `working_dir` 设为 `/work/compiled`，把编译命令中的 `MODEL` 替换为 YAML 的输出前缀。

S 系列配置使用 INT16 激活和 O1 优化。用 `hb_model_info` 检查生成的 `.hbm`，确认输入为分平面的 NV12，输出为 `[1,1000]` 的 float32 张量。

<a id="validation"></a>
## 转换后验证

推理前核对 packed NV12 几何 224×224、squeeze 后为 (1000,) 的 F32
分数输出。首个变体示例：

```bash
# 在 X5 的仓库根目录执行
python3 samples/vision/mobileone/runtime/python/main.py --target x5 \
  --asset-id x5:mobileone:MobileOne_S0_224x224_nv12.bin \
  --model-path samples/vision/mobileone/conversion/MobileOne_224x224_nv12_int8/MobileOne_224x224_nv12.bin \
  --test-img samples/vision/mobileone/test_data/tiger_beetle.JPEG
```

选择与模型匹配的目标和完整引用。使用编译模型前，将其输出和数据集精度与浮点模型比较。

<a id="artifacts"></a>
## 产物

编译输出路径见上表，各变体的部署文件名与目标见[模型准备](../model/README_cn.md#artifacts)。将对应变体的编译结果复制到样例的 `model/` 目录。

各板卡 `timm-` 规格的部署文件名见[模型清单](../model/README_cn.md#artifacts)。

<a id="known-gaps"></a>
## 补充准备

- 重新构建 MobileOne 时，加载匹配的未融合权重（例如 `mobileone_s0_unfused.pth.tar`），执行 `reparameterize_model(model)`，再导出并简化为所选 YAML 路径下的 RGB/NCHW 1×3×224×224 模型图。
- 按 YAML 的 mean `123.675/116.28/103.53`、scale `0.01712475/0.017507/0.01742919` 与 `default` 校准准备 `./calibration_data_rgb_f32` float32 RGB 数据。
- 使用 X5 `bayes-e` 配置构建，并记录实际框架与 OE 版本。
