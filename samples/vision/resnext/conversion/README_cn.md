[English](README.md) | 简体中文

# ResNeXt 转换

<a id="source-model"></a>
## 源模型

使用 timm 的 `resnext50_32x4d` 导出 ONNX，并用 `onnxsim` 简化模型。请记录软件包版本、权重版本和校验值。

转换 timm 变体时，从下列模型页获取 `model.safetensors`，并按 [converted.json](converted.json) 核对版本和 SHA-256。

- [`resnext50_32x4d.a1h_in1k` · `cc736cb09401`](https://huggingface.co/timm/resnext50_32x4d.a1h_in1k/blob/cc736cb0940158d05966023116d90fca4c38dae3/README.md)

<a id="directory"></a>
## 目录结构

```text
conversion/
├── recipes/  # 各板卡的编译配置
├── converted_targets_20261103.json  # S 系列模型与校验值
├── converted.json  # X5 timm 权重信息
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── ResNeXt50_32x4d_config.yaml  # 配置
```

<a id="toolchain-targets"></a>
## 工具链与目标

使用 X5 OpenExplorer 工具链，march 为 `bayes-e`。

| YAML | ONNX 路径（相对于转换目录） | 输出路径 |
| --- | --- | --- |
| `ResNeXt50_32x4d_config.yaml` | `./ResNeXt50_32x4d.onnx` | `ResNeXt50_32x4d_224x224_nv12/ResNeXt50_32x4d_224x224_nv12.bin` |

工具链资源

- [OE Docker 环境](https://forum.d-robotics.cc/t/topic/35229)

### S 系列编译配置

使用 S SDK 3.7.0（hb_compile 3.5.3、HMCT 2.6.5、HBDK 4.7.5）。按变体和板卡选择 YAML，权重、ONNX 图和校验值见[转换记录](converted_targets_20261103.json)。

| 变体 | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-50-32x4d-a1h-in1k-s-int16-o1-20261103` | [`nash-e`](recipes/timm_50_32x4d_a1h_in1k_s_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/timm_50_32x4d_a1h_in1k_s_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/timm_50_32x4d_a1h_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="export"></a>
## ONNX 导出

使用下面的导出示例，在 YAML 旁准备 `ResNeXt50_32x4d.onnx`，名义输入 RGB NCHW 1×3×224×224；input_shape/name 为空，从图读取。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

在同一环境中安装 timm 和 ONNX。

```shell
pip install timm onnx
```

模型转换以 resnext50_32x4d 为例：

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.resnet import resnext50_32x4d

def count_parameters(onnx_model_path):
    # 加载 ONNX 模型
    model = onnx.load(onnx_model_path)
    # 读取模型权重
    initializer = model.graph.initializer

    # 统计参数总量
    total_params = 0
    for tensor in initializer:
        # 读取权重张量的维度
        dims = tensor.dims
        # 各维长度相乘，得到该张量的参数量
        params = 1
        for dim in dims:
            params *= dim
        total_params += params

    return total_params

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model('resnext50_32x4d', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "ResNeXt50_32x4d.onnx"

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
        print("简化模型有效。")
        simplified_onnx_file_path = "ResNeXt50_32x4d.onnx"
        onnx.save(model_simp, simplified_onnx_file_path)
        print(f"简化模型已保存至 {simplified_onnx_file_path}")
    else:
        raise ValueError("简化模型无效。")

    onnx_model_path = simplified_onnx_file_path  # 替换为实际的 ONNX 模型路径
    total_params = count_parameters(onnx_model_path)
    print(f"模型参数总量为 {total_params}")
```

### 导出指定版本的 timm 权重

使用 PyTorch 2.8.0、timm 1.0.20、ONNX 1.17.0、ONNX Runtime 1.19.2、onnxsim 0.4.36 和 safetensors。在仓库根目录执行下列命令，将 200 张图片处理到新目录并导出模型。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model resnext50_32x4d.a1h_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb --output /path/to/run/model.onnx
```

导出脚本加载并核对权重，用一张真实图片和一组固定随机输入对照 PyTorch 与 ONNX Runtime 的输出。请保留同目录下的 `model.export.json` 供校准使用。

<a id="calibration"></a>
## 校准

### X5 原始配置

根据应用选择有代表性的图片及数量，将其转为 float32 RGB/NCHW 数据并放入 `./calibration_data_rgb_f32`。使用默认校准方法前，先确认数值范围与导出模型一致。

运行时使用 NV12 输入，均值为 `123.675/116.28/103.53`，缩放系数为 `0.01712475/0.017507/0.01742919`。

### X5 timm

X5 timm 配置直接使用导出阶段生成的 RGB/NCHW float32 原始文件，由 Mapper 完成归一化。

### S 系列校准

在仓库根目录运行以下命令，使用同一批 200 张图片和导出记录中的归一化参数。按板卡设置 `--target`。S 系列校准使用归一化的 float32 `.npy` 张量，运行时 NV12 的均值和缩放系数仍保留在 YAML 中。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/run/calibration/normalized
```

<a id="compile"></a>
## 编译

在 OE 环境内、ONNX 图与校准数据就绪后执行：

```bash
# 在仓库根目录运行
cd samples/vision/resnext/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./ResNeXt50_32x4d.onnx
hb_mapper makertbin --model-type onnx --config ResNeXt50_32x4d_config.yaml
```

使用 latency/O3 编译选项，输出基名与发布文件名相同。使用编译模型前，检查输入输出格式并评估精度。

### 编译 X5 timm 模型

从仓库根目录复制匹配变体的 YAML，在 X5 OE 容器中进入 `/path/to/run` 运行 Mapper。生成的模型位于 `compiled/`。

```bash
cp samples/vision/resnext/conversion/recipes/timm-50-32x4d-a1h-in1k_x5.yaml /path/to/run/compile.yaml
# 在 X5 OE 容器中执行
cd /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### 编译 S 系列模型

在构建目录中，将导出的模型放到 `./export/model.onnx`，校准张量放到 `./calibration/normalized/`。选择对应板卡的 YAML，按[分阶段编译说明](../../../../utils/tools/classification_conversion/README.md)执行。

每种架构分别执行 PTQ，保存对应的 BC 文件和完整 NodeInfo，再编译 HBM 并收集 OE 报告。在 `./compiled/model/` 中按 `output_model_file_prefix` 查找模型。配方采用 INT16 量化和 O1 优化，输出张量为 float32 `[1,1000]`。

<a id="validation"></a>
## 转换后验证

### X5

检查模型元数据。输入应为 224×224 打包 NV12，输出去除单维度后应为包含 1,000 个分数的 float32 向量。使用本地模型时，请同时指定 `--asset-id` 和 `--model-path`。

```bash
# 在 X5 上从仓库根目录运行发布模型
bash samples/vision/resnext/model/download.sh x5 50_32x4d
python3 samples/vision/resnext/runtime/python/main.py --target x5 --variant 50_32x4d
```

### S 系列板卡

用 `hb_model_info` 查看 HBM，确认输入为 uint8 类型的 Y 和 UV 两个平面，输出为 1,000 个 float32 分数。按 [Python 运行说明](../runtime/python/README_cn.md#usage)检查模型选择。

<a id="artifacts"></a>
## 产物

发布制品及落地路径见[模型准备](../model/README_cn.md#artifacts)。

<a id="known-gaps"></a>
## 补充准备

构建前请选择权重并准备有代表性的校准图片。使用原始 X5 配置时，将 ONNX 放在 YAML 旁，准备 `./calibration_data_rgb_f32`，每个变体使用独立的构建目录。
