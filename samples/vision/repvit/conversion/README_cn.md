[English](README.md) | 简体中文

# RepViT 转换

<a id="source-model"></a>
## 源模型

使用 `timm.models.create_model` 构造 repvit_m0_9/m1_0/m1_1，通过 PyTorch 导出并使用 onnxsim 简化。构建时记录 timm/PyTorch 版本、上游源码修订与权重摘要。

转换 timm 变体时，从下列模型页获取 `model.safetensors`，并按 [converted.json](converted.json) 核对版本和 SHA-256。

- [`repvit_m0_9.dist_450e_in1k` · `c073717dd84b`](https://huggingface.co/timm/repvit_m0_9.dist_450e_in1k/blob/c073717dd84b5af671dd51b187b99ac55b2af4f0/README.md)
- [`repvit_m1_0.dist_450e_in1k` · `0e20f9f1bfa9`](https://huggingface.co/timm/repvit_m1_0.dist_450e_in1k/blob/0e20f9f1bfa9772e63b813835bab2d6f0d168f89/README.md)
- [`repvit_m1_1.dist_450e_in1k` · `ff441038a429`](https://huggingface.co/timm/repvit_m1_1.dist_450e_in1k/blob/ff441038a42982fff1c8c75be7c794f9ba76db72/README.md)

<a id="directory"></a>
## 目录结构

```text
conversion/
├── recipes/  # 各板卡的编译配置
├── converted_targets_20261103.json  # S 系列模型与校验值
├── converted.json  # X5 timm 权重信息
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── RepViT_m0_9_config.yaml  # 配置
├── RepViT_m1_0_config.yaml  # 配置
└── RepViT_m1_1_config.yaml  # 配置
```

<a id="toolchain-targets"></a>
## 工具链与目标

3 份 YAML 面向 X5 `march: bayes-e`。构建时记录使用的 OE 版本。

| 配置 | ONNX 输入路径 | 工作目录 | 输出文件名 |
| --- | --- | --- | --- |
| `RepViT_m0_9_config.yaml` | `./repvit_m0_9.onnx` | `RepViT_224x224_nv12` | `RepViT_224x224_nv12.bin` |
| `RepViT_m1_0_config.yaml` | `./repvit_m1_0.onnx` | `RepViT_224x224_nv12` | `RepViT_224x224_nv12.bin` |
| `RepViT_m1_1_config.yaml` | `./repvit_m1_1.onnx` | `RepViT_224x224_nv12` | `RepViT_224x224_nv12.bin` |

工具链资源

- [OE Docker 环境](https://forum.d-robotics.cc/t/topic/35229)

### S 系列编译配置

使用 S SDK 3.7.0（hb_compile 3.5.3、HMCT 2.6.5、HBDK 4.7.5）。按变体和板卡选择 YAML，权重、ONNX 图和校验值见[转换记录](converted_targets_20261103.json)。

| 变体 | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | [`nash-e`](recipes/timm_m0_9_dist_450e_in1k_s_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/timm_m0_9_dist_450e_in1k_s_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/timm_m0_9_dist_450e_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | [`nash-e`](recipes/timm_m1_0_dist_450e_in1k_s_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/timm_m1_0_dist_450e_in1k_s_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/timm_m1_0_dist_450e_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | [`nash-e`](recipes/timm_m1_1_dist_450e_in1k_s_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/timm_m1_1_dist_450e_in1k_s_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/timm_m1_1_dist_450e_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="export"></a>
## ONNX 导出

使用下面的 ONNX 导出示例，在上表路径准备匹配图，名义输入 RGB NCHW 1×3×224×224、输出 ImageNet-1k。YAML input_shape/input_name 为空，维度与名称从图读取，必须核对。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

在同一环境中安装 timm 和 ONNX。

```shell
pip install timm onnx
```

模型转换以 repvit_m0_9 为例，其余两个模型同理：

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.repvit import repvit_m0_9, repvit_m1_0, repvit_m1_1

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
    model = create_model('repvit_m0_9', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "repvit_m0_9.onnx"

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
        simplified_onnx_file_path = "repvit_m0_9.onnx"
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
python3 utils/tools/classification_conversion/export.py --model repvit_m0_9.dist_450e_in1k \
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

在 OE 环境内、补齐 ONNX 图与校准数据前提后执行：

```bash
# 从仓库根目录进入转换目录
cd samples/vision/repvit/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./repvit_m0_9.onnx
hb_mapper makertbin --model-type onnx --config RepViT_m0_9_config.yaml
```

该配置预期输出为 `RepViT_224x224_nv12/RepViT_224x224_nv12.bin`，三个原始 X5 配置均使用 latency/O3。它们共用输出目录和文件名，请分开构建以免覆盖。YAML 删除 Quantize/Dequantize/Transpose/Cast/Reshape 节点；编译后将输出与浮点模型比较，确认这些节点变换适合所选图。

### 编译 X5 timm 模型

从仓库根目录复制匹配变体的 YAML，在 X5 OE 容器中进入 `/path/to/run` 运行 Mapper。生成的模型位于 `compiled/`。

```bash
cp samples/vision/repvit/conversion/recipes/timm-m0-9-dist-450e-in1k_x5.yaml /path/to/run/compile.yaml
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

推理前，确认输入为 224×224 打包 NV12，输出为去除单维度后形状为 `(1000,)` 的 float32 分数。以首个变体为例：

```bash
# 在 X5 上从仓库根目录运行
python3 samples/vision/repvit/runtime/python/main.py --target x5 \
  --asset-id x5:repvit:RepViT_m0_9_224x224_nv12.bin \
  --model-path samples/vision/repvit/conversion/RepViT_224x224_nv12/RepViT_224x224_nv12.bin \
  --test-img samples/vision/repvit/test_data/yurt.JPEG
```

选择与模型匹配的目标和完整引用。使用编译模型前，将其输出和数据集精度与浮点模型比较。

### S 系列板卡

用 `hb_model_info` 查看 HBM，确认输入为 uint8 类型的 Y 和 UV 两个平面，输出为 1,000 个 float32 分数。按 [Python 运行说明](../runtime/python/README_cn.md#usage)检查模型选择。

<a id="artifacts"></a>
## 产物

编译输出路径见上表，各变体的部署文件名与目标见[模型准备](../model/README_cn.md#artifacts)。将对应变体的编译结果复制到样例的 `model/` 目录。

<a id="known-gaps"></a>
## 补充准备

构建前请选择权重并准备有代表性的校准图片。使用原始 X5 配置时，将 ONNX 放在 YAML 旁，准备 `./calibration_data_rgb_f32`，每个变体使用独立的构建目录。
