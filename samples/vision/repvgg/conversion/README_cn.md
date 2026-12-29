[English](README.md) | 简体中文

# RepVGG 转换

<a id="source-model"></a>
## 源模型

按官方 RepVGG 流程加载训练权重，以 `create_RepVGG_B1g2(deploy=False)` 创建模型，并在 ONNX 导出前运行 `repvgg_model_convert`。构建时记录源码修订、PyTorch 版本与权重摘要。

### 固定版本的 timm 权重与配置

转换 `timm-` 规格时，请按 [timm 转换步骤](#timm-conversion)操作。从下表的指定版本下载 `model.safetensors`，对照 [converted.json](converted.json) 核对 SHA-256。其他 X5 规格使用本目录下的基础配置。

在下表 X5 规格名后加上 `-s-int16-o1-20261103`，即可得到 S 系列规格名。按板卡选择 YAML，ONNX、校准集、编译配置和产物摘要见 [S 系列转换记录](converted_targets_20261103.json)。

| X5 规格 | 权重版本 | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-a0-rvgg-in1k` | [e292d220aa8b](https://huggingface.co/timm/repvgg_a0.rvgg_in1k/blob/e292d220aa8b811232037f8aa6d6c8c552dbd0c0/README.md) | [YAML](recipes/timm-a0-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_a0_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_a0_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_a0_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-a1-rvgg-in1k` | [a08d66137071](https://huggingface.co/timm/repvgg_a1.rvgg_in1k/blob/a08d661370717300608086640790e6a4f54ac802/README.md) | [YAML](recipes/timm-a1-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_a1_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_a1_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_a1_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-a2-rvgg-in1k` | [87d4d383cb45](https://huggingface.co/timm/repvgg_a2.rvgg_in1k/blob/87d4d383cb45031cb9fa2fc8ddca73fd6649240f/README.md) | [YAML](recipes/timm-a2-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_a2_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_a2_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_a2_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b0-rvgg-in1k` | [cad20ccf7d40](https://huggingface.co/timm/repvgg_b0.rvgg_in1k/blob/cad20ccf7d400643ebb88cc9403ec97d101e6531/README.md) | [YAML](recipes/timm-b0-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_b0_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b0_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b0_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b1g4-rvgg-in1k` | [54ad9d95acf3](https://huggingface.co/timm/repvgg_b1g4.rvgg_in1k/blob/54ad9d95acf3a556fa8c9a38a58c4ff0a352666a/README.md) | [YAML](recipes/timm-b1g4-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_b1g4_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b1g4_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b1g4_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── converted.json  # 固定权重与 X5 导出记录
├── converted_targets_20261103.json  # S 系列编译记录
├── recipes/  # 各板卡的 timm 配置
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── RepVGG_A0_config.yaml  # 配置
├── RepVGG_A1_config.yaml  # 配置
├── RepVGG_A2_config.yaml  # 配置
├── RepVGG_B0_config.yaml  # 配置
├── RepVGG_B1g2_config.yaml  # 配置
└── RepVGG_B1g4_config.yaml  # 配置
```

<a id="toolchain-targets"></a>
## 工具链与目标

以下导出、校准和编译示例使用 X5 基础配置。`timm-` 模型请参阅 [X5 和 S 系列转换步骤](#timm-conversion)。

6 份 YAML 面向 X5 `march: bayes-e`。构建时记录使用的 OE 版本。

| 配置 | ONNX 输入路径 | 工作目录 | 编译产物文件名 |
| --- | --- | --- | --- |
| `RepVGG_A0_config.yaml` | `./RepVGG-A0.onnx` | `RepVGG-A0_224x224_nv12` | `RepVGG-A0_224x224_nv12.bin` |
| `RepVGG_A1_config.yaml` | `./RepVGG-A1.onnx` | `RepVGG-A1_224x224_nv12` | `RepVGG-A1_224x224_nv12.bin` |
| `RepVGG_A2_config.yaml` | `./RepVGG-A2.onnx` | `RepVGG-A2_224x224_nv12` | `RepVGG-A2_224x224_nv12.bin` |
| `RepVGG_B0_config.yaml` | `./RepVGG-B0.onnx` | `RepVGG-B0_224x224_nv12` | `RepVGG-B0_224x224_nv12.bin` |
| `RepVGG_B1g2_config.yaml` | `./RepVGG-B1g2.onnx` | `RepVGG-B1g2_224x224_nv12` | `RepVGG-B1g2_224x224_nv12.bin` |
| `RepVGG_B1g4_config.yaml` | `./RepVGG-B1g4.onnx` | `RepVGG-B1g4_224x224_nv12` | `RepVGG-B1g4_224x224_nv12.bin` |

[下载 OE Docker 环境](https://forum.d-robotics.cc/t/topic/35229)

<a id="export"></a>
## ONNX 导出

按官方 RepVGG 流程加载训练权重，以 `create_RepVGG_B1g2(deploy=False)` 创建模型，并在 ONNX 导出前运行 `repvgg_model_convert`。构建时记录源码修订、PyTorch 版本与权重摘要。

按上表路径保存 ONNX 图，输入为 RGB NCHW 1×3×224×224，输出为 ImageNet-1k 分类分数。YAML 的 `input_shape` 和 `input_name` 为空，编译前请核对图中的输入尺寸和名称。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

在 PyTorch 环境中安装导出依赖。

```shell
pip install timm onnx
```

在 Model Zoo 仓库根目录下载 RepVGG 源码：

```shell
git clone https://github.com/DingXiaoH/RepVGG.git
```

从 [RepVGG 官方仓库](https://github.com/DingXiaoH/RepVGG)的预训练模型列表获取 `RepVGG-B1g2-train.pth`，放入刚克隆的 `RepVGG/` 目录；也可将下面的 `model_path` 改为权重绝对路径。将以下代码保存为 `RepVGG/export_onnx.py`。

模型转换以 RepVGG-B1g2 为例，其余五个模型需选择对应的构造函数和权重：

```Python
from repvgg import *
import torch
import onnx
import torch.onnx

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
    model_path = "RepVGG-B1g2-train.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_RepVGG_B1g2(deploy=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model = repvgg_model_convert(model)

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "RepVGG-B1g2.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        opset_version=11,
        verbose=True,
        input_names=["data"],  # 输入名
        output_names=["output"],  # 输出名
    )

    param_count = count_parameters(onnx_file_path)
    print(f'Total number of parameters: {param_count}')
```

在 Model Zoo 仓库根目录执行导出，再将生成的 ONNX 放入转换目录：

```bash
cd RepVGG
python3 export_onnx.py
cp RepVGG-B1g2.onnx ../samples/vision/repvgg/conversion/
cd ..
```

<a id="calibration"></a>
## 校准

所有 YAML 需要 `./calibration_data_rgb_f32`（float32、校准 default），训练输入 RGB/NCHW、运行输入 NV12。mean 为 123.675/116.28/103.53，scale 为 0.01712475/0.017507/0.01742919。

自行选择代表性图片，按模型输入和归一化配置生成 RGB 浮点校准数据。

<a id="compile"></a>
## 编译

在 OE 环境内准备对应变体的 ONNX 图与校准数据。以下 A0 示例使用 `RepVGG-A0.onnx`；编译上面的 B1g2 导出文件时，将 checker 的模型路径设为 `./RepVGG-B1g2.onnx`，makertbin 的配置设为 `RepVGG_B1g2_config.yaml`：

```bash
# 从仓库根目录进入转换目录
cd samples/vision/repvgg/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./RepVGG-A0.onnx
hb_mapper makertbin --model-type onnx --config RepVGG_A0_config.yaml
```

该配置预期输出为 `RepVGG-A0_224x224_nv12/RepVGG-A0_224x224_nv12.bin`，各配置均使用 latency/O3。各变体目录/前缀不同，形式如 `RepVGG-A0`。编译文件名用连字符，而发布文件名用下划线。

每份 YAML 还配置删除 Quantize/Dequantize/Transpose/Cast/Reshape 节点并启用 dump_calibration_data；这些变换后须验证图语义，并与浮点模型比较输出。

<a id="timm-conversion"></a>
### 转换固定版本的 timm 模型

每个模型使用独立的工作目录。在仓库根目录运行，先将示例路径替换为本地图片目录、权重文件和工作目录。导出依赖及 SDK 设置见[分类模型转换指南](../../../../utils/tools/classification_conversion/README.md)。

**导出与 X5 编译**　准备 200 张图片。Pillow 用双三次插值将短边缩放到 256 像素，再居中裁剪为 224×224。X5 使用未经归一化的 RGB float32 NCHW 二进制数据，由 Mapper 融合权重对应的归一化参数。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model repvgg_a0.rvgg_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/repvgg/conversion/recipes/timm-a0-rvgg-in1k_x5.yaml /path/to/run/compile.yaml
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
cp samples/vision/repvgg/conversion/recipes/timm_a0_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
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
python3 samples/vision/repvgg/runtime/python/main.py --target x5 \
  --asset-id x5:repvgg:RepVGG_A0_224x224_nv12.bin \
  --model-path samples/vision/repvgg/conversion/RepVGG-A0_224x224_nv12/RepVGG-A0_224x224_nv12.bin \
  --test-img samples/vision/repvgg/test_data/gooze.JPEG
```

选择与模型匹配的目标和完整引用。使用编译模型前，将其输出和数据集精度与浮点模型比较。

<a id="artifacts"></a>
## 产物

编译输出路径见上表，各变体的部署文件名与目标见[模型准备](../model/README_cn.md#artifacts)。将对应变体的编译结果复制到样例的 `model/` 目录。

各板卡 `timm-` 规格的部署文件名见[模型清单](../model/README_cn.md#artifacts)。

<a id="known-gaps"></a>
## 补充准备

- 加载匹配的 RepVGG 训练权重，以 `deploy=False` 创建所选模型，并在 ONNX 导出前运行 `repvgg_model_convert`。
- 将模型图导出至所选 YAML 路径，输入 RGB/NCHW 1×3×224×224、输出 ImageNet-1k；编译前检查输入名称与形状。
- 按 mean `123.675/116.28/103.53` 和 scale `0.01712475/0.017507/0.01742919` 准备 `./calibration_data_rgb_f32` float32 RGB 数据。
- 各 YAML 使用变体专属目录；部署文件按 Manifest 文件名保存。
