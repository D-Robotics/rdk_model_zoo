[English](README.md) | 简体中文

# FastViT 转换

本目录提供四份参考 PTQ YAML
（`FastViT_{S12,SA12,T12,T8}_config.yaml`）。按变体准备 YAML 指定的
ONNX 图与 RGB float32 校准数据，再执行对应的 OE 编译命令。

各 YAML 的 `onnx_model` 指向本样例树之外的公共 model-zoo 路径，且四份配置
共用**无变体**输出前缀 `FastViT_224x224_nv12`（复现已发布基名需重命名）。
按配置路径准备各图，并为所选变体命名编译产物。

<a id="source-model"></a>
## 源模型

FastViT S12/SA12/T12/T8，模型来源见论文 [FastViT: A Fast Hybrid Vision Transformer using Structural Reparameterization](https://arxiv.org/abs/2303.14189)。

本目录提供 PTQ YAML；导出前需自行选择上游权重及版本，并将 ONNX 路径填入 YAML 的 `onnx_model`（见[补充准备](#known-gaps)）。

### 固定版本的 timm 权重与配置

转换 `timm-` 规格时，请按 [timm 转换步骤](#timm-conversion)操作。从下表的指定版本下载 `model.safetensors`，对照 [converted.json](converted.json) 核对 SHA-256。其他 X5 规格使用本目录下的基础配置。

在下表 X5 规格名后加上 `-s-int16-o1-20261103`，即可得到 S 系列规格名。按板卡选择 YAML，ONNX、校准集、编译配置和产物摘要见 [S 系列转换记录](converted_targets_20261103.json)。

| X5 规格 | 权重版本 | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-t8-apple-in1k` | [cbc6c66a2490](https://huggingface.co/timm/fastvit_t8.apple_in1k/blob/cbc6c66a249060c66b8236284c7c3998e900e944/README.md) | [YAML](recipes/timm-t8-apple-in1k_x5.yaml) | [YAML](recipes/timm_t8_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t8_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t8_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-t12-apple-in1k` | [7630f7ea7919](https://huggingface.co/timm/fastvit_t12.apple_in1k/blob/7630f7ea7919657fcfcf7f84808793b8c3b39e1d/README.md) | [YAML](recipes/timm-t12-apple-in1k_x5.yaml) | [YAML](recipes/timm_t12_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t12_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t12_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s12-apple-in1k` | [662e9e267777](https://huggingface.co/timm/fastvit_s12.apple_in1k/blob/662e9e2677774a03870672a03974c6a3cfe575ac/README.md) | [YAML](recipes/timm-s12-apple-in1k_x5.yaml) | [YAML](recipes/timm_s12_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s12_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s12_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-sa12-apple-in1k` | [4f87441b01b5](https://huggingface.co/timm/fastvit_sa12.apple_in1k/blob/4f87441b01b509bc759497692b7d342c2999923b/README.md) | [YAML](recipes/timm-sa12-apple-in1k_x5.yaml) | [YAML](recipes/timm_sa12_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_sa12_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_sa12_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── converted.json  # 固定权重与 X5 导出记录
├── converted_targets_20261103.json  # S 系列编译记录
├── recipes/  # 各板卡的 timm 配置
├── FastViT_S12_config.yaml  # 配置
├── FastViT_SA12_config.yaml  # 配置
├── FastViT_T12_config.yaml  # 配置
├── FastViT_T8_config.yaml  # 配置
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

以下导出、校准和编译示例使用 X5 基础配置。`timm-` 模型请参阅 [X5 和 S 系列转换步骤](#timm-conversion)。

模型转换在 x86 Linux 主机的 RDK X5 OpenExplorer Docker 内执行
（march `bayes-e`）。请准备含 `hb_mapper`、`hb_perf`、`hrt_model_exec` 的工具链；离线 Docker 镜像可从地瓜机器人开发者论坛（[topic 35229](https://forum.d-robotics.cc/t/topic/35229)）获取。

<a id="export"></a>
## 导出

按上游 FastViT 流程使用 `timm` 导出 ONNX：

1. 用 `timm.models.create_model` 创建目标 FastViT 模型，如
   `fastvit_t8`、`fastvit_t12`、`fastvit_s12`、`fastvit_sa12`。
2. 用 `torch.onnx.export` 导出模型。
3. 用 `onnxsim.simplify` 化简 ONNX 模型。
4. 在 OE 环境中编译化简后的 ONNX 模型（见"编译"）。

各配置要求 ONNX 输入位于
`../../../01_common/model_zoo/mapper/classification/FastViT/fastvit_<variant>.onnx`
——本仓库不携带该目录。重新生成输入时需恢复该布局或调整
`onnx_model`。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

在 PyTorch 环境中安装导出依赖。

```shell
pip install timm onnx
```

模型转换以 fastvit_t8 为例，其余三个模型同理：

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.fastvit import fastvit_s12, fastvit_sa12, fastvit_t8, fastvit_t12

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
    model = create_model('fastvit_t8', pretrained=True)
    model.eval()

    # 打印模型结构

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "fastvit_t8.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        opset_version=11,
        verbose=True,
        input_names=["data"],  # 输入名
        output_names=["output"],  # 输出名
    )

    # 简化 ONNX 模型
    model_simp, check = simplify(onnx_file_path)

    if check:
        print("Simplified model is valid.")
        simplified_onnx_file_path = "fastvit_t8.onnx"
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

四份 YAML 均要求 `./calibration_data_rgb_f32`
（float32 RGB `.npy`）并使用 `calibration_type: 'default'`。等价数据必须
遵循 YAML 数值（mean `123.675 116.28 103.53`，scale `0.01712475
0.017507 0.01742919`，224x224）。

<a id="compile"></a>
## 编译

在 OE 环境内、两个输入就绪后（以 S12 为例；其余变体换用各自配置）：

```bash
# 工作目录为本转换目录
# 输入：外部 01_common ONNX（见补充准备）+ ./calibration_data_rgb_f32
# 输出：working_dir 'FastViT_224x224_nv12_mix'，产出
#       FastViT_224x224_nv12.bin——需重命名，见补充准备
hb_mapper checker --config FastViT_S12_config.yaml
hb_mapper makertbin --config FastViT_S12_config.yaml
```

四份 YAML 均设 `compile_mode: 'latency'` / `optimize_level: 'O3'`，并通过
`node_info` 将重参数化注意力/MLP 节点以 int16 I/O 部署到 BPU
（S12/SA12/T12/T8 各 5/6/4/10 处）。均不带 `debug_mode` 与
`set_all_nodes_int16`。

<a id="timm-conversion"></a>
### 转换固定版本的 timm 模型

每个模型使用独立的工作目录。在仓库根目录运行，先将示例路径替换为本地图片目录、权重文件和工作目录。导出依赖及 SDK 设置见[分类模型转换指南](../../../../utils/tools/classification_conversion/README.md)。

**导出与 X5 编译**　准备 200 张图片。Pillow 用双三次插值将短边缩放到 256 像素，再居中裁剪为 224×224。X5 使用未经归一化的 RGB float32 NCHW 二进制数据，由 Mapper 融合权重对应的归一化参数。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model fastvit_t8.apple_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/fastvit/conversion/recipes/timm-t8-apple-in1k_x5.yaml /path/to/run/compile.yaml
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
cp samples/vision/fastvit/conversion/recipes/timm_t8_apple_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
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
## 验证

在 OE 中用 `hb_perf` 和 `hrt_model_exec` 检查 X5 模型，核对 NV12 打包前的 `1x3x224x224` 输入及 1,000 个 ImageNet 分类分数。在 X5 的仓库根目录运行 [Python 推理](../runtime/python/README_cn.md)。

```bash
python3 samples/vision/fastvit/runtime/python/main.py --target x5 \
  --asset-id x5:fastvit:FastViT_S12_224x224_nv12.bin \
  --model-path samples/vision/fastvit/conversion/FastViT_224x224_nv12_mix/FastViT_224x224_nv12.bin
```

<a id="artifacts"></a>
## 配方文件

下表列出 X5 基础配置的 SHA-256，可用于核对本地副本。

| 文件 | SHA-256 |
| --- | --- |
| `FastViT_S12_config.yaml` | `50c5b40ab3d801ad72eae45a6927dcce4074cf48af90d62d0b974236d46eb8d2` |
| `FastViT_SA12_config.yaml` | `612f9e668d2a30549c33d72595bc84846d05c2404960b31276f174b8c6ddc8fe` |
| `FastViT_T12_config.yaml` | `17b23a8dc23423e499d68d0f9ec3cacf5b2184148fdaa710f20a125c7509a5e2` |
| `FastViT_T8_config.yaml` | `79ab7b5478b3978af871feb81c90e70b87838fa65d5d922cc8d14becbf7d6a0f` |

各板卡 `timm-` 规格的部署文件名见[模型清单](../model/README_cn.md#artifacts)。

<a id="known-gaps"></a>
## 补充准备

- YAML 的 ONNX 输入引用 `../../../01_common/model_zoo/mapper/classification/FastViT/...`。
- 为所选 S12/SA12/T12/T8 变体在该路径准备对应 ONNX 图，或将 `onnx_model` 改为本地 ONNX 文件路径。
- 按 YAML 归一化准备 `./calibration_data_rgb_f32` RGB float32 校准数据。
- 四份 YAML 共用 `output_model_file_prefix: 'FastViT_224x224_nv12'`；各变体在独立工作目录构建，部署时使用对应 Manifest 文件名。
- 运行上文匹配的 checker/编译命令。
