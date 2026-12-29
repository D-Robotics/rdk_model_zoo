[English](README.md) | 简体中文

# FasterNet 转换

本目录的 X5 基础配置包括四份参考 PTQ YAML
（`FasterNet_{S,T0,T1,T2}_config.yaml`）。编译前按 YAML 路径准备 ONNX 图与校准数据，详细步骤见
[补充准备](#known-gaps)。

四份 YAML 共用输出前缀 `FasterNet_224x224_nv12`，而 `working_dir`
互不一致（S 用 `model_output`，T0 加 `_mix` 后缀，T1/T2 用裸前缀）；
各变体在独立目录构建。

<a id="source-model"></a>
## 源模型

FasterNet S/T0/T1/T2（论文 [Run, Don't Walk: Chasing Higher FLOPS for
Faster Neural Networks](https://arxiv.org/abs/2303.03667)）。各 YAML 要求
`./fasternet_{s,t0,t1,t2}.onnx`；导出时使用匹配的模型权重，并将图保存至对应 YAML 路径。

### 固定版本的 timm 权重与配置

转换 `timm-` 规格时，请按 [timm 转换步骤](#timm-conversion)操作。从下表的指定版本下载 `model.safetensors`，对照 [converted.json](converted.json) 核对 SHA-256。其他 X5 规格使用本目录下的基础配置。

在下表 X5 规格名后加上 `-s-int16-o1-20261103`，即可得到 S 系列规格名。按板卡选择 YAML，ONNX、校准集、编译配置和产物摘要见 [S 系列转换记录](converted_targets_20261103.json)。

| X5 规格 | 权重版本 | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-t0-in1k` | [a8c465730c78](https://huggingface.co/timm/fasternet_t0.in1k/blob/a8c465730c7896ba51d860a6e384fad94e7cfb44/README.md) | [YAML](recipes/timm-t0-in1k_x5.yaml) | [YAML](recipes/timm_t0_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t0_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t0_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-t1-in1k` | [2c27a878042e](https://huggingface.co/timm/fasternet_t1.in1k/blob/2c27a878042ecd9de0c2f045fbf8169704f9aae6/README.md) | [YAML](recipes/timm-t1-in1k_x5.yaml) | [YAML](recipes/timm_t1_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t1_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t1_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-t2-in1k` | [945917af8387](https://huggingface.co/timm/fasternet_t2.in1k/blob/945917af83878941c27f52a011f4340824fc4f41/README.md) | [YAML](recipes/timm-t2-in1k_x5.yaml) | [YAML](recipes/timm_t2_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t2_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t2_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s-in1k` | [8c427163d414](https://huggingface.co/timm/fasternet_s.in1k/blob/8c427163d414879c948337c43795c7fd60aec2c4/README.md) | [YAML](recipes/timm-s-in1k_x5.yaml) | [YAML](recipes/timm_s_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── converted.json  # 固定权重与 X5 导出记录
├── converted_targets_20261103.json  # S 系列编译记录
├── recipes/  # 各板卡的 timm 配置
├── FasterNet_S_config.yaml  # 配置
├── FasterNet_T0_config.yaml  # 配置
├── FasterNet_T1_config.yaml  # 配置
├── FasterNet_T2_config.yaml  # 配置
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

目录不含导出脚本。原始 FasterNet 流程使用官方源码导出 ONNX：

1. 从参考仓库获取官方 FasterNet 源码与预训练权重。
2. 创建目标 FasterNet 模型，如 `fasternet_t0`、`fasternet_t1`、
   `fasternet_t2`、`fasternet_s`。

3. 用 `1x3x224x224` 虚拟输入，通过 `torch.onnx.export` 导出模型。
4. 用 `onnxsim.simplify` 化简 ONNX 模型。
5. 在 OE 环境中编译化简后的 ONNX 模型（见"编译"）。

重新生成 ONNX 输入需按上述流程执行；
产物须命名为 `fasternet_<variant>.onnx`（小写，与 YAML 一致）并放在
本目录（或调整 YAML 的 `onnx_model`）。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

在 PyTorch 环境中安装导出依赖。

```shell
pip install timm onnx
```

下载上游模型源码。

```shell
git clone https://github.com/JierunChen/FasterNet.git
```

模型转换以 fasternet_t2 为例，其余三个模型同理：

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify

from models.fasternet import *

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
    model_path = "fasternet_t2-epoch.289-val_acc1.78.8860.pth"
    model = fasternet_t2()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # print(model)

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "fasternet_t2.onnx"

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
        simplified_onnx_file_path = "fasternet_t2.onnx"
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

在 OE 环境内、两个输入就绪后（以 S 为例；其余变体换用各自配置）：

```bash
# 工作目录为本转换目录
# 输入：./fasternet_s.onnx + ./calibration_data_rgb_f32
# 输出：working_dir 'model_output'（S）/ 'FasterNet_224x224_nv12_mix'（T0）
#       / 'FasterNet_224x224_nv12'（T1/T2），产出
#       FasterNet_224x224_nv12.bin——需重命名，见补充准备
hb_mapper checker --config FasterNet_S_config.yaml
hb_mapper makertbin --config FasterNet_S_config.yaml
```

四份 YAML 均设 `compile_mode: 'latency'` / `optimize_level: 'O3'`。仅
T0 配置通过 `node_info` 将节点以 int16 I/O 部署到 BPU（2 处 partial-conv
相关摆放）；S/T1/T2 无摆放。均不带 `debug_mode` 与
`set_all_nodes_int16`。

<a id="timm-conversion"></a>
### 转换固定版本的 timm 模型

每个模型使用独立的工作目录。在仓库根目录运行，先将示例路径替换为本地图片目录、权重文件和工作目录。导出依赖及 SDK 设置见[分类模型转换指南](../../../../utils/tools/classification_conversion/README.md)。

**导出与 X5 编译**　准备 200 张图片。Pillow 用双三次插值将短边缩放到 256 像素，再居中裁剪为 224×224。X5 使用未经归一化的 RGB float32 NCHW 二进制数据，由 Mapper 融合权重对应的归一化参数。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model fasternet_t0.in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/fasternet/conversion/recipes/timm-t0-in1k_x5.yaml /path/to/run/compile.yaml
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
cp samples/vision/fasternet/conversion/recipes/timm_t0_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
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
python3 samples/vision/fasternet/runtime/python/main.py --target x5 \
  --asset-id x5:fasternet:FasterNet_S_224x224_nv12.bin \
  --model-path samples/vision/fasternet/conversion/model_output/FasterNet_224x224_nv12.bin
```

<a id="artifacts"></a>
## 配方文件

下表列出 X5 基础配置的 SHA-256，可用于核对本地副本。

| 文件 | SHA-256 |
| --- | --- |
| `FasterNet_S_config.yaml` | `f0455d5ec5b1c2b4d63f5c153b14060a1b3c17d9b02f3fbfab848239a040e867` |
| `FasterNet_T0_config.yaml` | `c62dd1daedf245e826dcea215ac7adec4dddc5b654b3092c6c44be67d93b371a` |
| `FasterNet_T1_config.yaml` | `e4a123c23edeb38e6835215ea814a1997082bcc0889ea96dfd93fe8b703a0f7a` |
| `FasterNet_T2_config.yaml` | `ad65f79a6e74191d17da60b727416f9c824e8597cfa4fc4d0112597aae1dd944` |

各板卡 `timm-` 规格的部署文件名见[模型清单](../model/README_cn.md#artifacts)。

<a id="known-gaps"></a>
## 补充准备

- 为所选 `fasternet_<variant>.onnx` 准备对应模型图，并在 `./calibration_data_rgb_f32` 准备 RGB float32 校准数据，使用 YAML 的 224x224 输入与归一化值。
- 四份 YAML 共用 `output_model_file_prefix: 'FasterNet_224x224_nv12'`；`working_dir` 分别为 S 的 `model_output`、T0 的 `FasterNet_224x224_nv12_mix`、T1/T2 的 `FasterNet_224x224_nv12`。
- 各变体在独立目录构建，并以对应 Manifest 文件名保存产物。
- 使用匹配 YAML 运行上文 OE 命令。
