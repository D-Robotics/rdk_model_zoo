[English](README.md) | 简体中文

# RepGhost 转换

<a id="source-model"></a>
## 源模型

基础配置使用 PyTorch/timm 的 RepGhost 权重。请记录 timm、PyTorch 版本及权重修订和摘要。按下面的 ONNX 示例导出匹配权重，编译前核对所选 YAML。

### 固定版本的 timm 权重与配置

转换 `timm-` 规格时，请按 [timm 转换步骤](#timm-conversion)操作。从下表的指定版本下载 `model.safetensors`，对照 [converted.json](converted.json) 核对 SHA-256。其他 X5 规格使用本目录下的基础配置。

在下表 X5 规格名后加上 `-s-int16-o1-20261103`，即可得到 S 系列规格名。按板卡选择 YAML，ONNX、校准集、编译配置和产物摘要见 [S 系列转换记录](converted_targets_20261103.json)。

| X5 规格 | 权重版本 | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-100-in1k` | [3c79eee5f138](https://huggingface.co/timm/repghostnet_100.in1k/blob/3c79eee5f138318c2cb58957105b91bb50259b29/README.md) | [YAML](recipes/timm-100-in1k_x5.yaml) | [YAML](recipes/timm_100_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_100_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_100_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-111-in1k` | [03ffb284f8ea](https://huggingface.co/timm/repghostnet_111.in1k/blob/03ffb284f8ea7ae1c41a1c2617d4dab98d7cd9f4/README.md) | [YAML](recipes/timm-111-in1k_x5.yaml) | [YAML](recipes/timm_111_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_111_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_111_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-130-in1k` | [efb0a7881fad](https://huggingface.co/timm/repghostnet_130.in1k/blob/efb0a7881fada70cec140ce2810f9c0a7d416704/README.md) | [YAML](recipes/timm-130-in1k_x5.yaml) | [YAML](recipes/timm_130_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_130_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_130_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-150-in1k` | [577d935410a6](https://huggingface.co/timm/repghostnet_150.in1k/blob/577d935410a68c6efc6a0fee9f11f88f942ac690/README.md) | [YAML](recipes/timm-150-in1k_x5.yaml) | [YAML](recipes/timm_150_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_150_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_150_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-200-in1k` | [0c520f5e8de7](https://huggingface.co/timm/repghostnet_200.in1k/blob/0c520f5e8de77f9bfedc23f2104c344b1d685530/README.md) | [YAML](recipes/timm-200-in1k_x5.yaml) | [YAML](recipes/timm_200_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_200_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_200_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── converted.json  # 固定权重与 X5 导出记录
├── converted_targets_20261103.json  # S 系列编译记录
├── recipes/  # 各板卡的 timm 配置
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── RepGhost_100.yaml  # 配置
├── RepGhost_111.yaml  # 配置
├── RepGhost_130.yaml  # 配置
├── RepGhost_150.yaml  # 配置
└── RepGhost_200.yaml  # 配置
```

<a id="toolchain-targets"></a>
## 工具链与目标

以下导出、校准和编译示例使用 X5 基础配置。`timm-` 模型请参阅 [X5 和 S 系列转换步骤](#timm-conversion)。

五份 YAML 均面向 X5，使用 `march: bayes-e`。构建时记录使用的 OE 版本。

| 规格 | 配置 | ONNX 输入 | 发布文件名 |
| --- | --- | --- | --- |
| `100` | `RepGhost_100.yaml` | `./repghostnet_100.onnx` | `RepGhost_100_224x224_nv12.bin` |
| `111` | `RepGhost_111.yaml` | `./repghostnet_111.onnx` | `RepGhost_111_224x224_nv12.bin` |
| `130` | `RepGhost_130.yaml` | `./repghostnet_130.onnx` | `RepGhost_130_224x224_nv12.bin` |
| `150` | `RepGhost_150.yaml` | `./repghostnet_150.onnx` | `RepGhost_150_224x224_nv12.bin` |
| `200` | `RepGhost_200.yaml` | `./repghostnet_200.onnx` | `RepGhost_200_224x224_nv12.bin` |

[下载 OE Docker 环境](https://forum.d-robotics.cc/t/topic/35229)

<a id="export"></a>
## ONNX 导出

需准备匹配变体的 RGB NCHW ONNX（名义输入 1×3×224×224），先核对真实输入输出。YAML 的 `input_shape` 和 `input_name` 为空，实际从图读取，并未强制限定 224。按表格把图放在对应 YAML 旁。

### ONNX 导出示例

在 x86 导出环境中运行以下示例。需要 PyTorch；使用简化步骤时还需安装 `onnxsim`。导出文件名与所选 YAML 的 `onnx_model` 必须对应。

在 PyTorch 环境中安装导出依赖。

```shell
pip install timm onnx
```

RepGhost 使用 `timm.models.repghost` 导出。如需与 MobileOne 对比，可另行下载其源码。

```shell
git clone https://github.com/apple/ml-mobileone.git
```

下面以 `repghostnet_100` 为例，其余四个模型的步骤相同。

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.repghost import repghostnet_100, repghostnet_111, repghostnet_130, repghostnet_150, repghostnet_200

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
    model = create_model('repghostnet_100', pretrained=True)
    model.eval()

    # 打印模型结构

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "repghostnet_100.onnx"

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
        simplified_onnx_file_path = "repghostnet_100.onnx"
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

各配置读取 `./calibration_data_rgb_f32`，数据类型为 float32，校准算法为 default，训练输入为 RGB/NCHW，运行输入为 NV12。mean 为 123.675/116.28/103.53，scale 为 0.01712475/0.017507/0.01742919。需自行选择校准图片并生成符合图和 YAML 归一化要求的 RGB 浮点数据；本目录未提供校准预处理脚本或数据。

<a id="compile"></a>
## 编译

在 OE 环境内、补齐 ONNX 与 RGB float32 校准数据后执行（从仓库根目录开始）。以 100 为例：

```bash
cd samples/vision/repghost/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./repghostnet_100.onnx
hb_mapper makertbin --model-type onnx --config RepGhost_100.yaml
```

所有配置的 working_dir 为 `RepGhost_224x224_nv12`，输出前缀也为 `RepGhost_224x224_nv12`，均不含变体。预期 bin 为 `RepGhost_224x224_nv12/RepGhost_224x224_nv12.bin`。

各变体必须隔离工作目录或在下一次构建前保留输出。编译选项为 latency/O3 并启用 dump_calibration_data，不能让多个变体并发写同一目录。

<a id="timm-conversion"></a>
### 转换固定版本的 timm 模型

每个模型使用独立的工作目录。在仓库根目录运行，先将示例路径替换为本地图片目录、权重文件和工作目录。导出依赖及 SDK 设置见[分类模型转换指南](../../../../utils/tools/classification_conversion/README.md)。

**导出与 X5 编译**　准备 200 张图片。Pillow 用双三次插值将短边缩放到 256 像素，再居中裁剪为 224×224。X5 使用未经归一化的 RGB float32 NCHW 二进制数据，由 Mapper 融合权重对应的归一化参数。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model repghostnet_100.in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/repghost/conversion/recipes/timm-100-in1k_x5.yaml /path/to/run/compile.yaml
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
cp samples/vision/repghost/conversion/recipes/timm_100_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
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

先核对 224 几何、packed NV12、squeeze 后 (1000,) 的单 F32 输出及分数语义，随后可用准确引用与独立路径运行重建 100 制品：

```bash
# 在 X5 的仓库根目录执行
python3 samples/vision/repghost/runtime/python/main.py --target x5 \
  --asset-id x5:repghost:RepGhost_100_224x224_nv12.bin \
  --model-path samples/vision/repghost/conversion/RepGhost_224x224_nv12/RepGhost_224x224_nv12.bin \
  --test-img samples/vision/repghost/test_data/ibex.JPEG
```

选择与模型匹配的目标和引用，再将其输出和数据集精度与浮点模型比较。

<a id="artifacts"></a>
## 产物

各变体的部署文件名见上表，下载目录为 `samples/vision/repghost/model/`。编译结果使用相同基名；为各变体使用独立工作目录，并按对应的部署文件名保存。

各板卡 `timm-` 规格的部署文件名见[模型清单](../model/README_cn.md#artifacts)。

<a id="known-gaps"></a>
## 补充准备

- 每个变体选择对应的 PyTorch/timm 权重并记录其修订与摘要。
- 在对应 YAML 旁导出 RGB/NCHW 模型图；由于 `input_shape` 和 `input_name` 为空，应检查实际输入输出元数据。
- 按 float32 RGB、`cal_data_type: float32`、`calibration: default`、mean `123.675/116.28/103.53` 与 scale `0.01712475/0.017507/0.01742919` 准备 `./calibration_data_rgb_f32`。
- 每份 YAML 都写入 `RepGhost_224x224_nv12/RepGhost_224x224_nv12.bin`，各变体应使用独立工作区构建。
