[English](README.md) | 简体中文

# HGNetV2 转换

<a id="source-model"></a>
## 源模型

五个导出脚本加载 `timm` 的 PP-HGNetV2 预训练权重
（`hgnetv2_b0.ssld_stage2_ft_in1k` … `hgnetv2_b4.ssld_stage2_ft_in1k`）。

脚本标注 torch 1.13 与 OE Docker v1.2.8；脚本注释标注
`hb_mapper` 1.24.3、opset 11。这五个脚本未固定 timm 与权重版本。首次运行会从
Hugging Face 下载权重；推理本身不执行任何导出。

| 变体 | timm 模型 id | 输出 `.bin` |
| --- | --- | --- |
| b0 | `hgnetv2_b0.ssld_stage2_ft_in1k` | `hgnetv2_b0_224x224_nv12.bin` |
| b1 | `hgnetv2_b1.ssld_stage2_ft_in1k` | `hgnetv2_b1_224x224_nv12.bin` |
| b2 | `hgnetv2_b2.ssld_stage2_ft_in1k` | `hgnetv2_b2_224x224_nv12.bin` |
| b3 | `hgnetv2_b3.ssld_stage2_ft_in1k` | `hgnetv2_b3_224x224_nv12.bin` |
| b4 | `hgnetv2_b4.ssld_stage2_ft_in1k` | `hgnetv2_b4_224x224_nv12.bin` |

### 固定版本的 timm 权重与配置

转换 `timm-` 规格时，请按 [timm 转换步骤](#timm-conversion)操作。从下表的指定版本下载 `model.safetensors`，对照 [converted.json](converted.json) 核对 SHA-256。其他 X5 规格使用本目录下的基础配置。

在下表 X5 规格名后加上 `-s-int16-o1-20261103`，即可得到 S 系列规格名。按板卡选择 YAML，ONNX、校准集、编译配置和产物摘要见 [S 系列转换记录](converted_targets_20261103.json)。

| X5 规格 | 权重版本 | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-b0-ssld-stage2-ft-in1k` | [9e0a904b210d](https://huggingface.co/timm/hgnetv2_b0.ssld_stage2_ft_in1k/blob/9e0a904b210d65e4fcd6582f8ca6e0921fac2650/README.md) | [YAML](recipes/timm-b0-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b0_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b0_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b0_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b1-ssld-stage2-ft-in1k` | [ec7014d7f1d0](https://huggingface.co/timm/hgnetv2_b1.ssld_stage2_ft_in1k/blob/ec7014d7f1d0dd1ea2bf3012bc51dc95c5919fd2/README.md) | [YAML](recipes/timm-b1-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b1_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b1_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b1_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b2-ssld-stage2-ft-in1k` | [7a3092bc8711](https://huggingface.co/timm/hgnetv2_b2.ssld_stage2_ft_in1k/blob/7a3092bc87118c7974bb9000b1eb6d9c560f8f75/README.md) | [YAML](recipes/timm-b2-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b2_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b2_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b2_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b3-ssld-stage2-ft-in1k` | [1aac877b3ea5](https://huggingface.co/timm/hgnetv2_b3.ssld_stage2_ft_in1k/blob/1aac877b3ea55ab0f06d57cad9889d1e601bd472/README.md) | [YAML](recipes/timm-b3-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b3_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b3_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b3_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b4-ssld-stage2-ft-in1k` | [3c808d9d9d98](https://huggingface.co/timm/hgnetv2_b4.ssld_stage2_ft_in1k/blob/3c808d9d9d9873ed5e37b00509ba2a4882e816e8/README.md) | [YAML](recipes/timm-b4-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b4_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b4_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b4_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## 目录结构

```text
conversion/
├── converted.json  # 固定权重与 X5 导出记录
├── converted_targets_20261103.json  # S 系列编译记录
├── recipes/  # 各板卡的 timm 配置
├── onnx_export/  # onnx_export 相关文件
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── hgnetv2_b0.yaml  # 配置
├── hgnetv2_b1.yaml  # 配置
├── hgnetv2_b2.yaml  # 配置
├── hgnetv2_b3.yaml  # 配置
└── hgnetv2_b4.yaml  # 配置
```

<a id="toolchain-targets"></a>
## 工具链与目标

以下导出、校准和编译示例使用 X5 基础配置。`timm-` 模型请参阅 [X5 和 S 系列转换步骤](#timm-conversion)。

模型转换在 x86 Linux 主机上执行（X5，march `bayes-e`），从不在板卡上
运行。请安装 RDK X5 OpenExplorer 工具链 **1.2.8**：

```bash
# 下载并加载离线 Docker 镜像
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker load -i docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
```

或前往地瓜开发者社区获取离线 Docker 镜像
（[topic 35229](https://forum.d-robotics.cc/t/topic/35229)）。启动容器时
挂载仓库以共享工作目录：

```bash
# 将 /path/to/rdk_model_zoo 替换为你的检出路径
docker run -it --rm \
  -v /path/to/rdk_model_zoo:/data \
  openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 /bin/bash
```

在容器内（或任意带 PyTorch ≥ 1.13 的 Python 3 环境）安装导出依赖：
`pip install timm`。网络受限时，在启动导出脚本前设置国内镜像：
`export HF_ENDPOINT=https://hf-mirror.com`。

| YAML | ONNX 路径（相对转换目录） | 输出路径 |
| --- | --- | --- |
| `hgnetv2_b0.yaml` | `./onnx_export/hgnetv2_b0.onnx` | `hgnetv2_b0_224x224_nv12/hgnetv2_b0_224x224_nv12.bin` |
| `hgnetv2_b1.yaml` | `./onnx_export/hgnetv2_b1.onnx` | `hgnetv2_b1_224x224_nv12/hgnetv2_b1_224x224_nv12.bin` |
| `hgnetv2_b2.yaml` | `./onnx_export/hgnetv2_b2.onnx` | `hgnetv2_b2_224x224_nv12/hgnetv2_b2_224x224_nv12.bin` |
| `hgnetv2_b3.yaml` | `./onnx_export/hgnetv2_b3.onnx` | `hgnetv2_b3_224x224_nv12/hgnetv2_b3_224x224_nv12.bin` |
| `hgnetv2_b4.yaml` | `./onnx_export/hgnetv2_b4.onnx` | `hgnetv2_b4_224x224_nv12/hgnetv2_b4_224x224_nv12.bin` |

<a id="export"></a>
## ONNX 导出

在 OE/PyTorch 环境内执行逐变体导出脚本。请在 `onnx_export/` 下运行，
产物路径才能与 YAML 匹配；其他变体将 `b0` 换为 `b1`/`b2`/`b3`/`b4`。
脚本使用输入名 `input`、输出名 `output`、形状 1×3×224×224、opset 11。

```bash
# 工作目录为仓库根目录
cd samples/vision/hgnetv2/conversion/onnx_export
python3 export_hgnetv2_b0_bpu.py
# 输出：本目录下的 hgnetv2_b0.onnx
```

<a id="calibration"></a>
## 校准

`hb_mapper` 需要 20–50 张代表性的 ImageNet 风格图片做 INT8 量化校准。

YAML 设置 `cal_data_dir: '../cal_data'`、`cal_data_type: float32`、
`preprocess_on: true`——加载器会按 YAML 归一化（训练输入 RGB/NCHW，
mean `123.675/116.28/103.53`，scale `0.01712475/0.017507/0.01742919`）
自行处理这些 JPEG。

在 `conversion/` 的同级目录中创建 `cal_data/`，放入校准图片。

```bash
# 工作目录为 samples/vision/hgnetv2/conversion
mkdir -p ../cal_data
# 拷贝 20–50 张 ImageNet val 风格的 JPEG 图片到该目录
```

<a id="compile"></a>
## 编译

在 OE 环境内、ONNX 图与校准数据就绪后执行：

```bash
# 工作目录为仓库根目录
cd samples/vision/hgnetv2/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./onnx_export/hgnetv2_b0.onnx
hb_mapper makertbin --model-type onnx --config hgnetv2_b0.yaml
```

YAML 保持 `compile_mode: latency` / `optimize_level: O3`。产物
`hgnetv2_b0_224x224_nv12.bin` 写入 `hgnetv2_b0_224x224_nv12/` 子目录；
把它拷贝或软链到 `../model/`，运行时即可直接使用：

```bash
# 工作目录为 samples/vision/hgnetv2/conversion
cp hgnetv2_b0_224x224_nv12/hgnetv2_b0_224x224_nv12.bin ../model/
```

输出文件名与已发布文件名一致。

编译其他已导出变体时，将 `VARIANT` 设为对应 YAML 的后缀：

```bash
export VARIANT=b0
hb_mapper makertbin --model-type onnx --config hgnetv2_${VARIANT}.yaml
```

<a id="timm-conversion"></a>
### 转换固定版本的 timm 模型

每个模型使用独立的工作目录。在仓库根目录运行，先将示例路径替换为本地图片目录、权重文件和工作目录。导出依赖及 SDK 设置见[分类模型转换指南](../../../../utils/tools/classification_conversion/README.md)。

**导出与 X5 编译**　准备 200 张图片。Pillow 用双三次插值将短边缩放到 256 像素，再居中裁剪为 224×224。X5 使用未经归一化的 RGB float32 NCHW 二进制数据，由 Mapper 融合权重对应的归一化参数。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model hgnetv2_b0.ssld_stage2_ft_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/hgnetv2/conversion/recipes/timm-b0-ssld-stage2-ft-in1k_x5.yaml /path/to/run/compile.yaml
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
cp samples/vision/hgnetv2/conversion/recipes/timm_b0_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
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

运行时协议为 224×224 packed NV12 输入、squeeze 后 1000 分数的单 F32
输出。重建模型可用对应模型引用加外部路径选择。发布制品的功能检查：

```bash
# cwd：仓库根目录（X5 板卡）
bash samples/vision/hgnetv2/model/download.sh x5 b0
python3 samples/vision/hgnetv2/runtime/python/main.py --target x5 --variant b0
```

<a id="artifacts"></a>
## 产物

发布制品及落地路径见[模型准备](../model/README_cn.md#artifacts)。

各板卡 `timm-` 规格的部署文件名见[模型清单](../model/README_cn.md#artifacts)。

<a id="known-gaps"></a>
## 补充准备

- 导出脚本运行时会获取 `hgnetv2_b*.ssld_stage2_ft_in1k`。
- 构建时记录 timm 版本与权重哈希。
- 准备 20–50 张 ImageNet 风格 JPEG 作为校准数据，再按上文逐制品 YAML 和编译命令操作。
- 保持各已发布输出文件名、目标与配置一一对应。
