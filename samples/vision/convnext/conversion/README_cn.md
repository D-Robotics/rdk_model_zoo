[English](README.md) | 简体中文

# ConvNeXt 模型转换

<a id="source-model"></a>
## 源模型与权重

`convnext_atto_d2_x5.yaml` 使用
[timm/convnext_atto.d2_in1k](https://huggingface.co/timm/convnext_atto.d2_in1k/tree/435c0a8d02d5b872e90c8cde36887465982cb399)
（Apache-2.0）构建 `atto-d2` 模型。

- 固定版本为 `435c0a8d02d5b872e90c8cde36887465982cb399`。
- 权重 SHA-256 为 `0f70bc49f1896c8c15af857d2d1d418abfaf097a62b4e29a35e6e65b752f5953`。

Atto/Femto/Pico/Nano 是 timm 对 [ConvNeXt](https://arxiv.org/abs/2201.03545)
架构扩展的小规格。

### 固定版本的 timm 权重

从下表链接的版本下载 `model.safetensors`。根据 [converted.json](converted.json) 核对模型名、权重和 YAML 配置。

| timm 模型 | 权重版本 | X5 配置 |
| --- | --- | --- |
| `convnext_femto.d1_in1k` | [`1e0c02df687c`](https://huggingface.co/timm/convnext_femto.d1_in1k/blob/1e0c02df687c47abf0819e1a4f858293e17e0c50/README.md) | [timm-femto-d1-in1k](recipes/timm-femto-d1-in1k_x5.yaml) |
| `convnext_pico.d1_in1k` | [`0d879cb0cfd9`](https://huggingface.co/timm/convnext_pico.d1_in1k/blob/0d879cb0cfd9b851a13f007d3ed170dd049f1476/README.md) | [timm-pico-d1-in1k](recipes/timm-pico-d1-in1k_x5.yaml) |
| `convnext_nano.d1h_in1k` | [`fe9cba6df2f1`](https://huggingface.co/timm/convnext_nano.d1h_in1k/blob/fe9cba6df2f17352639e23ca89e1aa6b37f51462/README.md) | [timm-nano-d1h-in1k](recipes/timm-nano-d1h-in1k_x5.yaml) |

<a id="directory"></a>
## 目录

```text
conversion/
├── export.py
├── prepare_calibration.py
├── convnext_atto_d2_x5.yaml
├── recipes/                         # 各目标独立 YAML
├── converted.json                   # 冻结的 X5 来源记录
└── converted_targets_20261103.json   # S 制品、配置与校验值
```

<a id="toolchain-targets"></a>
## 工具链与目标

在 x86 Linux 主机上使用 X5（`bayes-e`）镜像 `registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_20_x5_gpu:v1.2.8`。工具版本为 hb_mapper 1.24.3、hbdk 3.49.15 和 HBRT 3.15.55.0。

S 系列的 timm 配置使用 SDK 3.7.0、hb_compile 3.5.3、HMCT 2.6.5 和 HBDK 4.7.5。S100、S100P 和 S600 的 `march` 分别为 `nash-e`、`nash-m` 和 `nash-p`。

<a id="export"></a>
## 模型导出

`export.py` 严格加载本地 safetensors，不通过 `pretrained=True` 动态下载权重。
导出固定 1×3×224×224 RGB float32 ONNX（opset 11），简化并检查图，使用固定随机输入
在 ONNX Runtime CPU 与 PyTorch 间对照 logits。相邻 `.export.json` 记录输入、输出、
哈希及环境版本。

```bash
# 在仓库根目录执行，导出环境为 torch 2.8.0, timm 1.0.20,
# safetensors, onnx 1.17.0, onnxsim 0.4.36, onnxruntime 1.19.2.
python3 samples/vision/convnext/conversion/export.py --variant atto \
  --checkpoint /path/to/pinned/model.safetensors \
  --output /path/to/run/convnext_atto_d2_224x224.onnx
python3 samples/vision/convnext/conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 \
  --output /path/to/run/calibration_rgb_f32
cp samples/vision/convnext/conversion/convnext_atto_d2_x5.yaml /path/to/run/compile.yaml
# 在 X5 OE 容器中进入 /path/to/run，确保配置中的路径在容器内可用。
hb_mapper checker --model convnext_atto_d2_224x224.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
hb_model_info compiled/convnext_atto_d2_bayese_224x224_nv12.bin
hb_perf compiled/convnext_atto_d2_bayese_224x224_nv12.bin
```

### 导出指定版本的 timm 权重

每个权重版本使用独立的工作目录。准备 200 张 JPEG 或 PNG 图片，将示例路径替换为本地路径后，在仓库根目录运行[通用导出工具](../../../../utils/tools/classification_conversion/README.md)。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model convnext_femto.d1_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

导出工具检查重参数化结果，并用固定随机输入和一张校准图对比 PyTorch 与 ONNX Runtime 在 CPU 上的输出。请保留 `model.onnx` 和同目录的 `model.export.json`，供校准时使用。

<a id="calibration"></a>
## 校准与推理输入

`prepare_calibration.py` 按文件名排序读取图片。与 `atto-d2` 推理时相同，脚本用 Pillow 双三次插值将短边缩放至 256 像素，再居中裁剪至 224×224，裁剪偏移量四舍五入。

脚本用 `numpy.tofile` 写入原始 float32 RGB/NCHW 张量（`.rgb`），保留 0–255 的取值范围。Mapper 会融合 ImageNet 的 mean 和 scale，无需提前归一化。

校准清单记录图片和张量的哈希值、数量及生成脚本信息。请将图片和校准张量保存在本地。

推理输入为 BT.601 视频范围的 NV12 数据，与 OpenCV 的转换方式一致。输出为
1,000 类 float32 logits。采用 default PTQ、latency/O3 和独立前缀
`convnext_atto_d2_bayese_224x224_nv12`。生成的 BIN 对应原生 `atto-d2` 规格。

见[模型目录](../model/README_cn.md)和[推理说明](../runtime/python/README_cn.md)。

### 固定版本权重的校准

- X5 使用导出步骤生成的原始 RGB/NCHW float32 `.rgb` 文件。Mapper 会融合权重对应的归一化操作。
- S 系列量化使用按 ONNX 输入要求归一化的 `.npy` 张量。请使用同一权重的导出记录，并保留运行时 NV12 配置中的 mean 和 scale。

转换 S 系列 Atto D2 时，向上面的通用导出工具传入 `--model convnext_atto.d2_in1k`，生成包含归一化参数的导出记录。

在仓库根目录执行以下命令，单独准备 S100 的校准数据。使用 S100P 或 S600 时相应修改 `--target`。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/s-run/calibration/normalized
```

<a id="compile"></a>
## 编译

X5 的 Atto D2 模型使用[模型导出](#export)中的 Mapper 命令编译。

### X5 的 timm 配置

在仓库根目录复制 YAML，再进入 X5 OE 容器的 `/path/to/run` 目录运行 Mapper。

```bash
cp samples/vision/convnext/conversion/recipes/timm-femto-d1-in1k_x5.yaml /path/to/run/compile.yaml
# 在 X5 OE 容器中进入 /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S 系列 INT16 编译

按板卡和版本选择 YAML。每个目标分别执行训练后量化（PTQ），生成独立的 BC、NodeInfo 和 OE 报告。配置采用 INT16 激活和 O1 优化，模型输出为 float32 logits。

| S 系列版本 | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-femto-d1-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_femto_d1_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_femto_d1_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_femto_d1_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-nano-d1h-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_nano_d1h_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_nano_d1h_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_nano_d1h_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-pico-d1-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_pico_d1_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_pico_d1_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_pico_d1_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-atto-d2-s-int16-cpuptq-o1-20261104` | [YAML](recipes/timm_atto_d2_s_int16_cpuptq_o1_20261104_s100_model.yaml) | [YAML](recipes/timm_atto_d2_s_int16_cpuptq_o1_20261104_s100p_model.yaml) | [YAML](recipes/timm_atto_d2_s_int16_cpuptq_o1_20261104_s600_model.yaml) |

以 S100 的 `timm-femto-d1-in1k-s-int16-o1-20261103` 为例。在仓库根目录复制文件，再将工作目录挂载到 S 系列 SDK 容器内的相同路径，执行编译。

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/convnext/conversion/recipes/timm_femto_d1_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# 在 S 系列 SDK 容器中执行
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/convnext_femto_d1_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## 检查编译产物

为 Atto D2 准备 CPU 量化时，选用三张固定图片和一组固定随机输入，在 CPU 上对比源模型与 SDK 的全部浮点输出。容差设为 `atol=1e-4`、`rtol=1e-3`。

使用 `hb_perf` 和 `hrt_model_exec` 检查 X5 的 BIN，或用 `hb_model_info` 检查 HBM。固定版本的模型应接收 224×224 NV12 输入，输出 1,000 个 float32 分类分数。可结合 OE 报告和 NodeInfo 排查转换问题。

在目标板卡上，从仓库根目录运行 [Python 示例](../runtime/python/README_cn.md#usage)。将路径替换为 `atto-d2` 的编译产物，检查前 5 个类别及其分数。

```bash
python3 samples/vision/convnext/runtime/python/main.py --target x5 \
  --asset-id x5:convnext:convnext_atto_d2_bayese_224x224_nv12.bin \
  --model-path /path/to/convnext_atto_d2_bayese_224x224_nv12.bin
```

<a id="artifacts"></a>
## 产物

BIN 与 SHA256SUMS 放在 `rdk_model_zoo_web/rdk_x5/convnext/`；版本化附属材料放在
`rdk_model_zoo_web/assets/rdk_x5/convnext/<model-stem>/v1/`。

固定版本配置将 X5 文件写入 `compiled/*.bin`，S 系列文件写入 `compiled/model/*.hbm`。部署路径见[模型清单](../model/README_cn.md#artifacts)，配置摘要、校准图片数量和校验值见 [S 系列转换记录](converted_targets_20261103.json)。

Atto D2 在 CPU 上量化并编译后生成以下 HBM 文件。

| 板卡 | 模型版本 | 清单文件名 | SHA-256 | 字节数 |
| --- | --- | --- | --- | ---: |
| s100 | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `s100/convnext_atto_d2_nashe_224x224_nv12_float_int16_cpuptq_20261104_20261103_o1.hbm` | `f7eb82c0c0254226b1bde5b25eb5c8ad94e68ca29925d38ae07ffb977755cfc6` | 7766808 |
| s100p | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `s100p/convnext_atto_d2_nashm_224x224_nv12_float_int16_cpuptq_20261104_20261103_o1.hbm` | `24ee0ede15c7354b0a9f6379299e38d852eaf94e7679c24ff018c91b872759ea` | 7655960 |
| s600 | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `s600/convnext_atto_d2_nashp_224x224_nv12_float_int16_cpuptq_20261104_20261103_o1.hbm` | `d8a4c3663d916f951c9257e52ef0c42fe8355633182772b1fd972f1300f8f65d` | 9055384 |

<a id="known-gaps"></a>
## X5 参考配置

`ConvNeXt_atto.yaml`、`ConvNeXt_femto.yaml` 和 `ConvNeXt_nano.yaml` 来自 `rdk_x5@ac11571`。使用前请核对 ONNX 路径（atto → femto、femto → 外部 atto、nano → pico）。

三份配置的输出前缀均为 `ConvNeXt-deploy_224x224_nv12`。构建 Atto D2 时请改用 `convnext_atto_d2_x5.yaml`。
