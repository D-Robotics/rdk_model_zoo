[English](README.md) | 简体中文

# GoogLeNet 转换

<a id="source-model"></a>
## 源模型

推理时按模型指南准备已发布的 X5 部署 bin
（`googlenet_224x224_nv12.bin`）。重新构建时先准备匹配的 ONNX 图、
权重修订与 PTQ YAML。

S 系列使用 TorchVision 0.21.0 官方权重 `googlenet-1378be20.pth`。下载地址、源码版本、SHA-256 和 BSD-3-Clause 许可见[上游声明](UPSTREAM_NOTICE.md)。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── recipes/  # 各板卡的编译配置
├── converted_targets_20261103.json  # S 系列模型与校验值
├── export.py  # TorchVision 导出脚本
├── UPSTREAM_NOTICE.md  # 源码与权重来源
├── licenses/  # TorchVision 许可
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

在 x86 Linux 主机上使用 OpenExplorer Docker 或 OE 工具包编译 X5 模型。离线镜像见[地瓜机器人开发者论坛](https://forum.d-robotics.cc/t/topic/35229)。

准备 ONNX 图和 PTQ 配置后，使用 `hb_mapper checker` 和 `hb_mapper makertbin` 检查并编译模型。OE 工具包还提供 `hb_perf` 和 `hrt_model_exec`。

### S 系列编译配置

使用 S SDK 3.7.0（hb_compile 3.5.3、HMCT 2.6.5、HBDK 4.7.5）。按变体和板卡选择 YAML，权重、ONNX 图和校验值见[转换记录](converted_targets_20261103.json)。

| 变体 | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `torchvision-021-crop224-int16-o1-20261103` | [`nash-e`](recipes/torchvision_021_crop224_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/torchvision_021_crop224_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/torchvision_021_crop224_int16_o1_20261103_s600_model.yaml) |

<a id="export"></a>
## ONNX 导出

导出的 GoogLeNet ONNX 图需满足脚本的运行时输入输出要求：NV12 打包前的
RGB/NCHW 224×224 输入，以及 1000 类分数输出。

### 为 S 系列导出 TorchVision 模型

使用 Torch 2.6.0 CPU、TorchVision 0.21.0 和 ONNX Runtime 1.19.2。先用[公共校准工具](../../../../utils/tools/classification_conversion/README.md)准备 200 份裁剪后的 float32 RGB 原始数据，再从仓库根目录运行导出脚本。

```bash
# 仓库根目录；Torch 2.6.0 CPU / TorchVision 0.21.0 / ORT 1.19.2。
python3 samples/vision/googlenet/conversion/export.py \
  --checkpoint /path/to/googlenet-1378be20.pth \
  --calibration /path/to/frozen/raw-rgb-calibration --output /path/to/new-run/export
```

- 保留 `transform_input=True`，严格加载全部权重，再移除辅助分类头。
- 用 Pillow 双三次插值将短边缩放到 256，将中心偏移取整后裁剪至 224×224，再按 ImageNet 均值和标准差归一化。
- 用三张真实图片和随机种子为 0 的输入对照 PyTorch 与 ONNX Runtime。要求前五名排序一致，输出分数的容差为 `atol=1e-4`、`rtol=1e-3`。

<a id="calibration"></a>
## 校准

针对所选模型图和量化配方准备校准图像及预处理数值，再运行 PTQ。

### S 系列校准

在仓库根目录运行以下命令，使用同一批 200 张图片和导出记录中的归一化参数。按板卡设置 `--target`。S 系列校准使用归一化的 float32 `.npy` 张量，运行时 NV12 的均值和缩放系数仍保留在 YAML 中。

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/new-run/export/host-smoke.json \
  --output /path/to/run/calibration/normalized
```

<a id="compile"></a>
## 编译

准备符合运行时输入输出要求的 ONNX 图与 PTQ 配置（见
[补充准备](#known-gaps)），再使用上文 OE 编译命令。推理请使用
[model/README_cn.md](../model/README_cn.md) 的发布制品路线。

### 编译 S 系列模型

在构建目录中，将导出的模型放到 `./export/model.onnx`，校准张量放到 `./calibration/normalized/`。选择对应板卡的 YAML，按[分阶段编译说明](../../../../utils/tools/classification_conversion/README.md)执行。

每种架构分别执行 PTQ，保存对应的 BC 文件和完整 NodeInfo，再编译 HBM 并收集 OE 报告。在 `./compiled/model/` 中按 `output_model_file_prefix` 查找模型。配方采用 INT16 量化和 O1 优化，输出张量为 float32 `[1,1000]`。

<a id="validation"></a>
## 转换后验证

### X5

重建模型的运行时协议为：NV12 打包前 `1x3x224x224` 输入、
ImageNet-1k 分类 logits 输出（去除单维度后 1000 分数的单 F32 向量）。
重建模型可用对应模型引用加外部 `--model-path` 选择。发布制品的功能检查：

```bash
# 在 X5 上从仓库根目录运行
bash samples/vision/googlenet/model/download.sh x5 googlenet
python3 samples/vision/googlenet/runtime/python/main.py --target x5 --variant googlenet
```

### S 系列板卡

用 `hb_model_info` 查看 HBM，确认输入为 uint8 类型的 Y 和 UV 两个平面，输出为 1,000 个 float32 分数。按 [Python 运行说明](../runtime/python/README_cn.md#usage)检查模型选择。

<a id="artifacts"></a>
## 产物

发布制品及落地路径见[模型准备](../model/README_cn.md#artifacts)。

<a id="known-gaps"></a>
## 补充准备

推理时按 [model/download.sh](../model/README_cn.md) 准备已发布的 X5 模型。构建替代制品时，先准备符合[源模型](#source-model)运行时输入输出要求的 ONNX 图、匹配的校准数据与归一化配置，并为 X5 OE 工具链配置 PTQ YAML。编译后使用样例运行时运行该制品。
