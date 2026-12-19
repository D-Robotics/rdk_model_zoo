[English](README.md) | 简体中文

# 模型转换 — CLIP

<a id="source-model"></a>
## 源模型

发布制品对由 X5 BPU 图像编码器（`img_encoder.bin`）和 CPU ONNX 文本编码器（`text_encoder.onnx`）组成。未随附上游权重文件版本、导出脚本、转换 YAML 或校准数据集；原始 CLIP BPE 词表和模型协议保持不变。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

重新生成图像 `.bin` 需要 OpenExplorer Docker 或对应的 OE 包编译环境。没有记录编译器版本、`march` 配置、文本 ONNX 导出版本或按目标板卡的 YAML。发布目标只有 X5。

| Target | march | OE 版本 | 配置 |
| --- | --- | --- | --- |
| x5 | 未记录 | 未记录 | 未随附 YAML；使用 OpenExplorer/OE 包环境 |

地瓜开发者社区有离线镜像讨论：<https://forum.d-robotics.cc/t/topic/35229>。

<a id="export"></a>
## 导出（ONNX）

没有提供导出命令或源权重文件。文本编码器保持发布的 ONNX 制品，图像编码器保持发布的 `.bin`。已知部署契约为：

| Encoder | 输入 | 输出 |
| --- | --- | --- |
| Image BPU | float32 RGB NCHW `(1,3,224,224)` | float32 `(1,512)` |
| Text CPU ONNX | int32 token `(N,77)` | float32 `(N,512)` |

<a id="calibration"></a>
## 校准

没有随附校准数据集、样本数、量化配置或校准脚本。因此无法从本目录复现校准。

<a id="compile"></a>
## 编译

没有发布两个编码器的转换 YAML 或编译命令。模型下载器只准备已发布的制品，不负责编译。

<a id="validation"></a>
## 转换后验证

验证路径通过 `runtime/python/main.py` 运行发布制品对，计算 prompt cosine 分数，并单独写出可视化；命令见 [Python runtime](../runtime/python/README_cn.md)。

<a id="artifacts"></a>
## 产物

| 产物 | Target | 落盘路径 |
| --- | --- | --- |
| `img_encoder.bin` | x5 图像 BPU | `samples/vision/clip/model/` |
| `text_encoder.onnx` | x5 文本 CPU ONNX | `samples/vision/clip/model/` |

<a id="known-gaps"></a>
## 补充准备

- 没有源权重文件、图像 ONNX 导出脚本、文本 ONNX 导出脚本、转换 YAML、编译器/版本矩阵或校准数据集。
- 可依据清单准备已发布 `.bin`、`.onnx`，但无法从本示例复现转换过程。
- active 清单中两个制品的 SHA-256 均为 `sha256: null (unknown)`。

## 许可

转换文档遵循仓库 [LICENSE](../../../../LICENSE) 的 Apache-2.0。发布制品沿用其发布来源。

## 独立 ViT-B/32 导出流程

[上游声明](UPSTREAM_NOTICE.md) 固定官方源码 commit、完整 checkpoint SHA-256、
BPE 字典和 MIT 许可。旧 X5 默认模型保留原身份。

```bash
# 仓库根目录；使用现有 Torch 2.8.0、ONNX 1.17.0、ORT 1.19.2 导出环境。
python3 samples/vision/clip/conversion/export_pair.py \
  --source-dir /path/to/CLIP-d05afc436d78f1c48dc0dbf8e5980a9d471f35f6 \
  --checkpoint /path/to/ViT-B-32.pt --images /path/to/frozen/images \
  --opset 17 --output /path/to/new-run/export
```

严格加载权重，保留图像塔、文本塔和学习到的投影；三个真实图片及 seed-0 输入的
上游模型、原生 wrapper、两张 ONNX 和余弦匹配均需通过原阈值对照。原生 BPE token
也与官方实现逐项一致。图像输入为 RGB/NCHW float32 [0,1]，图内仅做一次官方
mean/std；生成 200 张真实图片的独立 `.npy` 校准张量，随机输入仅用于数值验证。
文本 ONNX 使用动态 int32 [prompts,77] 输入和 float32 [prompts,512] 输出，在 CPU 运行。

S SDK 仅编译图像编码器。登记前逐目标读取完整 HBM ABI、NodeInfo 和原始 OE；
模型包同时包含 BPU 图像模型、CPU 文本 ONNX、BPE/分词文件、许可、原始串联报告和
各自的 BPU 转换报告或 CPU 主机报告。原生 `--variant` 在任一 Runtime 加载前校验
两份模型摘要。板端精度、速度和完整流水线延迟尚未实测。

<!-- converted-all-20261103 -->

## 本轮 S 系列转换规格（2026-11-03）

每个目标使用自己的 PTQ、BC、完整 NodeInfo 和最终 OE。内部 INT16 配置不能替代实际公共 dtype；本轮按已读取的 float32 输出绑定。具体配方及 SHA 见 [converted_targets_20261103.json](converted_targets_20261103.json)。

- `s100 / vit-b32-native-int16-o1-20261103 / image`: [vit_b32_native_int16_o1_20261103_s100_image.yaml](recipes/vit_b32_native_int16_o1_20261103_s100_image.yaml)
- `s100 / vit-b32-native-int16-o1-20261103 / text`: [clip_vitb32_text_runtime_20261103.json](recipes/clip_vitb32_text_runtime_20261103.json)
- `s100p / vit-b32-native-int16-o1-20261103 / image`: [vit_b32_native_int16_o1_20261103_s100p_image.yaml](recipes/vit_b32_native_int16_o1_20261103_s100p_image.yaml)
- `s100p / vit-b32-native-int16-o1-20261103 / text`: [clip_vitb32_text_runtime_20261103.json](recipes/clip_vitb32_text_runtime_20261103.json)
- `s600 / vit-b32-native-int16-o1-20261103 / image`: [vit_b32_native_int16_o1_20261103_s600_image.yaml](recipes/vit_b32_native_int16_o1_20261103_s600_image.yaml)
- `s600 / vit-b32-native-int16-o1-20261103 / text`: [clip_vitb32_text_runtime_20261103.json](recipes/clip_vitb32_text_runtime_20261103.json)

原始浮点门禁的阈值、真实输入和 checkpoint 绑定保持不变。编译估算及首条校准输入的 NodeInfo 诊断不作为数据集精度或板端性能。

### DataComp B/32

下载 [Ultralytics DataComp 权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/clip_b32_datacomp.ts)，指定新目录。安装 PyTorch、ONNX、ONNX Runtime、NumPy、OpenCV 和分词依赖后，在仓库根目录运行

```bash
python -m samples.vision.clip.conversion.export_datacomp \
  --source clip_b32_datacomp.ts --test-image samples/vision/clip/test_data/dog.jpg \
  --opset 17 --output datacomp-s
```

X5 的图像编码器使用 opset 11。图像图已包含源模型的 RGB 归一化，输入为 [0,1] 范围的 RGB NCHW 张量，512 维输出在 CPU 上进行 L2 归一化。文本编码器使用 opset 17，在 CPU 上每次处理一行 77 个 int32 词元。导出检查将 TorchScript 权重转为 float32，在真实图、固定随机图和四条提示词上与 ONNX 对照。请将 verification.json 与两张图一起保存，原有 OpenAI 模型仍独立管理。

使用 `python -m samples.vision.clip.conversion.calibrate_datacomp --training ADEChallengeData2016/images/training --validation val2017 --output calibration/image` 固定随机种子 42，选取 200 张不同训练图，并排除与验证集重复的文件。试验配置 `recipes/datacomp_b32_*.yaml` 读取编译工作目录下的 `export/image.onnx` 和 `calibration/image`。板端验证结果另行记录。

### X5 浮点输入校准

先用 [X5 转换命令](README.md#float-feature-calibration-on-x5) 将 NCHW 数组写成无文件头的 float32 数据。X5 校准目录只挂载输出的二进制文件，摘要清单放在目录外。S100、S100P、S600 继续使用原始 NumPy 文件。

### MobileCLIP 编码器

使用 `mobileclip_sources.json` 固定的 Ultralytics TorchScript 权重。配对模型包括 `mobileclip2_s4`（256 像素、双线性）和 `mobileclip2_l14`（224 像素、双三次）。两者均按短边缩放、中心裁剪，使用 OpenAI RGB 归一化和 768 维特征。参考 [OpenCLIP 预训练模型配置](https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/pretrained.py)。`mobileclip_blt.ts` 和 `mobileclip2_b.ts` 的 forward 接收文本，输出 512 维特征，不能使用 S4 或 L14 的文本库。

S4 和 L14 图像编码器导出到 opset 11 时，通过矩阵乘法与末轴 Softmax 实现缩放点积注意力。仅支持无掩码、默认缩放且 dropout 为零的推理。导出器在保存计算图前，使用输入图片及其水平翻转版本，逐项对照 ONNX 与 TorchScript 的归一化特征向量。

在仓库根目录运行。X5 图像编码器导出使用 opset 11，S 系列使用 17，CPU 文本编码器使用 17。校准、评测和 C++ 检索必须使用同一配置。

```bash
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip2_s4_image.ts --image test.jpg --output s4-image --opset 17
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip2_s4_text.ts --output s4-text
python3 -m samples.vision.clip.conversion.calibrate_datacomp --training train --validation val2017 --output calibration/image --profile mobileclip2_s4
python3 -m samples.vision.clip.evaluator.retrieval --annotation captions_val2017.json --images val2017 --image-model s4-image/image.onnx --text-model s4-text/text.onnx --profile mobileclip2_s4 --output s4-eval
clip_rank --profile mobileclip2_s4 model.hbm test.jpg texts.f32
```

使用 recipes 中对应的配置文件。文本库按描述 ID 排序，包含 25,014 个单位向量，采用小端 float32。C++ 计时包括图像编码和预计算文本库的前十名检索，不含文本编码。

### MobileCLIP-BLT

该文件的追踪入口只接受文本。重建图像编码器时，将 [Apple 源码](https://github.com/apple/ml-mobileclip/tree/48faa0fea4b08d74188b3841771aca6ff2c92852) 加入 PYTHONPATH，使用 timm 1.0.15 和 open-clip-torch 2.32.0。导出器将完整参数严格加载到 mobileclip_b，并用四条文本对照追踪入口。请单独生成 512 维文本库。mobileclip_blt 使用 OpenCV 双线性短边缩放、224 × 224 中心裁剪及 [0, 1] RGB 输入。X5 图像图使用 opset 11。

```bash
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip_blt.ts --blt-image --image test.jpg --output blt-image --opset 17
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip_blt.ts --output blt-text
```

### MobileCLIP2-B

Ultralytics 的 `mobileclip2_b.ts` 提供文本入口。导出图像编码器时需要另行获取 [Apple 配套权重](https://huggingface.co/apple/MobileCLIP2-B/tree/c61288acd0f82f59f99bc4b8691ba1c2c100597a)，遵守其[许可](https://huggingface.co/apple/MobileCLIP2-B/blob/c61288acd0f82f59f99bc4b8691ba1c2c100597a/LICENSE)，使用上文 BLT 所列 Apple 源码和依赖。导出器校验两个文件的摘要，严格加载 Apple 权重，并用四条提示词对照归一化文本向量，再导出图像编码器。

校准、检索评测和 C++ 排序统一使用 `--profile mobileclip2_b`。图像按短边双线性缩放到 224 像素，中心裁剪 224 × 224，RGB 缩放到 [0, 1]。文本库单独生成，每条向量 512 维。X5 图像使用 opset 11，S 系列使用 17。四份 `recipes/mobileclip2_b_*.yaml` 用于转换，板端结果另行记录。

```bash
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip2_b.ts --mc2b-checkpoint mobileclip2_b.pt --image test.jpg --output mc2b-image --opset 17
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip2_b.ts --output mc2b-text
```
