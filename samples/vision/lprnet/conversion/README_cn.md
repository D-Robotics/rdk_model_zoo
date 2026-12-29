[English](README.md) | 简体中文

# LPRNet 转换

## X5 的 Sirius 模型与默认 PTQ 配方

X5 规格 `sirius-68class-bgr-defaultptq-o2-20261104` 与下文的 S 系列模型共用同一份 Sirius 训练权重和 68 类字符表。输入为按 `(pixel-127.5)/128` 归一化的 BGR 张量，输出保留完整的 `[1,68,18,1]` 分数。

X5 默认使用 `lpr.bin`。如需选择 Sirius 模型，请指定 `--asset-id x5:lprnet:lprnet_sirius_68class_24x94_bgr_featuremap_defaultptq_o2_20261104_bayese.bin`。

```bash
# 先按下节步骤将源码模型导出到开发机的新目录，再转换 200 个 NPY 校准张量。
python3 -m samples.vision.lprnet.conversion.prepare_x5_calibration --calibration /path/to/export/calibration --output /path/to/export/calibration-bin
cp samples/vision/lprnet/conversion/recipes/sirius-68class-x5.yaml /path/to/export/compile-x5.yaml
# 在 X5 v1.2.8 工具链容器内切换到 /path/to/export 后执行。
hb_mapper checker --model-type onnx --march bayes-e --model model.onnx --input-shape images 1x3x24x94
hb_mapper makertbin --model-type onnx --config compile-x5.yaml
hb_model_info output/lprnet_sirius_68class_24x94_bgr_featuremap_defaultptq_o2_20261104_bayese.bin
```

- 工具链为 hb_mapper 1.24.3、HBDK 3.49.15、HBRT 3.15.55.0。转换在记录了镜像摘要的容器中使用 CPU 执行。
- 使用 SDK 默认 PTQ、O2 优化和单核配置。输入为 DDR 中的 FEATUREMAP，格式为 float32 NCHW，预处理在图外完成。校准文件为去除 NPY 文件头的 float32 二进制数据，往返转换后字节一致。
- 计算图包含 BPU 上的 INT8、INT16 算子和 CPU 上的浮点算子。报告包含 39 行量化及 CPU 算子记录和两份 BPU 子图报告。仿真余弦相似度和编译器估算值仅用于诊断。


## S 系列的 Sirius 模型转换

S 系列使用 [sirius-ai/LPRNet_Pytorch](https://github.com/sirius-ai/LPRNet_Pytorch)（Apache-2.0）的提交 `7c976664b3f3879efabeaff59c7a117e49d5f29e`。

训练权重为 `weights/Final_LPRNet_model.pth`，SHA-256 为 `d1ca22ca7a251a90702a166c8ad8ce7f05acb39f5ef8055139a33d462716d1ad`。请将权重、ONNX 和张量文件保存在开发机上。

```bash
# 在开发机准备好指定版本的源码，从仓库根目录运行，输出到新目录。
# torch 2.6.0+cpu, numpy 1.26.4, onnx 1.17.0, onnxruntime 1.20.1, opencv 4.11
python3 -m samples.vision.lprnet.conversion.export --source /path/to/pinned/LPRNet_Pytorch --output /path/to/fresh/export
cp samples/vision/lprnet/conversion/recipes/sirius-68class-s100.yaml /path/to/fresh/export/compile.yaml
# 在 S SDK 3.7.0 容器中切换到刚生成的导出目录后执行。
hb_compile -c compile.yaml
hb_model_info output/lprnet_sirius_68class_24x94_bgr_featuremap_int16_cpuptq_o1_20261104_nashe.hbm
```

各板卡使用独立的 YAML 配方，S100 对应 nash-e，S100P 对应 nash-m，S600 对应 nash-p。请为每种架构单独校准和量化，避免跨架构复用 BC 或改名使用其他板卡的 BIN、HBM。

工具链为 hb_compile 3.5.3、HMCT 2.6.5、HBDK 4.7.5。使用 CPU 执行 PTQ，输入为 FEATUREMAP float32 NCHW，预处理在图外完成。量化采用 INT16，最大百分位为 0.9999，编译采用 O1、单核和两个编译任务。

导出器校验权重、模型定义和 68 类字符顺序，将无批次维度的四维 MaxPool3d 改写为通道切片和空间池化，改写前后的输出逐位一致。

导出器保留全部 `(1,68,18,1)` 分数，使用 3 个真实输入和随机输入与 PyTorch 原模型进行对照，容差为 `atol=1e-4`、`rtol=1e-3`。CPU SDK 的全输出对照中观测到的差异为零。

从指定源码的测试目录中用随机种子 42 在 1,000 张真实车牌图片中抽取 200 张不同图片用于 PTQ 校准，另留 800 张用于精度评估。将 BGR 图像线性缩放至 94×24，按 `(pixel-127.5)/128` 归一化后以 float32 NCHW 格式保存为 `.npy`。

`converted_targets_20261104.json` 记录了源码、权重、ONNX、实际配置和配方的摘要，以及 CPU 对照结果和编译记录。原始 Workbench 导出程序和配置保存在转换记录中，仓库内的导出器用于复现。每个制品都有对应的编译器接口信息、NodeInfo 和 OE 报告。

以下章节介绍历史 X5 模型 `lpr.bin` 的转换条件。

<a id="source-model"></a>
## 历史 X5 源模型

源交付提供 X5 部署制品和协议说明，但没有仓库内 ONNX 导出脚本、权重文件、校准集或 PTQ YAML。源 conversion README 使用外部 OE 包和用户提供的 `your_lprnet_config.yaml`；该占位文件不在本仓库，不能视为可复现配方。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

源文档指向带有 `hb_mapper` 和 `hrt_model_exec` 的 RDK X5 OpenExplorer 环境。该历史交付仅对应 X5；新的 S 平台独立转换使用上文说明的训练权重。

<a id="export"></a>
## 导出

没有导出配方。用户必须自行提供 ONNX/checkpoint 流程，并产出 `input float32 NCHW (1,3,24,94)`、`output float32 (1,68,18,1)` 的部署图——即发布版 `lpr.bin` 的原生 logits；CTC 解码在移除单元素轴后消费 `(68,18)` 载荷。

<a id="calibration"></a>
## 校准

没有校准数据集或校准生成器。已提交的 `test_input.dat` 是运行时输入示例输入，不是校准集，不能称为图像数据或代表性校准数据。

<a id="compile"></a>
## 编译

用户在本 conversion 目录补齐外部 ONNX 和 YAML 后，源文档给出以下 OE 命令；它们是条件模板，不是本仓可直接运行的完整配方：

```bash
# cwd: samples/vision/lprnet/conversion；输入：外部 your_lprnet_config.yaml
hb_mapper checker --model-type onnx --config ./your_lprnet_config.yaml
hb_mapper makertbin --model-type onnx --config ./your_lprnet_config.yaml
# 成功需 OE 工具报告成功并生成 X5 .bin 制品
```

确切输出文件名、校准选项、量化设置和源权重文件均未知。

<a id="validation"></a>
## 转换后验证

可用 `hrt_model_exec model_info --model_file ./lpr.bin` 检查生成模型，再与运行时模型绑定对照。转换后在板端运行[评估器](../evaluator/README_cn.md)对照器检查两套实现的 logits 一致性；转换配方的重建以本目录列出的前提为准。

<a id="artifacts"></a>
## 产物

历史 X5 清单制品是 `x5:lprnet:lpr.bin`；运行时期望路径为 `../model/lpr.bin`。ONNX、权重文件、校准数据和编译日志属于外部输入，不纳入仓库。

<a id="known-gaps"></a>
## 补充准备

- 源没有导出脚本、权重文件版本、校准生成器、PTQ YAML 或可复现 OE 包。
- `your_lprnet_config.yaml` 是源占位符，不是仓库文件。
- 发布者 SHA-256 未知。已发布制品的板端一致性记录在 evaluator README 中，不延伸到重建。
