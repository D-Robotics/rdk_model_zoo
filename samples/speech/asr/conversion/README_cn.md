[English](README.md) | 简体中文

# ASR 模型转换

<a id="source-model"></a>
## 源模型
<a id="mandarin-xlsr53-complete-fp32-export"></a>
中文 `xlsr53-zh3503-30k-mask-r02` 使用 [Wav2Vec2 XLSR53](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn/tree/99ccb2737be22b8bb50dcfcc39ad4d567fb90cfd)。

源模型 `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn` 的版本为 `99ccb2737be22b8bb50dcfcc39ad4d567fb90cfd`，许可见 [Apache-2.0 声明](NOTICE-public-20261105.md)。

`pytorch_model.bin` 的 SHA-256 为 `de031fd4b29e0c0667e5346450fadfe1326c89936b888b59c4ede608db763ee4`。导出器严格加载权重，固化位置卷积的权重归一化时，逐值检查训练得到的有效权重完全一致。

S100/S600 的单输入 `asr.hbm` 使用固定词表，确切的源 checkpoint 未知。其[模型准备](../model/README_cn.md)和转换要求与带掩码的 XLSR53 分开说明。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── prepare_public.py
├── export_public.py
├── recipes/asr-public-s100-20261105.yaml
├── converted_targets_20261105.json
├── LICENSE-public-20261105.txt
├── NOTICE-public-20261105.md
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标
**XLSR53** 仅对应 S100 `nash-e`。在转换服务器的 CPU 环境中使用 Torch 2.8.0、Transformers 4.51.3、ONNX 1.17.0 和 ONNX Runtime 1.19.2。源模型文件保留在服务器上。

编译镜像使用 HBDK 4.7.5、HMCT 2.6.5 和 hb_compile 3.5.3。[转换记录](converted_targets_20261105.json)列出了镜像、完整 SDK 配置、配方、CPU 参考结果、数据读取检查、OE 和编译后的 HBM 接口。S100P 和 S600 需要单独转换和验证。

**`asr.hbm`**

活动清单分别发布 S100 和 S600 HBM。使用与各制品匹配的 OE/编译器版本和目标配置，并记录所用版本。不能将 S100P 当成 S100，也不能通过改 HBM 文件名适配其他板卡。

<a id="export"></a>
## 导出
**XLSR53** 在转换服务器的仓库根目录运行以下命令，先生成校准输入，再导出保留动态补零掩码和所有 `[1,93,3503]` 原始 CTC logits 的 FP32 ONNX。

```bash
python -m samples.speech.asr.conversion.prepare_public \
  --source-dir /server/source/wav2vec2-xlsr53-zh \
  --source-manifest /server/frozen-minds14-zh50/manifest.json \
  --output /server/new-run/calibration
python -m samples.speech.asr.conversion.export_public \
  --source-dir /server/source/wav2vec2-xlsr53-zh \
  --calibration-manifest /server/new-run/calibration/calibration-manifest.json \
  --output /server/new-run/export
```

**`asr.hbm`**

导出输入包括精确 checkpoint、模型结构/配置、词表顺序、前处理契约、导出依赖版本和 ONNX opset。运行时预期输入 float32 `[1,30000]`、输出 `[1,T,3503]` logits；T 从实际导出模型观察，不能借用其他 Wav2Vec2 模型的值。比较文本前先确认 blank ID 0 和固定词表。

<a id="calibration"></a>
## 校准
**XLSR53** 使用 50 条冻结的 16 kHz 单声道 float32 WAV。源清单的每条记录包含 `wav_path`、`wav_sha256` 以及在 16 kHz 采样域内的 `start_sample` 和 `valid_samples`。

- 仅对有效样本按 `variance + 1e-7` 归一化，再补零至 30000 点。`waveform` 与 0/1 `attention_mask` 均为 float32 `[1,30000]`。图内将掩码转换为 int64。
- `prepare_public` 将两路输入与固定版本的上游特征提取器逐字节比较，分别保存到 `inputs/waveform` 与 `inputs/attention_mask`。
- 另选 8 个独立 WAV 窗口，用 `prepare_public --purpose validation` 写入独立目录。完整验证时，在上面的导出命令中使用 `--validation-manifest` 传入该目录下的 `calibration-manifest.json`。

**`asr.hbm`**

准备校准集并记录来源、许可、划分。校准数据遵循运行时 16 kHz 单声道、独立窗口、方差加 1e-5、先归一化再补零的前端契约。随附短录音只作功能示例，不是代表性校准集或精度数据集。记录重采样方法和末块处理。

<a id="compile"></a>
## 编译
**XLSR53** 在固定的 SDK 镜像内，从包含 `export/model.onnx` 的工作目录执行以下步骤。

1. 用 `hb_config_generator -f -m export/model.onnx --march nash-e` 生成完整模板。
2. 应用 [S100 配方](recipes/asr-public-s100-20261105.yaml)，将 `onnx_model`、`working_dir` 和 `cal_data_dir` 指向此次导出、编译目录及按输入名称排序的两个校准目录。
3. 运行 `hb_compile -c config.yaml`。确认读取全部 50 条已归一化的 float32 输入，编译器不额外预处理。激活校准使用 INT16、max 0.9999，优化等级 O1，单核、两个编译作业。实际混合精度与 CPU 路径见 OE。

**`asr.hbm`**

在 OE 环境中使用匹配目标的配方完成编译。核对编译器输入输出属性，并随运行记录模型/配置/数据/工具链哈希。整数输出必须提供运行时可处理的真实 SCALE 元数据，请从 SDK 元数据读取 scale。

<a id="validation"></a>
## 验证
**XLSR53** 的 FP32 比较覆盖 50 个校准输入、8 个独立真实窗口和随机种子 0 的输入。对照源模型及 SDK 的 CPU 实现，逐个检查原始 logits 的有限性、形状和类型，并单独检查补零边界。

该版本使用 `atol=0.002, rtol=0.001`（2026-11-05，Workbench 指南 v2.21 第 11.14 节）。早期 `atol=0.0001` 的失败记录仍在 Workbench 中。还可比较贪心 CTC 文本，数据集 CER 需独立评估。

转换及主机检查结果见[转换记录](converted_targets_20261105.json)。带掩码模型的板端冒烟、数据集精度、Runtime 1/2 和 C++ 1/2 尚无实测结果。OE 余弦值与编译器估算只用于诊断。

**`asr.hbm`**

先对同一前处理波形比较源模型与导出 logits，再结合真实量化元数据比较编译产物。数值容差与解码模式分别报告；即使 logits 完全相同，CTC 和 legacy 文本也可能不同。数据集 CER 需要有标注转录和明确文本归一化政策。

<a id="artifacts"></a>
## 产物
<a id="accepted-s100-conversion-and-native-runtime"></a>
**XLSR53** 从仓库根目录运行第一条命令下载并校验 S100 制品的 SHA-256。第二条命令在 S100 上运行，需替换实际模型路径、音频路径与新输出目录。

```bash
python3 -m utils.py_utils.converted_featuremap --sample asr --target s100 --variant xlsr53-zh3503-30k-mask-r02 --asset-id s:asr:s100/asr_xlsr53_zh3503_30k_mask_int16_cpuptq_o1_20261105_nashe.hbm
python3 -m samples.speech.asr.runtime.python.public --target s100 --variant xlsr53-zh3503-30k-mask-r02 --asset-id s:asr:s100/asr_xlsr53_zh3503_30k_mask_int16_cpuptq_o1_20261105_nashe.hbm --model-path /path/to/asr_xlsr53_zh3503_30k_mask_int16_cpuptq_o1_20261105_nashe.hbm --audio-file /path/to/input.wav --output-dir /path/to/new/transcript
```

- 加入 `--dry-run` 可在无模型、无 SDK 的主机上解析元数据。板端执行会核对硬件、制品、模型名和每个输入输出的名称、形状、类型。
- 通过 `--backend source-onnx --source-onnx /server/exact/export/model.onnx` 启用 CPU 参考路径，只校验并执行指定 SHA-256 的 ONNX 图。
- 运行时分块读取、混合声道，用 SciPy `resample_poly` 将各窗口独立重采样到 16 kHz，每块最多 30000 点。推理使用归一化波形和掩码，保留全部 93 × 3503 个原始 logits，仅对有效帧按固定词表做贪心 CTC 解码。
- 尾块不足一个卷积感受野时仍计入样本数并写入 `transcript.json`。窗口无重叠，不使用语言模型。原始数组保存在执行机器的 `raw/` 下。

**`asr.hbm`**

完整交付应包括 checkpoint 身份/许可、ONNX/哈希、有序词表/哈希、前端配置、校准清单、各目标编译配置/日志、HBM/哈希及验证报告。

<a id="known-gaps"></a>
## 准备要求
单输入 `asr.hbm` 的 checkpoint/导出配方、校准语料、编译器版本/配置以及源模型/导出/HBM 验证均需作为外部输入准备，本目录不提供。使用已发布 HBM 时，按模型文档中的推理流程运行。
