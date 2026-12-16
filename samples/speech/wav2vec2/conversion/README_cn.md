[English](README.md) | 简体中文

# Wav2Vec2 Base 960h X5 模型转换

<a id="source-model"></a>
## 源模型

使用英文 PyTorch CTC 权重 [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156)。导出脚本将配置和权重同时固定到 `22aad52d435eb6dbaf354bdad9b0da84ce7d6156`。离线导出时用 `--checkpoint` 指定该快照的本地目录。

<a id="directory"></a>
## 目录结构

- [onnx_export/export_wav2vec2_bpu.py](onnx_export/export_wav2vec2_bpu.py) — 从 PyTorch 导出 ONNX opset 11
- [generate_calibration_data.py](generate_calibration_data.py) — 生成 float32 校准张量
- [wav2vec2_base.yaml](wav2vec2_base.yaml) — X5 图与编译配置

<a id="toolchain-targets"></a>
## 工具链与目标

| 目标 | march | OpenExplorer | 配置 |
| --- | --- | --- | --- |
| `x5` | `bayes-e` | X5 CPU 1.2.8 | `wav2vec2_base.yaml` |

按[配套仓库 649dcca 版本说明](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md)构建 Linux amd64 镜像。基础镜像为 `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8`，未额外安装 apt 或 pip 包。定制镜像在 `/opt/rdk-x5-asr/` 增加 `prepare_asr.py` 和 `compile_asr.py`，注册 `x5-asr-prepare` 和 `x5-asr-compile` 命令。脚本复用原镜像的 NumPy、ONNX 和 PyYAML，最终仍调用官方 `hb_mapper makertbin`。

包装脚本将常量卷积核的一维卷积转换为高度为 1 的二维卷积，用乘以倒数平方根改写方差归一化并保留浮点计算，为支持的层请求 INT16 激活。脚本支持将校准 `.npy` 转为原始张量，同名时优先使用 `.bin`。

YAML 通过 `asr_parameters.float_node_prefixes` 匹配 `/model/wav2vec2/feature_extractor/`，让波形特征提取器在 CPU 上做浮点计算。脚本用误差函数展开 GELU，线性投影与 CTC 输出层可在 BPU 上运行。更换导出器后请核对节点前缀。

<a id="export"></a>
## 导出（ONNX）

在主机使用独立的 Python 3.10 环境，从仓库根目录执行。导出依赖与编译镜像分开准备。

```bash
cd samples/speech/wav2vec2/conversion
python3 -m pip install -r onnx_export/requirements.txt \
  torch==2.12.0 transformers==5.12.1 onnx==1.21.0 onnxruntime==1.23.2
python3 onnx_export/export_wav2vec2_bpu.py
```

主机参考环境为 PyTorch 2.12.0、Transformers 5.12.1 和 ONNX 1.21.0。`../model/wav2vec2_base.onnx` 输入 `input` 为 float32 `[1, 65535]`，输出 `output` 为 `[1, 204, 32]`。本运行时要求保留默认采样点数。

<a id="calibration"></a>
## 校准

将 20 条有代表性的语音 WAV 放到 `$HOME/asr-calibration/`，另留测试录音做验证。在 `samples/speech/wav2vec2/conversion/` 下执行，首次生成前确保 `../cal_data/` 为空。

```bash
python3 generate_calibration_data.py --audio-dir "$HOME/asr-calibration" \
  --num-samples 20 --output-dir ../cal_data
```

每个文件是 262,140 字节的无头 float32 音频张量。校准与推理均先重采样到 16 kHz 单声道，按 ONNX 输入长度补零或裁剪，再对整个窗口做标准化。

<a id="compile"></a>
## 编译

按配套仓库说明挂载代码目录，在 ASR 镜像内进入 `samples/speech/wav2vec2/conversion/` 执行。配置使用 NHWC float32 特征、`max` 校准、`preprocess_on: False`、`latency` 模式和 `O1` 优化。

```bash
x5-asr-compile wav2vec2_base.yaml
hb_model_info wav2vec2_base_960h_1x65535_x5/wav2vec2_base_960h_1x65535_x5.bin
cp wav2vec2_base_960h_1x65535_x5/wav2vec2_base_960h_1x65535_x5.bin ../model/
```

确认目标为 `bayes-e`，并检查编译日志中的 CPU/BPU 分配。

<a id="validation"></a>
## 运行编译后的模型

将下列[部署文件](../model/README_cn.md)复制到 X5，从板端仓库根目录执行，预期输出 `Transcription: THE TRAIN IS COMING`。

```bash
cd samples/speech/wav2vec2
python3 runtime/python/main.py --target x5
```

如需数值对比，先在主机的示例目录运行第一条命令。将 `test_data/float_logits.npz` 复制到 X5 对应位置，再在板端示例目录执行第二条命令。

```bash
python3 runtime/python/compare_accuracy.py --float-onnx model/wav2vec2_base.onnx \
  --save-float-logits test_data/float_logits.npz
python3 runtime/python/compare_accuracy.py --target x5 --float-logits test_data/float_logits.npz \
  --bin-model model/wav2vec2_base_960h_1x65535_x5.bin
```

2026-12-16 实测自带 WAV 的 204 × 32 分数矩阵余弦相似度为 0.987852，逐帧最大分数编号一致率为 98.53%，解码文本完全一致。

<a id="artifacts"></a>
## 产物

| 文件 | 目标 | 相对 conversion/ 的路径 |
| --- | --- | --- |
| `wav2vec2_base_960h_1x65535_x5.bin` | X5 | `../model/wav2vec2_base_960h_1x65535_x5.bin` |
| `vocab.json` | 词表 | `../model/vocab.json` |

<a id="known-gaps"></a>
## 补充准备

请自行准备校准录音。[原验证记录](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md#本机验证)使用了 20 条校准输入，仓库未分发这批文件。音频或导出器版本变化可能影响计算图、二进制文件摘要和准确率。
