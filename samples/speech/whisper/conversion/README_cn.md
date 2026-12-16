[English](README.md) | 简体中文

# Whisper Tiny X5 模型转换

<a id="source-model"></a>
## 源模型

使用 [OpenAI Whisper](https://github.com/openai/whisper#available-models-and-languages) 的多语言 `tiny` PyTorch 权重。`openai-whisper` 20231117 的加载器负责定位并校验权重。离线导出可添加 `--checkpoint /path/to/tiny.pt`。纯英语 `tiny.en` 的词表不兼容。

<a id="directory"></a>
## 目录结构

- [onnx_export/export_whisper_bpu.py](onnx_export/export_whisper_bpu.py) — 从 PyTorch 导出 ONNX opset 11
- [generate_calibration_data.py](generate_calibration_data.py) — 生成 float32 校准张量
- [whisper_encoder_tiny.yaml](whisper_encoder_tiny.yaml) — X5 图与编译配置

<a id="toolchain-targets"></a>
## 工具链与目标

| 目标 | march | OpenExplorer | 配置 |
| --- | --- | --- | --- |
| `x5` | `bayes-e` | X5 CPU 1.2.8 | `whisper_encoder_tiny.yaml` |

按[配套仓库 649dcca 版本说明](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md)构建 Linux amd64 镜像。基础镜像为 `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8`，未额外安装 apt 或 pip 包。定制镜像在 `/opt/rdk-x5-asr/` 增加 `prepare_asr.py` 和 `compile_asr.py`，注册 `x5-asr-prepare` 和 `x5-asr-compile` 命令。脚本复用原镜像的 NumPy、ONNX 和 PyYAML，最终仍调用官方 `hb_mapper makertbin`。

包装脚本将常量卷积核的一维卷积转换为高度为 1 的二维卷积，用乘以倒数平方根改写方差归一化并保留浮点计算，为支持的层请求 INT16 激活。脚本支持将校准 `.npy` 转为原始张量，同名时优先使用 `.bin`。

只有编码器交给 Mapper。时域卷积和投影可使用 BPU，归一化及注意力分数由 CPU 计算。变长解码器直接使用 ONNX Runtime CPU。

<a id="export"></a>
## 导出（ONNX）

在主机使用独立的 Python 3.10 环境，从仓库根目录执行。导出依赖与编译镜像分开准备。

```bash
cd samples/speech/whisper/conversion
python3 -m pip install torch==2.12.0 openai-whisper==20231117 onnx==1.21.0 \
  onnxsim==0.6.5 onnxruntime==1.23.2 numpy==2.2.6 scipy==1.15.3 soundfile
python3 onnx_export/export_whisper_bpu.py --model-type tiny
```

`../model/whisper_encoder_tiny.onnx` 将 float32 的 `x`（`[1, 80, 3000, 1]`）映射为 `[1, 1500, 384]`。`../model/whisper_decoder_tiny.onnx` 接收相同形状的 `audio` 和 int64 的 `tokens`（`[1, T]`），输出 `out`（`[1, T, 51865]`）。导出时同时复制 `../model/multilingual.tiktoken`。

<a id="calibration"></a>
## 校准

将 45 条有代表性的语音 WAV 放到 `$HOME/asr-calibration/`，另留测试录音做验证。在 `samples/speech/whisper/conversion/` 下执行，首次生成前确保 `../cal_data/` 为空。

```bash
python3 generate_calibration_data.py --audio-dir "$HOME/asr-calibration" \
  --num-samples 45 --output-dir ../cal_data
```

每个文件是 960,000 字节的无头 float32 对数 Mel 张量。校准与推理共用 16 kHz 前端、30 秒窗口和自动生成的 80 × 201 滤波器组。自定义滤波器需同时用于校准和推理。

<a id="compile"></a>
## 编译

按配套仓库说明挂载代码目录，在 ASR 镜像内进入 `samples/speech/whisper/conversion/` 执行。配置使用 NHWC float32 特征、`max` 校准、`preprocess_on: False`、`latency` 模式和 `O1` 优化。

```bash
x5-asr-compile whisper_encoder_tiny.yaml
hb_model_info whisper_encoder_tiny_80x3000_x5/whisper_encoder_tiny_80x3000_x5.bin
cp whisper_encoder_tiny_80x3000_x5/whisper_encoder_tiny_80x3000_x5.bin ../model/
```

确认目标为 `bayes-e`，并检查编译日志中的 CPU/BPU 分配。

<a id="validation"></a>
## 运行编译后的模型

将下列[部署文件](../model/README_cn.md)复制到 X5，从板端仓库根目录执行，预期输出 `Transcription: Please open the window.`。

```bash
cd samples/speech/whisper
python3 runtime/python/main.py --target x5
```

<a id="artifacts"></a>
## 产物

| 文件 | 目标 | 相对 conversion/ 的路径 |
| --- | --- | --- |
| `whisper_encoder_tiny_80x3000_x5.bin` | X5 | `../model/whisper_encoder_tiny_80x3000_x5.bin` |
| `whisper_decoder_tiny.onnx` | X5 CPU | `../model/whisper_decoder_tiny.onnx` |
| `multilingual.tiktoken` | 词表 | `../model/multilingual.tiktoken` |

<a id="known-gaps"></a>
## 补充准备

请自行准备校准录音。[原验证记录](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md#本机验证)使用了 45 条校准输入，仓库未分发这批文件。音频或导出器版本变化可能影响计算图、二进制文件摘要和准确率。
