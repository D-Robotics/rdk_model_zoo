[English](README.md) | 简体中文

# Whisper Tiny 语音识别（RDK X5）

<a id="overview"></a>
## 算法与来源

将一段英语或中文录音转成文本。X5 编码器处理对数 Mel 特征，CPU 解码器根据语言提示逐个预测文本 token。

[论文](https://arxiv.org/abs/2212.04356) · [上游模型](https://github.com/openai/whisper) · [语音示例](../../README_cn.md)

<a id="directory"></a>
## 目录结构

- `conversion/` — 导出、校准和 X5 编译配置
- `model/` — 本地部署文件
- `runtime/python/` — 单文件转录
- `test_data/` — WAV 音频及参考文本
- `evaluator/` — 错误率计算与验证记录
- `tests/` — 使用模拟运行时的主机测试

<a id="support-matrix"></a>
## 支持矩阵

| 目标平台 | 模型版本 | 语言 | 制品与环境 |
| --- | --- | --- | --- |
| `x5` | Whisper Tiny | Python · en, zh | `whisper_encoder_tiny_80x3000_x5.bin` (`hbm_runtime`), `whisper_decoder_tiny.onnx` (CPU), `multilingual.tiktoken` |

<a id="prerequisites"></a>
## 环境前提

已验证环境 — RDK X5 V1.0 · RDK OS 3.5.0 · Python 3.10.12 · NumPy 1.26.4 · SciPy 1.10.1 · `hbm_runtime` (DNN 1.24.5, HBRT 3.15.55.0) · ONNX Runtime CPU 1.23.2.

为三个文件预留约 212 MB。板端镜像提供编码器 SDK，需单独安装 [CPU 解码依赖](runtime/python/README_cn.md#environment)。超过 30 秒的音频请先切分。

<a id="quickstart"></a>
## 快速体验

在主机上按[转换步骤](conversion/README_cn.md)生成模型，将[部署文件](model/README_cn.md)放入板端仓库的 `samples/speech/whisper/model/`。从板端仓库根目录执行下方命令，先核对主机和板端的文件摘要，再转录自带 WAV。

```bash
cd samples/speech/whisper/model
sha256sum whisper_encoder_tiny_80x3000_x5.bin whisper_decoder_tiny.onnx multilingual.tiktoken
cd ..
python3 runtime/python/main.py --target x5 --test-audio test_data/test_audio.wav
cat test_data/result.txt
```

在示例目录执行 `bash runtime/python/run.sh --target x5` 可运行同一示例。

<a id="expected-results"></a>
## 预期结果

板端打印 `Transcription: Please open the window.`，并将 `Please open the window.` 写入 `test_data/result.txt`。 这是英语单条回归，适用范围见[验证说明](evaluator/README_cn.md#boundaries)。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md) — 文件与校验值
- [Python 推理](runtime/python/README_cn.md) — 命令行与集成接口
- [模型转换](conversion/README_cn.md) — 从权重重新构建
- [评测](evaluator/README_cn.md) — 命令与验证结果
- [测试音频](test_data/README_cn.md) — 输入格式与参考文本

本示例基于 Python SDK 实现，暂未提供 C++ 入口。

<a id="license"></a>
## 许可说明

示例代码遵循 [Apache 2.0](../../../LICENSE)。权重与词表的使用条款见[上游模型](https://github.com/openai/whisper)。
