[English](README.md) | 简体中文

# Wav2Vec2 Base 960h 语音识别（RDK X5）

<a id="overview"></a>
## 算法与来源

将短英语录音转成文本。波形编码器逐帧输出字符分数，贪心 CTC 解码先合并相邻重复项，再去除空白符并拼接单词。

[论文](https://arxiv.org/abs/2006.11477) · [上游模型](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) · [语音示例](../../README_cn.md)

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
| `x5` | Wav2Vec2 Base 960h | Python · en | `wav2vec2_base_960h_1x65535_x5.bin` (`hbm_runtime`), `vocab.json` |

<a id="prerequisites"></a>
## 环境前提

已验证环境 — RDK X5 V1.0 · RDK OS 3.5.0 · Python 3.10.12 · NumPy 1.26.4 · SciPy 1.10.1 · `hbm_runtime` (DNN 1.24.5, HBRT 3.15.55.0).

为模型预留约 113 MB。SDK 随板端镜像提供。模型在 16 kHz 下接收 65,535 个采样点（约 4.096 秒），长音频请先切分。

<a id="quickstart"></a>
## 快速体验

在主机上按[转换步骤](conversion/README_cn.md)生成模型，将[部署文件](model/README_cn.md)放入板端仓库的 `samples/speech/wav2vec2/model/`。从板端仓库根目录执行下方命令，先核对主机和板端的文件摘要，再转录自带 WAV。

```bash
cd samples/speech/wav2vec2/model
sha256sum wav2vec2_base_960h_1x65535_x5.bin vocab.json
cd ..
python3 runtime/python/main.py --target x5 --test-audio test_data/test_audio.wav
cat test_data/result.txt
```

在示例目录执行 `bash runtime/python/run.sh --target x5` 可运行同一示例。

<a id="expected-results"></a>
## 预期结果

板端打印 `Transcription: THE TRAIN IS COMING`，并将 `THE TRAIN IS COMING` 写入 `test_data/result.txt`。 [LibriSpeech 实板评测](evaluator/README_cn.md#reference-results)覆盖适合单窗口的 802 条语音，语料级 WER 为 5.49%。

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

示例代码遵循 [Apache 2.0](../../../LICENSE)。权重与词表的使用条款见[上游模型](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156)。
