[English](README.md) | 简体中文

# Wav2Vec2 Base 960h 评测

<a id="dataset"></a>
## 数据集

自带英文 [WAV](../test_data/test_audio.wav) 对应一条[参考文本](../test_data/reference.json)。评测更多录音时请将文件平铺在同一目录，准备 UTF-8 JSON 对象，以含扩展名的文件名为键、参考文本为值。

请按[LibriSpeech 准备说明](../../../../datasets/librispeech/README_cn.md)下载、校验并解压 OpenSLR 12 的 `test-clean`（2,620 条语音、40 位说话人，CC BY 4.0）。保留 `test-clean/<speaker>/<chapter>/` 下的 FLAC 与 `.trans.txt` 文件。

<a id="directory"></a>
## 目录结构

- [eval.py](eval.py) — 按文件名匹配同一目录下的音频并评分
- [eval_librispeech.py](eval_librispeech.py) — 评测解压后的语料子集中符合输入长度的完整语音
- [summary.json](results/librispeech-test-clean-x5/summary.json) — X5 历史实测结果及模型 SHA-256

<a id="environment"></a>
## 环境

在 [X5 Python 环境](../runtime/python/README_cn.md#environment)准备好[部署文件](../model/README_cn.md)。评测复用 `Wav2Vec2` 及命令行示例的预处理和解码流程。 `eval_librispeech.py` 需要 FFmpeg 解码 FLAC。

<a id="command"></a>
## 评估命令

在 X5 仓库根目录执行自带音频检查。使用自备数据时同时替换 `--audio-dir` 和 `--ground-truth`。

```bash
cd samples/speech/wav2vec2/evaluator
python3 eval.py --target x5 --audio-dir ../test_data \
  --ground-truth ../test_data/reference.json --json-save-path wav2vec2_asr_results.json
```

继续在评测目录执行，每次运行 LibriSpeech 评测请指定新的输出目录。

```bash
python3 eval_librispeech.py --target x5 \
  --split-dir "$HOME/datasets/openslr-12/LibriSpeech/test-clean" \
  --output-dir "$HOME/wav2vec2-test-clean-results"
```

<a id="metrics"></a>
## 指标

词错误率（WER）等于词替换、插入和删除次数之和除以参考词数。按空白字符分词，保留大小写及标点。`eval.py` 对匹配录音的逐条 WER 取算术平均。未匹配文件会被跳过，无匹配时会报错。

`eval_librispeech.py` 用总词编辑数除以总参考词数，得到语料级 WER。模型预热一次，不计时。前向耗时只覆盖运行时调用，端到端耗时从 FLAC 解码开始，到贪心 CTC 解码完成为止。实时率（RTF）为端到端总耗时除以被评测音频的原始总时长。模型加载、跳过的录音、评分及报告写入均不计入。

<a id="outputs"></a>
## 输出

当前目录的 `wav2vec2_asr_results.json` 包含 `total_files`、`matched`、`avg_wer`、`elapsed_sec` 及 `results` 数组。数组逐条记录文件名、参考、转录和 WER。

LibriSpeech 评测运行时在 `--output-dir` 逐行生成 `utterances.tsv`，完成后写入 `summary.json`。仓库仅保留汇总文件。发现已有报告、缺少参考、音频不可读或推理失败时会停止。

<a id="reference-results"></a>
## 参考结果

**2026-12-16 板端回归**。在 RDK X5 V1.0、RDK OS 3.5.0、Python 3.10.12、NumPy 1.26.4、SciPy 1.10.1 环境下，使用[记录的模型文件](../model/README_cn.md#formats-checksums)，`eval.py` 输出 `THE TRAIN IS COMING`，与参考完全一致（1/1，平均 WER 0%）。

**2026-11-29 LibriSpeech 实板评测**。[原始汇总](results/librispeech-test-clean-x5/summary.json)覆盖全部 40 位说话人的 802 条完整录音（40.25 分钟）。另有 1,818 条在 16 kHz 下超过 65,535 个采样点，已排除。按语音 ID 排序，每条符合条件的音频评测一次。

| 语料级 WER | 完全匹配 | 前向 P50 | 端到端 P50 | 端到端 P95 | RTF |
| --- | --- | --- | --- | --- | --- |
| **5.49%** (355 / 6,464) | 558 / 802 | 7.78 s | 8.09 s | 8.12 s | 2.69 |

原评测环境为 X5 V1.0、RDK OS 3.5.0、Linux 6.1.83 aarch64、Python 3.10.12、NumPy 1.26.4、FFmpeg 4.4.2、DNN 1.24.5 和 HBRT 3.15.55.0。单进程、批量 1、优先级 0、BPU 核心 0。CPU 使用 `schedutil`，上限 1.5 GHz。BPU 使用 `performance`，上限 1 GHz。

<a id="boundaries"></a>
## 适用范围

历史语料指标仅适用于单窗口子集。本次回归用一条 WAV 检查迁移后的代码。若要报告全量结果，请先为长录音明确切分与文本拼接方法。
