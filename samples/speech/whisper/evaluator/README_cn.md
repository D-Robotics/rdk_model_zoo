[English](README.md) | 简体中文

# Whisper Tiny 评测

<a id="dataset"></a>
## 数据集

自带英文 [WAV](../test_data/test_audio.wav) 对应一条[参考文本](../test_data/reference.json)。评测更多录音时请将文件平铺在同一目录，准备 UTF-8 JSON 对象，以含扩展名的文件名为键、参考文本为值。

<a id="directory"></a>
## 目录结构

- [eval.py](eval.py) — 按文件名匹配同一目录下的音频并评分

<a id="environment"></a>
## 环境

在 [X5 Python 环境](../runtime/python/README_cn.md#environment)准备好[部署文件](../model/README_cn.md)。评测复用 `Whisper` 及命令行示例的预处理和解码流程。编码器使用 `hbm_runtime`，解码器使用 ONNX Runtime CPU 1.23.2。

<a id="command"></a>
## 评估命令

在 X5 仓库根目录执行自带音频检查。使用自备数据时同时替换 `--audio-dir` 和 `--ground-truth`。

```bash
cd samples/speech/whisper/evaluator
python3 eval.py --target x5 --audio-dir ../test_data \
  --ground-truth ../test_data/reference.json --json-save-path whisper_asr_results.json
```

<a id="metrics"></a>
## 指标

词错误率（WER）等于词替换、插入和删除次数之和除以参考词数。按空白字符分词，保留大小写及标点。`eval.py` 对匹配录音的逐条 WER 取算术平均。未匹配文件会被跳过，无匹配时会报错。如需中文词级评测，请在评分前对参考和转录文本应用相同的分词规则。

<a id="outputs"></a>
## 输出

当前目录的 `whisper_asr_results.json` 包含 `total_files`、`matched`、`avg_wer`、`elapsed_sec` 及 `results` 数组。数组逐条记录文件名、参考、转录和 WER。

<a id="reference-results"></a>
## 参考结果

**2026-12-16 板端回归**。在 RDK X5 V1.0、RDK OS 3.5.0、Python 3.10.12、NumPy 1.26.4、SciPy 1.10.1 环境下，使用[记录的模型文件](../model/README_cn.md#formats-checksums)，`eval.py` 输出 `Please open the window.`，与参考完全一致（1/1，平均 WER 0%）。

**主机验证**。[转换验证报告](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md#本机验证)使用 45 条校准输入。另取 5 条样本，用 `HB_ONNXRuntime` 运行量化编码器，相对浮点编码器的隐藏状态平均余弦相似度为 **0.9960**（0.9946–0.9972）。另外 3 条合成英语录音在两个编码器共用同一 CPU 解码器时，转录结果逐条一致。

<a id="boundaries"></a>
## 适用范围

板端结果覆盖一条英文 WAV、一个 30 秒窗口和贪心解码。语料级 WER、中文准确率、延迟分位数与实时率仍需单独实板评测。主机对比只反映与浮点参考的一致性。
