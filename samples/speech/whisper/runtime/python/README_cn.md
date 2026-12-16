[English](README.md) | 简体中文

# Whisper Tiny Python 推理

<a id="overview"></a>
## Python 推理

`Whisper` 组合 X5 编码器和 CPU 解码器，按所选语言转录前 30 秒。每次调用时重新设置提示序列。

<a id="directory"></a>
## 目录结构

- `main.py`, `cli.py`, `run.sh` — 命令行、默认值和启动脚本
- `whisper.py` — 可复用模型和推理阶段
- `whisper_preprocess.py` — Slaney 滤波器和对数 Mel 特征

<a id="environment"></a>
## 环境

实测环境为 RDK X5 V1.0、RDK OS 3.5.0、Python 3.10.12、NumPy 1.26.4 和 SciPy 1.10.1。`hbm_runtime` 由板端镜像提供。SciPy 可读取示例 WAV，其他编码需安装支持相应格式的 `soundfile`。请先准备[模型文件](../../model/README_cn.md)。

解码器还需要 ONNX Runtime CPU。在已有上述依赖的 X5 上，将它安装到单独目录，并在执行后续命令的终端设置搜索路径。

```bash
python3 -m pip install --target "$HOME/whisper-deps" --only-binary=:all: --no-deps onnxruntime==1.23.2
export PYTHONPATH="$HOME/whisper-deps:$PYTHONPATH"
```

<a id="usage"></a>
## 使用

从 X5 的仓库根目录执行。第一条自动检测板型并使用自带音频，第二条显式指定板型和输出路径。

```bash
python3 samples/speech/whisper/runtime/python/main.py
python3 samples/speech/whisper/runtime/python/main.py --target x5 --language en \
  --test-audio samples/speech/whisper/test_data/test_audio.wav \
  --text-save-path /tmp/whisper.txt
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 自动检测或限定为 `x5` |
| `--encoder-model-path` | Path | `samples/speech/whisper/model/whisper_encoder_tiny_80x3000_x5.bin` | X5 编码器 |
| `--decoder-model-path` | Path | `samples/speech/whisper/model/whisper_decoder_tiny.onnx` | 支持可变 token 长度的 CPU 解码器 |
| `--vocab-path` | Path | `samples/speech/whisper/model/multilingual.tiktoken` | 多语言词表 |
| `--mel-filters-path` | Path | `null` | 用 80 × 201 行优先文本权重替代自动生成的滤波器 |
| `--language` | str | `en` | 英语（`en`）或中文（`zh`） |
| `--priority` | int | `0` | SDK 优先级，0–255 |
| `--bpu-cores` | int[] | `[0]` | BPU 核心编号 |
| `--test-audio` | Path | `samples/speech/whisper/test_data/test_audio.wav` | 待转录音频 |
| `--text-save-path` | Path | `samples/speech/whisper/test_data/result.txt` | UTF-8 文本输出路径 |

<a id="results"></a>
## 结果

成功时退出码为 0。自带 WAV 的输出为 `Transcription: Please open the window.`，文件只包含转录文本。默认文件为 `samples/speech/whisper/test_data/result.txt`，再次运行会覆盖其内容。

<a id="integration-example"></a>
## 集成示例

准备上述环境与文件后，在板端仓库根目录运行下方 Python 代码。多条录音可在 `with` 代码块内依次复用同一实例。

```python
from contextlib import closing

from samples.speech.whisper.runtime.python import cli
from samples.speech.whisper.runtime.python.whisper import Whisper
from utils.py_utils.audio_utils import load_waveform

audio = load_waveform(cli.TEST_DATA / "test_audio.wav")
with closing(Whisper(cli.ENCODER_PATH, cli.DECODER_PATH, cli.VOCAB_PATH,
                     target="x5", language="en")) as model:
    model.runner.set_scheduling_params(priority=0, bpu_cores=[0])
    print(model.predict(audio))
```

<a id="stage-io"></a>
## 三阶段 I/O

### 编码器

`preprocess` 将音频补齐或裁剪至 480,000 点，使用 400 点 FFT、160 点帧移，得到 float32 输入 `x`，形状 `[1, 80, 3000, 1]`。`infer` 在 X5 上返回 float32 的 `out`，形状 `[1, 1500, 384, 1]`。`postprocess` 还原为 `[1, 1500, 384]`。

### 解码器

`preprocess` 将 float32 的 `audio` 隐状态与形状为 `[1, 4]` 的 int64 提示 `tokens` 配对。`infer` 每步读取 `out`（`[1, T, 51865]`）的最后一行，遇到结束符或生成 224 个编号后停止。`postprocess` 拼接字节后按 UTF-8 解码。整条链路的 `predict` 运行两个阶段并返回字符串。

<a id="troubleshooting"></a>
## 故障排查

- `Expected a nonempty, finite mono waveform` — 请提供非空一维波形，去除 NaN 和无穷值。
- `Expected the multilingual Tiny vocabulary` — 复制同一次 Tiny 导出生成的词表。
- `No module named 'onnxruntime'` — 检查执行 CLI 的解释器能否找到 CPU 依赖。
