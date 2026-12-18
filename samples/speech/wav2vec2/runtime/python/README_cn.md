[English](README.md) | 简体中文

# Wav2Vec2 Base 960h Python 推理

<a id="overview"></a>
## Python 推理

`Wav2Vec2` 将 16 kHz 单声道波形转为英语文本，每次只处理前 65,535 个采样点。

<a id="directory"></a>
## 目录结构

- `main.py`, `cli.py`, `run.sh` — 命令行、默认值和启动脚本
- `wav2vec2.py` — 可复用模型和推理阶段
- `compare_accuracy.py` — 对比浮点和 X5 模型分数

<a id="environment"></a>
## 环境

实测环境为 RDK X5 V1.0、RDK OS 3.5.0、Python 3.10.12、NumPy 1.26.4 和 SciPy 1.10.1。`hbm_runtime` 由板端镜像提供。SciPy 可读取示例 WAV，其他编码需安装支持相应格式的 `soundfile`。请先准备[模型文件](../../model/README_cn.md)。

<a id="usage"></a>
## 使用

从 X5 的仓库根目录执行。第一条自动检测板型并使用自带音频，第二条显式指定板型和输出路径。

```bash
python3 samples/speech/wav2vec2/runtime/python/main.py
python3 samples/speech/wav2vec2/runtime/python/main.py --target x5 --language en \
  --test-audio samples/speech/wav2vec2/test_data/test_audio.wav \
  --text-save-path /tmp/wav2vec2.txt
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 自动检测或限定为 `x5` |
| `--model-path` | Path | `samples/speech/wav2vec2/model/wav2vec2_base_960h_1x65535_x5.bin` | 编译后的 CTC 模型 |
| `--vocab-path` | Path | `null` | 优先使用模型旁的 vocab.json，再回退到内置词表 |
| `--blank-id` | int | `0` | CTC 空白符编号 |
| `--language` | str | `en` | 仅英语 |
| `--priority` | int | `0` | SDK 优先级，0–255 |
| `--bpu-cores` | int[] | `[0]` | BPU 核心编号 |
| `--test-audio` | Path | `samples/speech/wav2vec2/test_data/test_audio.wav` | 待转录音频 |
| `--text-save-path` | Path | `samples/speech/wav2vec2/test_data/result.txt` | UTF-8 文本输出路径 |

<a id="results"></a>
## 结果

成功时退出码为 0。自带 WAV 的输出为 `Transcription: THE TRAIN IS COMING`，文件只包含转录文本。默认文件为 `samples/speech/wav2vec2/test_data/result.txt`，再次运行会覆盖其内容。

<a id="integration-example"></a>
## 集成示例

准备上述环境与文件后，在板端仓库根目录运行下方 Python 代码。多条录音可在 `with` 代码块内依次复用同一实例。

```python
from contextlib import closing

from samples.speech.wav2vec2.runtime.python import cli
from samples.speech.wav2vec2.runtime.python.wav2vec2 import Wav2Vec2
from utils.py_utils.audio_utils import load_waveform

audio = load_waveform(cli.TEST_DATA / "test_audio.wav")
with closing(Wav2Vec2(cli.MODEL_PATH, target="x5")) as model:
    model.runner.set_scheduling_params(priority=0, bpu_cores=[0])
    print(model.predict(audio))
```

<a id="stage-io"></a>
## 三阶段 I/O

- `preprocess` 接收有限的单声道浮点波形，先补零或裁剪到 65,535 点，再对整个窗口做标准化。X5 上的 `input` 为 float32，形状 `[1, 65535, 1, 1]`。
- `infer` 读取 `output` 的原始分数，移除单例维度，返回独立的 float32 数组 `[204, 32]`。
- `postprocess` 逐帧取最高分，合并连续重复编号后去除空白符，并将 `|` 换成空格。`predict` 串联三步并返回字符串。

<a id="troubleshooting"></a>
## 故障排查

- `Expected a nonempty, finite mono waveform` — 请提供非空一维波形，去除 NaN 和无穷值。
- `Expected 32 unique CTC IDs and a valid blank ID` — 使用 Base 960h 词表和空白符编号 0。
