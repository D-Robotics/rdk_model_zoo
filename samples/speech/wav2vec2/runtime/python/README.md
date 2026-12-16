English | [简体中文](README_cn.md)

# Wav2Vec2 Base 960h Python inference

<a id="overview"></a>
## Python inference

`Wav2Vec2` converts one 16 kHz mono waveform into an English transcript. Only the first 65,535 samples are processed.

<a id="directory"></a>
## Directory structure

- `main.py`, `cli.py`, `run.sh` — command line, defaults and launcher
- `wav2vec2.py` — reusable model and inference stages
- `compare_accuracy.py` — compare floating-point and X5 scores

<a id="environment"></a>
## Environment

RDK X5 V1.0 with RDK OS 3.5.0, Python 3.10.12, NumPy 1.26.4 and SciPy 1.10.1. Use `hbm_runtime` from the board image. SciPy reads the bundled WAV. Other codecs require a compatible `soundfile` installation. Prepare [the model files](../../model/README.md) first.

<a id="usage"></a>
## Usage

Run either command from the repository root on X5. The first detects the board and uses the bundled clip. The second sets the board and output path explicitly.

```bash
python3 samples/speech/wav2vec2/runtime/python/main.py
python3 samples/speech/wav2vec2/runtime/python/main.py --target x5 --language en \
  --test-audio samples/speech/wav2vec2/test_data/test_audio.wav \
  --text-save-path /tmp/wav2vec2.txt
```

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Detect the board or require `x5` |
| `--model-path` | Path | `samples/speech/wav2vec2/model/wav2vec2_base_960h_1x65535_x5.bin` | Compiled CTC model |
| `--vocab-path` | Path | `null` | Look up vocab.json beside the binary, then use the bundled copy |
| `--blank-id` | int | `0` | CTC blank token |
| `--language` | str | `en` | English only |
| `--priority` | int | `0` | SDK priority, 0–255 |
| `--bpu-cores` | int[] | `[0]` | BPU core indices |
| `--test-audio` | Path | `samples/speech/wav2vec2/test_data/test_audio.wav` | Recording to transcribe |
| `--text-save-path` | Path | `samples/speech/wav2vec2/test_data/result.txt` | UTF-8 transcript destination |

<a id="results"></a>
## Results

Success returns 0, prints `Transcription: THE TRAIN IS COMING` for the bundled WAV and writes only the transcript to the selected path. The default file is `samples/speech/wav2vec2/test_data/result.txt`. A new run replaces its contents.

<a id="integration-example"></a>
## Integration Example

With the files and environment above, run this Python code from the board checkout root. Reuse the same instance for consecutive recordings within the `with` block.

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
## Three-Stage I/O

- `preprocess` takes finite mono float samples, pads or trims to 65,535, then standardizes the fixed window. The float32 `input` tensor on X5 is `[1, 65535, 1, 1]`.
- `infer` returns the model's `output` logits as an owned float32 array `[204, 32]`, stripping singleton axes.
- `postprocess` takes the highest score per frame, collapses repeated IDs, drops blanks and turns `|` into spaces. `predict` composes these steps and returns a string.

<a id="troubleshooting"></a>
## Troubleshooting

- `Expected a nonempty, finite mono waveform` — supply a nonempty one-dimensional waveform without NaN or infinity.
- `Expected 32 unique CTC IDs and a valid blank ID` — use the Base 960h vocabulary and blank ID 0.
