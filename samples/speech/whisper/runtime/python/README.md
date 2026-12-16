English | [简体中文](README_cn.md)

# Whisper Tiny Python inference

<a id="overview"></a>
## Python inference

`Whisper` combines an X5 encoder with a CPU decoder. It transcribes the first 30 seconds in the selected language. The prompt resets for each call.

<a id="directory"></a>
## Directory structure

- `main.py`, `cli.py`, `run.sh` — command line, defaults and launcher
- `whisper.py` — reusable model and inference stages
- `whisper_preprocess.py` — Slaney filters and log-Mel features

<a id="environment"></a>
## Environment

RDK X5 V1.0 with RDK OS 3.5.0, Python 3.10.12, NumPy 1.26.4 and SciPy 1.10.1. Use `hbm_runtime` from the board image. SciPy reads the bundled WAV. Other codecs require a compatible `soundfile` installation. Prepare [the model files](../../model/README.md) first.

The decoder also needs ONNX Runtime CPU. On X5 with the above packages, install into a separate directory and export its path in the shell used below.

```bash
python3 -m pip install --target "$HOME/whisper-deps" --only-binary=:all: --no-deps onnxruntime==1.23.2
export PYTHONPATH="$HOME/whisper-deps:$PYTHONPATH"
```

<a id="usage"></a>
## Usage

Run either command from the repository root on X5. The first detects the board and uses the bundled clip. The second sets the board and output path explicitly.

```bash
python3 samples/speech/whisper/runtime/python/main.py
python3 samples/speech/whisper/runtime/python/main.py --target x5 --language en \
  --test-audio samples/speech/whisper/test_data/test_audio.wav \
  --text-save-path /tmp/whisper.txt
```

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Detect the board or require `x5` |
| `--encoder-model-path` | Path | `samples/speech/whisper/model/whisper_encoder_tiny_80x3000_x5.bin` | Compiled X5 encoder |
| `--decoder-model-path` | Path | `samples/speech/whisper/model/whisper_decoder_tiny.onnx` | CPU decoder with variable token length |
| `--vocab-path` | Path | `samples/speech/whisper/model/multilingual.tiktoken` | Multilingual token ranks |
| `--mel-filters-path` | Path | `null` | Override the generated filters with 80 × 201 row-major text weights |
| `--language` | str | `en` | English (`en`) or Chinese (`zh`) |
| `--priority` | int | `0` | SDK priority, 0–255 |
| `--bpu-cores` | int[] | `[0]` | BPU core indices |
| `--test-audio` | Path | `samples/speech/whisper/test_data/test_audio.wav` | Recording to transcribe |
| `--text-save-path` | Path | `samples/speech/whisper/test_data/result.txt` | UTF-8 transcript destination |

<a id="results"></a>
## Results

Success returns 0, prints `Transcription: Please open the window.` for the bundled WAV and writes only the transcript to the selected path. The default file is `samples/speech/whisper/test_data/result.txt`. A new run replaces its contents.

<a id="integration-example"></a>
## Integration Example

With the files and environment above, run this Python code from the board checkout root. Reuse the same instance for consecutive recordings within the `with` block.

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
## Three-Stage I/O

### Encoder

`preprocess` pads or trims to 480,000 samples, uses a 400-point FFT with a 160-sample hop and returns float32 `x` of shape `[1, 80, 3000, 1]`. `infer` returns float32 `out` of shape `[1, 1500, 384, 1]` on X5. `postprocess` restores `[1, 1500, 384]`.

### Decoder

`preprocess` pairs the float32 `audio` states with int64 `tokens` shaped `[1, 4]`. `infer` reads the last row of `out` (`[1, T, 51865]`) at each step and stops at end of text or 224 generated IDs. `postprocess` joins the bytes before UTF-8 decoding. The pipeline's `predict` runs both stages and returns a string.

<a id="troubleshooting"></a>
## Troubleshooting

- `Expected a nonempty, finite mono waveform` — supply a nonempty one-dimensional waveform without NaN or infinity.
- `Expected the multilingual Tiny vocabulary` — copy the token ranks from the same Tiny export.
- `No module named 'onnxruntime'` — check the CPU package in the interpreter running the CLI.
