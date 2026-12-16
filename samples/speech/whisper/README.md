English | [简体中文](README_cn.md)

# Whisper Tiny on RDK X5

<a id="overview"></a>
## Overview

Transcribe a single English or Chinese recording. The X5 encoder processes log-Mel features. A CPU decoder predicts text tokens one at a time with a language prompt.

[Paper](https://arxiv.org/abs/2212.04356) · [Upstream model](https://github.com/openai/whisper) · [Speech samples](../../README.md)

<a id="directory"></a>
## Directory structure

- `conversion/` — export, calibration and X5 compiler settings
- `model/` — local deployment files
- `runtime/python/` — single-file transcription
- `test_data/` — WAV and matching reference text
- `evaluator/` — error rates and validation records
- `tests/` — host tests with simulated runtimes

<a id="support-matrix"></a>
## Support Matrix

| Target | Variant | Language | Artifact and environment |
| --- | --- | --- | --- |
| `x5` | Whisper Tiny | Python · en, zh | `whisper_encoder_tiny_80x3000_x5.bin` (`hbm_runtime`), `whisper_decoder_tiny.onnx` (CPU), `multilingual.tiktoken` |

<a id="prerequisites"></a>
## Prerequisites

Verified environment — RDK X5 V1.0 · RDK OS 3.5.0 · Python 3.10.12 · NumPy 1.26.4 · SciPy 1.10.1 · `hbm_runtime` (DNN 1.24.5, HBRT 3.15.55.0) · ONNX Runtime CPU 1.23.2.

Allow about 212 MB for the three files. The board image supplies the encoder SDK. Install the [CPU decoder dependency](runtime/python/README.md#environment) separately. Split audio longer than 30 s before inference.

<a id="quickstart"></a>
## Quick Start

Follow the [conversion recipe](conversion/README.md) on the host. Copy [the deployment files](model/README.md) to `samples/speech/whisper/model/` in the board checkout. From the repository root on X5, compare the digests with your host copies, then run the bundled WAV.

```bash
cd samples/speech/whisper/model
sha256sum whisper_encoder_tiny_80x3000_x5.bin whisper_decoder_tiny.onnx multilingual.tiktoken
cd ..
python3 runtime/python/main.py --target x5 --test-audio test_data/test_audio.wav
cat test_data/result.txt
```

From the sample directory, `bash runtime/python/run.sh --target x5` runs the same example.

<a id="expected-results"></a>
## Expected Results

The board prints `Transcription: Please open the window.` and writes `Please open the window.` to `test_data/result.txt`. This is an English smoke test. See the [evaluation scope](evaluator/README.md#boundaries) for limits.

<a id="entry-points"></a>
## Entry Points

- [Model preparation](model/README.md) — files and checksums
- [Python inference](runtime/python/README.md) — CLI and application API
- [Conversion](conversion/README.md) — rebuild from the checkpoint
- [Evaluation](evaluator/README.md) — commands and evidence
- [Test audio](test_data/README.md) — input format and transcript

The reference implementation uses the Python SDK. No C++ runtime is supplied.

<a id="license"></a>
## License

Sample code is covered by [Apache 2.0](../../../LICENSE). Consult the [upstream model](https://github.com/openai/whisper) for weight and vocabulary terms.
