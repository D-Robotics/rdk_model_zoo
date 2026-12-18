English | [简体中文](README_cn.md)

# Wav2Vec2 Base 960h on RDK X5

<a id="overview"></a>
## Overview

Transcribe short English recordings. The waveform encoder produces a sequence of character scores. Greedy CTC decoding merges adjacent duplicates, removes blanks and joins words.

[Paper](https://arxiv.org/abs/2006.11477) · [Upstream model](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) · [Speech samples](../../README.md)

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
| `x5` | Wav2Vec2 Base 960h | Python · en | `wav2vec2_base_960h_1x65535_x5.bin` (`hbm_runtime`), `vocab.json` |

<a id="prerequisites"></a>
## Prerequisites

Verified environment — RDK X5 V1.0 · RDK OS 3.5.0 · Python 3.10.12 · NumPy 1.26.4 · SciPy 1.10.1 · `hbm_runtime` (DNN 1.24.5, HBRT 3.15.55.0).

Allow about 113 MB for the model. The board image supplies the SDK. The model takes 65,535 samples at 16 kHz (4.096 s). Split longer audio first.

<a id="quickstart"></a>
## Quick Start

Follow the [conversion recipe](conversion/README.md) on the host. Copy [the deployment files](model/README.md) to `samples/speech/wav2vec2/model/` in the board checkout. From the repository root on X5, compare the digests with your host copies, then run the bundled WAV.

```bash
cd samples/speech/wav2vec2/model
sha256sum wav2vec2_base_960h_1x65535_x5.bin vocab.json
cd ..
python3 runtime/python/main.py --target x5 --test-audio test_data/test_audio.wav
cat test_data/result.txt
```

From the sample directory, `bash runtime/python/run.sh --target x5` runs the same example.

<a id="expected-results"></a>
## Expected Results

The board prints `Transcription: THE TRAIN IS COMING` and writes `THE TRAIN IS COMING` to `test_data/result.txt`. The [LibriSpeech evaluation](evaluator/README.md#reference-results) covers 802 utterances that fit one input window (5.49% corpus WER).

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

Sample code is covered by [Apache 2.0](../../../LICENSE). Consult the [upstream model](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156) for weight and vocabulary terms.
