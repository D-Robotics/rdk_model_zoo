English | [简体中文](README_cn.md)

# Paraformer speech recognition

<a id="overview"></a>
## Overview

Paraformer-large transcribes 16 kHz Mandarin speech, for example short voice commands or individual sentences. Its encoder extracts speech context and its predictor assigns a weight to each frame. Continuous integrate-and-fire (CIF) on the CPU turns those weights into token embeddings for parallel decoding.

- **Platform** — RDK S100 with three HBM models and an ordered 8,404-token vocabulary.
- **Input** — Use individual utterances. Segment long recordings before transcription.
- **Runtimes** — Python reads WAV audio. Native C++ reads features prepared by Python.
- **Source** — [FunASR](https://github.com/modelscope/FunASR) and the [S release conversion recipe](conversion/README.md).

The decoder preserves repeated tokens and removes special tokens and BPE markers. This sample processes offline speech without VAD, punctuation restoration, timestamps or custom hotwords.

<a id="directory"></a>
## Directory structure

```text
paraformer/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation commands and metrics
├── model/  # Model files and download scripts
├── runtime/  # Python and native inference implementations
├── test_data/  # Example inputs
├── tests/  # Automated tests
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="support-matrix"></a>
## Support matrix

| Board | Model | Encoder / predictor / decoder | Runtimes |
| --- | --- | --- | --- |
| RDK S100 | Paraformer-large | 400×560 / 400×512 / 100×8404 | Python and [native C++](runtime/cpp/README.md#quickstart) |

Use the three matching HBMs with `tokens.json`, `am.mvn` and `paraformer_config.yaml`. The [model guide](model/README.md#preparation) lists the default package and the optional O1 profile for Python.

<a id="prerequisites"></a>
## Prerequisites

For host preprocessing, use Python 3.12 with Torch/torchaudio 2.6.0,
FunASR 1.3.14, NumPy 1.26.4, SoundFile 0.14.0 and protobuf 4.23.0. Install the
[frontend requirements](runtime/python/requirements-frontend.txt) explicitly in a
separate environment as described in the [runtime guide](runtime/python/README.md#environment).
Use that interpreter as `python` in the commands below. Help/list/dry-run need only
the core Python, NumPy and PyYAML environment, not Torch/FunASR or a board SDK.

For inference: an actual S100 with compatible board-provided `hbm_runtime`, the
three HBM files and the fixed vocabulary. The board image/SDK build follows the
artifact's release notes; the host frontend environment alone does not provide
that SDK.
No conversion toolchain is needed to use already published artifacts.

Keep space for the complete model package and outputs. Prepared features require
896,128 bytes per default `.npy` file (400×560 float32 plus header), besides reports.
The frontend reads the entire WAV before truncating features and inference loads
all three models; size the board for the three resident models plus the features.

<a id="quickstart"></a>
## Quick start

All commands use the repository root as cwd. First inspect the model package;
preview does not download, load SDKs or write files:

```bash
bash samples/speech/paraformer/model/download_model.sh --target s100 --dry-run
python samples/speech/paraformer/runtime/python/main.py --target s100 --dry-run
```

Without a board, execute the actual frontend on the two bundled WAVs. The CMVN and
input audio are already in the repository; HBM and vocabulary downloads are not
needed for this mode:

```bash
python samples/speech/paraformer/runtime/python/main.py --preprocess-only --output-dir outputs/paraformer-prepared
```

Success: exit code 0, `outputs/paraformer-prepared/result.json` with status
`completed`, two feature files under `feats/`, and `prepared-manifest.json` with
`feat_length` 71 and 78. The source manifest remains unchanged. Use a new output
directory for every run; existing directories are rejected.

On S100, explicitly prepare the six-file package and then run inference:

```bash
bash samples/speech/paraformer/model/download_model.sh --target s100
python samples/speech/paraformer/runtime/python/main.py --target s100 --output-dir outputs/paraformer-inference
```

The downloader prints paths and observed hashes and never overwrites existing
files. Historical HBMs have no publisher hashes; the rebuilt O1 package records
and checks SHA-256 values. Select it with `--variant large-contextual-8404-int16-cpuptq-o1-20261104-r02`
in both preparation and inference; see the [model package](model/README.md#preparation).
Inference validates local board
identity, declared assets and physical tensor contracts. It never auto-downloads.
The optional `runtime/python/run.sh` helper forwards the same flags and uses
`PYTHON` if set; it does not install dependencies.

<a id="expected-results"></a>
## Expected results and limits

Both bundled WAVs yield float32 `[1,400,560]` features with 71 and 78 valid frames respectively. The frontend pads shorter inputs with zeros. A 30-second clip with 500 LFR frames retains the first 400 and sets `truncated`.

Inspect `result.json` for model and input hashes, bound metadata, text, token IDs, counts, timings and separate reference annotations. An utterance with zero CIF tokens returns empty text and skips the decoder. A failed run can leave partial records in `failed.json`.

See the [AISHELL reference results](evaluator/README.md#reference-results) for CER and stage latency on S100.

<a id="entry-points"></a>
## Entry points

- [Model package](model/README.md): all six files, identities, download and rerun behavior.
- [Python runtime](runtime/python/README.md#usage): default/custom commands, every parameter,
  result fields, stage interfaces, complete CPU examples and failure handling.
- [Test data](test_data/README.md): input files and reference text.
- [C++ runtime](runtime/cpp/README.md): full native application and launcher; board run via the C++ quickstart.
- [Conversion](conversion/README.md): strict local weight loading, real three-stage FP32 export, numeric checks, real-audio calibration and explicit OE orchestration commands.
- [Evaluator](evaluator/README.md): feature preparation, FP32 and HMCT commands, CER definition,
  failure records and historical metrics.

<a id="license"></a>
## License

Sample code follows the repository [Apache-2.0 license](../../../LICENSE), except
FunASR-derived export composition covered by its [MIT notice](conversion/LICENSE-FunASR).
Upstream models and data follow their own terms. The active binary manifest does
not record per-artifact licensing.
