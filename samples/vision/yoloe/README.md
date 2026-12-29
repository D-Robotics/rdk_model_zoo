English | [简体中文](README_cn.md)

# YOLOE-PF (Prompt-Free Open-Vocabulary Detection & Instance Segmentation)

<a id="overview"></a>
## Overview

**Prompt-Free Open-Vocabulary Detection & Instance Segmentation** moves beyond fixed 80-class detectors, recognizing thousands of everyday object categories and segmenting per-instance masks on the edge without text or visual prompts at inference time. It fits tabletop robotic grasping, open-world inspection, and general scene understanding.

YOLOE-PF (`YOLOE-v8`, `YOLOE-11`, and `YOLOE-26`) predicts bounding boxes and class scores over a built-in ordered vocabulary of 4,585 classes, combining 32 per-instance mask coefficients with shared prototypes to produce boxes and pixel masks in one pass.

- **4,585-class vocabulary**: Covers LVIS/RAM++-scale open vocabularies out of the box; see [classes.names](test_data/classes.names) for exact class IDs.
- **Model generations**: Supports `v8/11` (including X5 INT16 mixed precision) and `26n/s/m/l/x` scales.
- **Boards & runtimes**: Python and C++ BPU inference across RDK X5, S100, S100P, and S600.
- **Official sources**: Tsinghua [YOLOE paper](https://arxiv.org/pdf/2503.07465v1) · [official repository](https://github.com/um-assn/yoloe) (X5) · [Ultralytics](https://github.com/ultralytics/ultralytics) (S11 / S26)

<a id="directory"></a>
## Directory structure

```text
yoloe/
├── model/            # Downloads, model IDs, and SHA-256 checksums
├── runtime/
│   ├── python/       # Python CLI and YOLOE inference class
│   └── cpp/          # CMake build, native CLI, and three-stage SDK library
├── conversion/       # Checkpoint export, calibration, and OE compilation
├── evaluator/        # COCO scoring and full board benchmarks
├── test_data/        # Sample images, 4585-class PF vocabulary, and figures
└── tests/            # Runtime, doc-example, and conversion host tests
```

<a id="support-matrix"></a>
## Support Matrix

The six `11{s,m,l}` and `v8{s,m,l}` PF models cover 24 local model/board combinations; specify the exact SHA-256 when using a locally compiled file.

| PF variant | Catalog models | Local models | Language |
| --- | --- | --- | --- |
| `11s/m/l` | X5 and S100 (Python) | All four boards | Python / C++ |
| `v8s/m/l` | See X5 mixed precision below | All four boards | Python / C++ |
| `11s-native-20261102` | X5 (ten FLOAT32 heads) | — | Python / C++ |
| `11s/m/l`, `v8s/m/l` (`-int16` suffix) | X5 (Python) | X5 (pass base variant and digest) | Python / C++ |
| `26n/s/m/l/x` | S100 and S100P | All four boards | Python / C++ |

> **Quarantine**: New `26{n,s,m,l,x}` conversions with `ultralytics==8.4.127` exhibit a mismatch between `one2one_cv3` and `lrpc.vocab` across all 20 combinations.
>
> Use the published catalog models instead until the upstream branch and vocabulary mapping are corrected and re-verified on ONNX, COCO, and board runs.

- Python dequantizes integer heads in S11 mixed outputs and S26 `int32/int8` outputs via SDK SCALE metadata; C++ supports symmetric SCALE on S100/S100P E26.
- Local FLOAT32 NHWC models require explicit file path and digest; see [Model preparation](model/README.md) for S600 profiles and X5 INT16 details.

<a id="prerequisites"></a>
## Prerequisites

- **Host**: Python 3.10+, NumPy, OpenCV, SciPy, and PyYAML for model listing, dry runs, and synthetic tests.
- **Board**: Matching RDK OS image with `hbm_runtime` (S26 reference stack: RDK OS 4.0.5-Beta, UCP 3.13.6, HBRT 4.7.5, OE 3.7.0).
- **Memory budget**: Allow ~154 MB per frame for float32 classification heads plus intermediates and masks; check the [X5 memory budget](evaluator/README.md#reference-results) before multi-stream deployment.

<a id="quickstart"></a>
## Quick Start

From the repository root on RDK X5, download a catalog model and run the bundled `office_desk.jpg` sample:

```bash
# 1. Download into model/x5/ and verify SHA-256
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s

# 2. Run Python inference (runtime/python/run.sh accepts the same arguments)
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

On a development host without a board, list published models or preview JSON settings with `--dry-run`:

```bash
python3 samples/vision/yoloe/runtime/python/main.py --list-models
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 11s --dry-run
```

For X5 mixed precision, select `11m-int16` explicitly:

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```

<a id="expected-results"></a>
## Expected Results

A successful run exits with code 0, prints detection counts, scores, and PF class IDs as JSON, and writes the overlay to `samples/vision/yoloe/outputs/result.jpg`. The [Python API](runtime/python/README.md#results) also returns original-image boxes and masks.

Example outputs from S100 quantized models on `office_desk.jpg`:

![YOLOE-11s PF on S100](test_data/source_s11_result_figure.jpg)

![YOLOE-26n PF on S100](test_data/source_s26_result_figure.jpg)

See [X5 and S100 Runtime latency, FPS, memory budget, and conditions](evaluator/README.md#reference-results) in the evaluation guide.

<a id="entry-points"></a>
## Entry Points

- [Model preparation](model/README.md) — catalog inventory, downloads, and SHA-256 checksums.
- [Python runtime](runtime/python/README.md) — CLI options, protocols, library API, and troubleshooting.
- [C++ runtime](runtime/cpp/README.md) — native CLI build and three-stage SDK library integration.
- [Model conversion](conversion/README.md) — export, calibration, and compilation for X5 E11, S E11, and S E26.
- [Evaluation](evaluator/README.md) — explicit PF→COCO mapping, CPU/board evaluation, and reference benchmarks.
- [Sample inputs](test_data/README.md) — example image, 4,585-class vocabulary, and result figures.

<a id="license"></a>
## License

Sample code follows the repository [Apache-2.0 license](../../../LICENSE); see [upstream notices](conversion/UPSTREAM_NOTICE.md) for YOLOE, Ultralytics, and model weight terms.
