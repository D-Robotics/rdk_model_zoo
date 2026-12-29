English | [简体中文](README_cn.md)

# YOLOE-PF open-vocabulary detection and instance segmentation

<a id="overview"></a>
## Overview

A robot sorting objects on a desk needs to distinguish individual items, even when several share a label. Prompt-free YOLOE (YOLOE-PF) recognizes thousands of categories on the board without a text or visual prompt at inference time.

YOLOE-11 and YOLOE-26 score objects against a built-in, ordered vocabulary of 4585 classes. Both predict a box and combine 32 coefficients with shared mask prototypes to outline each instance.

- **Applications** include robotic picking and scene understanding with broad vocabularies such as those used in LVIS or RAM++. The [bundled labels](test_data/classes.names) define the actual class IDs.
- **Boards and languages** include RDK X5, S100, S100P and S600 with Python and C++.
- **Sources** include Tsinghua's [YOLOE paper](https://arxiv.org/pdf/2503.07465v1) and [official repository](https://github.com/um-assn/yoloe) (X5), and [Ultralytics](https://github.com/ultralytics/ultralytics) (S11).

<a id="directory"></a>
## Directory structure

```text
yoloe/
├── model/          # Downloads, model IDs and checksums
├── runtime/python/ # Python CLI and YOLOE class
├── runtime/cpp/    # CMake, native CLI and library
├── conversion/     # Checkpoint export, calibration and compilation
├── evaluator/      # COCO scoring and board benchmarks
├── tests/          # Host checks for runtime, examples and conversion
├── test_data/      # Example images and ordered PF vocabulary
├── README.md       # English instructions
└── README_cn.md    # Chinese instructions
```

<a id="support-matrix"></a>
## Support Matrix

The six `11{s,m,l}` and `v8{s,m,l}` PF models cover 24 local model/board combinations. Use the matching SHA-256 for each local conversion.

| PF variant | Catalog models | Local models | Language |
| --- | --- | --- | --- |
| 11s/m/l | X5 and S100 (Python) | All four boards | Python / C++ |
| v8s/m/l | See X5 mixed precision below | All four boards | Python / C++ |
| 11s-native-20261102 | X5, ten FLOAT32 heads | — | Python / C++ |
| 11s/m/l and v8s/m/l with `-int16` | X5 (Python) | X5 with base variant and digest | Python / C++ |
| 26n/s/m/l/x | S100 and S100P | All four boards | Python / C++ |

> **Quarantine** applies to new `26{n,s,m,l,x}` conversions with `ultralytics==8.4.127`. The `one2one_cv3` branch and `lrpc.vocab` disagree in all 20 combinations. Use the original catalog models until the mapping is corrected and checkpoint/ONNX, COCO and board checks pass.

- Python reads S11 float32/int32/int16 and S26 int32/int8 outputs using SDK SCALE metadata. C++ accepts symmetric SCALE for S100/S100P E26.
- For local FLOAT32 NHWC models, specify the file and digest. See [model preparation](model/README.md) for S600 profiles and the X5 INT16 exception.

<a id="prerequisites"></a>
## Prerequisites

- **Host** — Python 3.10+, NumPy, OpenCV, SciPy and PyYAML for inspection and synthetic tests.
- **Board** — Install an image with the matching `hbm_runtime`. X5 has no minimum image version specified.
- **S26 reference** — RDK OS 4.0.5-Beta, UCP 3.13.6, HBRT 4.7.5 and OE 3.7.0.
- **Memory** — Allow about 154 MB per image for float32 class heads, plus intermediates and masks. Check the [X5 memory budget](evaluator/README.md#reference-results) before adding streams.

<a id="quickstart"></a>
## Quick Start

Run these commands from the repository root on X5.

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

The downloader checks the publisher SHA-256 under `model/x5/`. Inference reads `office_desk.jpg` locally. The `runtime/python/run.sh` wrapper forwards the same arguments.

On a host, preview the selection and configuration as JSON without loading the SDK.

```bash
# cwd: repository root
python3 samples/vision/yoloe/runtime/python/main.py --list-models
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 11s --dry-run
```

For mixed precision on X5, select `11m-int16` explicitly.

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```

<a id="expected-results"></a>
## Expected Results

A successful run exits 0, prints detection counts, scores and PF class IDs as JSON, and writes the overlay to `test_data/result.jpg`. The [Python API](runtime/python/README.md#results) also returns original-image boxes and masks.

The S100 quantized models produce these examples on `office_desk.jpg`.

![YOLOE-11s PF on S100](test_data/source_s11_result_figure.jpg)

![YOLOE-26n PF on S100](test_data/source_s26_result_figure.jpg)

See the [reference results](evaluator/README.md#reference-results) for X5 and S100 Runtime latency, FPS and measurement conditions.

<a id="entry-points"></a>
## Entry Points

- [Model](model/README.md) — Publication identity, preparation and checksums.
- [Conversion](conversion/README.md) — Export, calibrate and compile X5 E11, S E11 and S E26 models.
- [Evaluation](evaluator/README.md) — Explicit PF mapping, CPU/board backends, COCO metrics, model provenance and reference benchmarks.
- [Python](runtime/python/README.md) — Options, protocols, library API and troubleshooting.
- [C++ runtime](runtime/cpp/README.md) — Build the native CLI or integrate the three-stage SDK library.
- [Test data](test_data/README.md) — Example image, class vocabulary and result figures.

<a id="license"></a>
## License

Sample code follows the repository [Apache-2.0 license](../../../LICENSE). Check the [upstream terms](conversion/UPSTREAM_NOTICE.md) for YOLOE, Ultralytics and model weights.
