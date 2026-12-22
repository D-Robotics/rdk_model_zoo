English | [简体中文](README_cn.md)

# YOLO26 SemSeg · ADE20K

<a id="overview"></a>
## Overview

Assign one of 150 scene classes to each pixel with [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics).

<a id="directory"></a>
## Directory structure

```text
model/          Manual artifact checks
runtime/python/ Python API and CLI
runtime/cpp/    Native inference and benchmark
conversion/     ONNX export and PTQ recipes
evaluator/      ADE20K metrics and parity
test_data/      Example image
tests/          Host regression tests
```

<a id="support-matrix"></a>
## Support matrix

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | manual | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | manual | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | manual | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | manual | nashp · .hbm |

Delivery is manual. No public URL or verified digest is available. `sha256: null (unknown)`

<a id="prerequisites"></a>
## Prerequisites

Use Python 3.10+, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and hbm_runtime. Allow disk space for the local artifact and three output images.

<a id="quickstart"></a>
## Quick start

On X5, start in samples/vision/yolo26_semseg with the matching [conversion](conversion/README.md) output in /data.

```bash
mkdir -p model/x5
cp /data/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin model/x5/
bash model/download_model.sh --target x5 --variant n
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```

<a id="expected-results"></a>
## Expected results and reference measurements

Stage 2B accuracy, 100-image Python/C++ parity and throughput are `not-run` for this revision.

Check result/canvas.png (640×640 IDs 0–149), result/labels.png (source size) and result/overlay.png (preview).

<a id="entry-points"></a>
## Entry points and integration

The following guides cover installation, Python inference, C++ benchmarking, conversion, evaluation and example inputs, in order.

[model](model/README.md) · [runtime/python](runtime/python/README.md) · [runtime/cpp](runtime/cpp/README.md) · [conversion](conversion/README.md) · [evaluator](evaluator/README.md) · [test_data](test_data/README.md)

<a id="license"></a>
## License

Repository code follows the root LICENSE. Upstream model terms are in [AGPL-3.0](conversion/UPSTREAM_NOTICE.md).
