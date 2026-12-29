English | [简体中文](README_cn.md)

# YOLO26 SemSeg (ADE20K Semantic Segmentation)

<a id="overview"></a>
## Overview

**Semantic Segmentation** labels every pixel in an image with its semantic class. Mobile robots use it to distinguish roads, sidewalks, and obstacles outdoors, or floors, walls, and furniture indoors.

YOLO26 SemSeg builds on [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) to predict 150 ADE20K class scores on an 80×80 grid. The runtime bilinearly upsamples each score map to 640×640 before taking per-pixel `argmax`, and Python removes padding to restore source resolution.

- **Five model scales**: `n`, `s`, `m`, `l`, and `x` spanning low-latency edge segmentation to higher scene-parsing accuracy.
- **Dataset coverage**: Trained and evaluated on the 150-class ADE20K indoor/outdoor scene-parsing benchmark.
- **Boards & runtimes**: Python and C++ BPU inference across RDK X5, S100, S100P, and S600.

<a id="directory"></a>
## Directory structure

```text
yolo26_semseg/
├── model/            # Downloads and SHA-256 checks
├── runtime/
│   ├── python/       # Python API and CLI
│   └── cpp/          # Native C++ inference and benchmark
├── conversion/       # ONNX export and PTQ recipes
├── evaluator/        # ADE20K accuracy, parity, and board benchmarks
├── test_data/        # Sample street-scene image
└── tests/            # Python and C++ host regression tests
```

<a id="support-matrix"></a>
## Support matrix

All four boards support the five scales (`n/s/m/l/x`) with letterboxed 640×640 NV12 input.

| Target | march | Variant | Runtime | Artifact |
| --- | --- | --- | --- | --- |
| `x5` | bayes-e | `n / s / m / l / x` | Python / C++ | `bayese` · `.bin` |
| `s100` | nash-e | `n / s / m / l / x` | Python / C++ | `nashe` · `.hbm` |
| `s100p` | nash-m | `n / s / m / l / x` | Python / C++ | `nashm` · `.hbm` |
| `s600` | nash-p | `n / s / m / l / x` | Python / C++ | `nashp` · `.hbm` |

The downloader fetches models from public OSS and verifies both file size and SHA-256.

<a id="prerequisites"></a>
## Prerequisites

- **Board & OS**: Matching RDK system image with board `hbm_runtime`; allow 2.6–47.3 MB of disk space per model.
- **Python**: Python 3.10+, PyYAML, NumPy, and OpenCV 4.x.
- **C++**: CMake 3.16+, C++17, OpenCV 4.x, and board DNN SDK (plus UCP on S boards).

<a id="quickstart"></a>
## Quick start

On RDK X5, run from `samples/vision/yolo26_semseg` to download the model and segment the bundled street image:

```bash
# 1. Download and verify SHA-256
bash model/download_model.sh --target x5 --variant n

# 2. Run Python semantic segmentation
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```

Switch `--target` and `--variant` together for other boards or scales (for example, `--target s100 --variant s`).

<a id="expected-results"></a>
## Expected results

On success, the CLI prints `classes` with the number of distinct class IDs detected and saves three images under `result/`:

- `result/overlay.png`: semi-transparent color mask blended over the original image.
- `result/canvas.png`: padded 640×640 single-channel class-ID map (values `0–149`).
- `result/labels.png`: unpadded class-ID map restored to source resolution for pixel-level analysis.

See [ADE20K accuracy (mIoU / PA) and 1-/2-stream throughput (FPS)](evaluator/README.md#reference-results) across all four boards and five model sizes.

<a id="entry-points"></a>
## Entry points

- [Model download](model/README.md) — model list, download scripts, and SHA-256 verification.
- [Python runtime](runtime/python/README.md) — CLI flags and three-stage Python API examples.
- [C++ runtime](runtime/cpp/README.md) — CMake build, execution, and 1-/2-stream timing.
- [Conversion](conversion/README.md) — ONNX export, calibration data, and PTQ compilation.
- [Evaluation](evaluator/README.md) — ADE20K metrics, Python/C++ mask parity, and full benchmark tables.
- [Sample input](test_data/README.md) — replacing the sample input image.

<a id="license"></a>
## License

Repository code follows the repository [Apache-2.0 license](../../../LICENSE). Upstream model terms are in [AGPL-3.0](conversion/UPSTREAM_NOTICE.md).
