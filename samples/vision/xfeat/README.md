English | [简体中文](README_cn.md)

# XFeat (Sparse Local Features & Matching)

<a id="overview"></a>
## Overview

**Sparse local feature extraction and image matching** finds corresponding 3D scene points across overlapping views, serving as a core front-end for visual SLAM, visual odometry, relocalization, and image stitching on edge robots.

XFeat uses a lightweight edge-oriented CNN to predict sparse keypoints, reliability scores, and compact 64-D local descriptors in a single pass. For image pairs, mutual nearest-neighbor (MNN) filtering selects bidirectional matches followed by RANSAC planar homography estimation.

- **Two modes**: Single-image feature extraction and two-image matching (with homography) in both Python and C++.
- **Boards & runtimes**: Python and C++ BPU inference across RDK X5, S100, S100P, and S600.
- **Official source**: VeRLab [XFeat repository](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) · [CVPR 2024 paper](https://arxiv.org/abs/2404.19174)

<a id="directory"></a>
## Directory

```text
xfeat/
├── model/               # Model downloads and SHA-256 checks
├── runtime/
│   ├── python/          # Python board inference and pair matching
│   └── cpp/             # C++ sources, CMake build, and launcher
├── conversion/          # Host ONNX export, calibration, and OE compilation
├── evaluator/           # HPatches accuracy and board throughput benchmarks
├── test_data/           # Sample image sources and usage
├── tests/               # Host regression tests with SDK doubles
└── UPSTREAM_NOTICE.md   # Upstream Apache-2.0 notice
```

<a id="support-matrix"></a>
## Support matrix

All four boards accept 640×480 NV12 input. The downloader fetches artifacts from public OSS and verifies SHA-256 checksums.

| Target | march | opset | NV12 input | Python / C++ artifact |
| --- | --- | --- | --- | --- |
| `x5` | bayes-e | 11 | packed | `xfeat_x5.bin` |
| `s100` | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| `s100p` | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| `s600` | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="prerequisites"></a>
## Prerequisites

- **Board & OS**: RDK OS image with `hbm_runtime` (X5 DNN 1.24.5 or S-series DNN/UCP 3.13.6).
- **Python**: Python 3.10+, NumPy 1.23+, OpenCV 4.6+, plus PyYAML for `model/download.sh`.
- **C++**: C++17, CMake ≥ 3.16, and OpenCV 4.6 development files (`calib3d` or OpenCV 5 `geometry`).
- **Optional compilation**: Host X5 OE 1.2.8 or S-series OE 3.7.0 (reserve several GB plus ~3.69 MB per calibration image).

<a id="quickstart"></a>
## Quick start

From the repository root on RDK S100, download the model and two sample images and run pair matching (switch `--target` and model filename for other boards):

```bash
export D="$HOME/xfeat-work"

# 1. Download model and sample images with SHA-256 check
bash samples/vision/xfeat/model/download.sh --target s100 --output-dir "$D/s100/compiled" --with-images

# 2. Run Python two-image matching
MODEL="$D/s100/compiled/xfeat_s100.hbm"
bash samples/vision/xfeat/runtime/python/run.sh --target s100 --model-path "$MODEL" \
  --image0 "$D/s100/compiled/ref.png" --image1 "$D/s100/compiled/tgt.png" --output-dir "$D/pair"
```

<a id="expected-results"></a>
## Expected results

On success the command exits with code 0, prints JSON containing the model SHA-256, and writes results under `$D/pair/`:

- `matches.png`: side-by-side match visualization with green lines for RANSAC inliers and red lines for outliers.
- `matches.json`: records `match_count`, `inlier_count`, and the planar `homography` from the first image to the second (`null` if fewer than 4 matches or fit fails).

Omit `--image1` for single-image extraction, writing original-image keypoints, scores, and 64-D descriptors to `features.json`.

See [single-image throughput and HPatches matching accuracy](evaluator/README.md#reference-results) across all four boards.

<a id="entry-points"></a>
## Entry points

- [Model download](model/README.md) — model and sample-image downloads with SHA-256 checks.
- [Python runtime](runtime/python/README.md) — CLI flags, single-image extraction, and pair matching API.
- [C++ runtime](runtime/cpp/README.md) — CMake build, execution flags, and C++ interface.
- [Model conversion](conversion/README.md) — ONNX export, calibration data, and OE compilation.
- [Evaluation](evaluator/README.md) — HPatches metrics, board throughput, and reference tables.
- [Sample inputs](test_data/README.md) and [host tests](tests/README.md) — sample images and offline SDK-double regression tests.

<a id="license"></a>
## License

Repository code follows the [root Apache-2.0 license](../../../LICENSE); see the [Apache-2.0 upstream notice](UPSTREAM_NOTICE.md) for XFeat code and weights.
