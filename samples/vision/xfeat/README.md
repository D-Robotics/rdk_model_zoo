English | [简体中文](README_cn.md)

# XFeat sparse features and matching

<a id="overview"></a>
## Overview

XFeat finds points that correspond to the same part of a scene in two overlapping images. Robots use these correspondences for visual SLAM, visual odometry and localization. They also help align images for stitching.

For real-time feature extraction on edge devices, XFeat uses a lightweight CNN to detect sparse keypoints and compute a 64-D descriptor for each one. Mutual nearest-neighbor (MNN) matching keeps pairs that select each other, then RANSAC estimates a planar homography.

- **Boards** — RDK X5, S100, S100P and S600
- **APIs** — Python and C++ for single-image extraction and two-image matching
- **Source** — VeRLab’s [official XFeat repository](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) · [CVPR 2024 paper](https://arxiv.org/abs/2404.19174)

<a id="directory"></a>
## Directory

```text
xfeat/
├── model/               # Model downloads and SHA-256 checks
├── runtime/
│   ├── python/          # Python inference and matching on the board
│   └── cpp/             # C++ sources, build and launcher
├── conversion/          # Host export, calibration and compilation
├── evaluator/           # Board capture, host scoring and benchmarks
├── test_data/           # Example image sources and usage
├── tests/               # Host tests with SDK doubles
└── UPSTREAM_NOTICE.md   # Upstream license
```

<a id="support-matrix"></a>
## Support matrix

All four models take 640×480 NV12 images. The downloader checks each file against its published SHA-256.

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="prerequisites"></a>
## Prerequisites

- **Board** — Use RDK OS with the board-only `hbm_runtime` and X5 DNN 1.24.5 or S series DNN/UCP 3.13.6.
- **Python** — Use Python 3.10+, NumPy 1.23+ and OpenCV 4.6+. The `model/download.sh` script also requires PyYAML.
- **C++** — Use C++17, CMake ≥3.16 and the OpenCV 4.6 development package.
- **Optional compilation** — Use X5 OE 1.2.8 or S OE 3.7.0 on the host. Reserve several GB for the toolchain and intermediates plus 3.69 MB per calibration image.

<a id="quickstart"></a>
## S100 quick start

Run from the repository root on S100. For other targets use the corresponding filename above.

```bash
export D="$HOME/xfeat-work"
bash samples/vision/xfeat/model/download.sh --target s100 --output-dir "$D/s100/compiled" --with-images
MODEL="$D/s100/compiled/xfeat_s100.hbm"
bash samples/vision/xfeat/runtime/python/run.sh --target s100 --model-path "$MODEL" --image0 "$D/s100/compiled/ref.png" --image1 "$D/s100/compiled/tgt.png" --output-dir "$D/pair"
```

<a id="expected-results"></a>
## Results

On success the command exits with code 0 and prints JSON including the model SHA-256. Open these files in `$D/pair/`.

- `matches.png` shows the images side by side. Green lines mark RANSAC inliers and red lines mark outliers.
- In `matches.json`, compare `match_count` with `inlier_count`. Estimating the homography from the first image to the second requires at least four matches. If the fit fails, `homography` is `null`.

Omit `--image1` to write original-image keypoints, scores and 64-D descriptors to `features.json`.

See the [reference results](evaluator/README.md#reference-results) for single-image throughput and HPatches matching accuracy on each board.

<a id="entry-points"></a>
## Entry points

- [model](model/README.md) — Verified downloads and hashes
- [conversion](conversion/README.md) — Export and compilation
- [runtime/python](runtime/python/README.md) — Python API
- [runtime/cpp](runtime/cpp/README.md) — Native API
- [evaluator](evaluator/README.md) — HPatches metrics and throughput
- [tests](tests/README.md) — Host checks
- [test_data](test_data/README.md) — Example images

<a id="license"></a>
## License

Repository code follows the [root license](../../../LICENSE). See the [Apache-2.0 upstream notice](UPSTREAM_NOTICE.md) for XFeat code and weights.
