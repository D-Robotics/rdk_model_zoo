English | [简体中文](README_cn.md)

# XFeat sparse features and matching

<a id="overview"></a>
## Overview

[VerLab XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) extracts sparse 64-dimensional descriptors for SLAM and VO. Match two overlapping views with mutual nearest neighbors and estimate a planar homography using RANSAC. [CVPR 2024 paper](https://arxiv.org/abs/2404.19174).

<a id="directory"></a>
## Directory

Use `runtime/` on the board, `conversion/` on the host and `evaluator/` across both. `tests/` uses SDK doubles. `model/` downloads or documents artifacts, `test_data/` describes example inputs, and `UPSTREAM_NOTICE.md` records upstream licensing.

<a id="support-matrix"></a>
## Support matrix

Verified model downloads are available for all four boards. 640×480 CNN.

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="prerequisites"></a>
## Prerequisites

Use a compatible RDK OS image with board-only `hbm_runtime` and X5 DNN 1.24.5 or S DNN/UCP 3.13.6. Use Python 3.10+, NumPy 1.23+, OpenCV 4.6+, and PyYAML (required by `model/download.sh`). Reserve several GB on the host for OE, intermediates and 3.69 MB per calibration image. MNN time grows quadratically with the point limit. X5 OE 1.2.8 / S OE 3.7.0.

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

Exit 0 prints JSON with the model SHA-256. Single input writes `features.json` with original pixel `keypoints`, reliability-weighted `scores` and 64-D `descriptors`. A pair writes `matches.json` with `indices`, `cosines`, `points0`, `points1`, `match_count`, `inliers`, `inlier_count` and a 3×3 `homography` from image0 to image1. Fewer than four correspondences or fit failure gives null. In `matches.png`, green marks inliers and red marks rejected matches. Check the match and inlier counts in `$D/pair/matches.json`.

Single-image feature extraction. Runtime uses `hrt_model_exec perf` with 1000 frames per condition. C++ runs from in-memory BGR to sparse points and descriptors with all online CPU threads, 20 warmups and 500 timed frames per stream. Two-stream throughput uses shared wall time. Both exclude pair matching.

| Target | Runtime FPS ×1 | Runtime FPS ×2 | C++ FPS ×1 | C++ FPS ×2 |
|---|---:|---:|---:|---:|
| x5 | 124.82 | 160.24 | 12.05 | 23.16 |
| s100 | 747.33 | 956.97 | 51.07 | 94.17 |
| s100p | 988.53 | 1313.06 | 66.74 | 123.69 |
| s600 | 793.35 | 1332.68 | 66.18 | 124.95 |

<a id="entry-points"></a>
## Entry points

- [model](model/README.md) — Verified downloads and hashes
- [conversion](conversion/README.md) — Export and compilation
- [runtime/python](runtime/python/README.md) — Python API
- [runtime/cpp](runtime/cpp/README.md) — Native API
- [evaluator](evaluator/README.md) — HPatches metrics
- [tests](tests/README.md) — Host checks
- [test_data](test_data/README.md) — Example images

<a id="license"></a>
## License

Repository code follows the [root license](../../../LICENSE). See the [Apache-2.0 upstream notice](UPSTREAM_NOTICE.md) for XFeat code and weights.
