English | [简体中文](README_cn.md)

# XFeat C++ runtime

<a id="overview"></a>
## Overview

`xfeat::XFeat::predict` extracts sparse keypoints and 64-D descriptors from a BGR image. Pass two sets of features to `xfeat::match` to find correspondences for visual odometry, localization, visual SLAM or stitching.

A lightweight CNN detects sparse keypoints and computes descriptors for real-time use on the board. The CPU keeps mutual nearest neighbors (MNN) and uses RANSAC to estimate a planar homography from the first view to the second.

- **Platforms** — RDK X5, S100, S100P and S600 support both Python and C++.
- **Source** — VeRLab’s [XFeat repository](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) · [CVPR 2024 paper](https://arxiv.org/abs/2404.19174)

<a id="directory"></a>
## Directory

- `inc/matching.hpp` declares the model API. `src/matching.cpp` manages SDK resources and decodes features.
- `inc/cli.hpp`, `src/main.cpp` and `src/cli.cpp` handle options, image loading and result delivery.
- `CMakeLists.txt` builds `xfeat`. `run.sh` forwards arguments to `${XFEAT_BIN:-<dir>/build/xfeat}`.

<a id="supported-boards"></a>
## Boards

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="dependencies"></a>
## Dependencies

- **Build tools** — Use CMake ≥3.16, C++17 and the OpenCV 4.6 development package. Homography estimation requires `calib3d` in OpenCV 4 or `geometry` in OpenCV 5.
- **Board SDK** — Use X5 DNN 1.24.5 or S series DNN/UCP 3.13.6.
- **SDK paths** — Override `SDK_INCLUDE=/usr/include` and `SDK_LIB=/usr/hobot/lib` in CMake for other installation paths.

<a id="build"></a>
## Build

From the repository root select one `RDK_TARGET` per build tree. X5 enables `XFEAT_X5` and all S builds use UCP.

```bash
export D="$HOME/xfeat-work"
cmake -S samples/vision/xfeat/runtime/cpp -B "$D/build-s100" -DRDK_TARGET=s100 -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/build-s100" -j2
export XFEAT_BIN="$D/build-s100/xfeat"
```

<a id="run"></a>
## Run

From the repository root, download the [S100 model](../../model/README.md) as shown below or use a locally compiled file. Omit `--image1` for single-image feature extraction.

```bash
export D="$HOME/xfeat-work"
export XFEAT_BIN="$D/build-s100/xfeat"
bash samples/vision/xfeat/model/download.sh --target s100 --output-dir "$D/models"
MODEL="$D/models/xfeat_s100.hbm"
IMG=datasets/coco/assets/bus.jpg
bash samples/vision/xfeat/runtime/cpp/run.sh --target s100 --model-path "$MODEL" --image0 "$IMG" --image1 "$IMG" --output-dir "$D/pair"
bash samples/vision/xfeat/runtime/cpp/run.sh --model-path "$MODEL" --image0 "$IMG" --output-dir "$D/single"
```

<a id="parameters"></a>
## Options

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | auto, x5, s100, s100p, s600 |
| `--model-path` | path | `null` | Required local BIN or HBM |
| `--image0` | path | `null` | Required reference |
| `--image1` | path | `null` | Optional second view |
| `--max-kpts` | int | `1024` | Top K per image, 1–307200 |
| `--min-cossim` | float | `0.82` | Inclusive cosine limit in [-1,1] |
| `--ransac-thresh` | float | `3.0` | Positive reprojection tolerance in destination pixels |
| `--output-dir` | path | `outputs` | Output directory |
| `--no-save` | bool | `false` | Print only |
| `--list-models` | bool | `false` | List supported builds |
| `--dry-run` | bool | `false` | Validate options without inference |

<a id="interface-lifecycle"></a>
## Ownership

Construct one `xfeat::XFeat` per worker. Destruction releases the SDK buffers and graph. Each `Result` remains valid, so you can pass two results to `xfeat::match` after teardown.

`predict` runs three stages in order.

1. `preprocess` resizes a uint8 BGR image `[H,W,3]` directly to 640×480, averages the channels and standardizes the grayscale image. It retains the original width and height.

   `Prepared` owns 460800 packed NV12 bytes on X5 or separate 480×640 Y and 240×640 interleaved UV matrices on S series boards.

2. `infer` copies and dequantizes the NCHW outputs `[1,C,60,80]` into float32 `Heads` matrices with C×60 rows and 80 columns. C is 64 for features, 65 for keypoints and 1 for reliability.

3. `postprocess` returns independent float32 keypoints `[N,2]`, scores `[N]` and descriptors `[N,64]`.

The decoder works in model pixels until the last step.

- Apply a 65-way softmax per cell, drop the background channel and unpack the other 64 probabilities into an 8×8 patch.
- Keep 3×3 local maxima ≥0.05. Rank by probability times bilinearly sampled reliability, breaking ties by ascending y then x.
- Clamp `(p+0.5)/8−0.5` to the grid, sample descriptors bilinearly and L2-normalize them. Scale x and y independently to the source width and height.

MNN chooses the first index on ties. Matching time grows quadratically with `--max-kpts` when both images reach the limit.

C++ computes 4×8 tiles with AArch64 NEON and updates both nearest neighbors together. Each lane accumulates in double precision in channel order. The portable path uses the same order.

<a id="results-interpretation"></a>
## Results

Successful inference exits with code 0 and prints JSON with `model_sha256`. Files go to `--output-dir` unless you specify `--no-save`.

- **One image** — `features.json` contains original-pixel `keypoints`, reliability-weighted `scores` and 64-D `descriptors`.
- **Two images** — In `matches.json`, `indices` identifies each pair of feature rows. `points0` and `points1` give coordinates in the respective source images and `cosines` gives descriptor similarity.
- **Geometry** — `match_count` counts pairs, `inliers` marks the RANSAC inliers and `inlier_count` counts them. In `matches.png` green lines connect inliers and red lines connect outliers.

The 3×3 `homography` maps the first image to the second. With fewer than four matches or a failed fit, the matrix is `null` and all pairs remain available.
