English | [简体中文](README_cn.md)

# XFeat C++ runtime

<a id="overview"></a>
## Overview

[VerLab XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) extracts sparse 64-dimensional descriptors for SLAM and VO. Match two overlapping views with mutual nearest neighbors and estimate a planar homography using RANSAC. [CVPR 2024 paper](https://arxiv.org/abs/2404.19174).

<a id="directory"></a>
## Directory

Public types live in `inc/matching.hpp`. SDK ownership and decoding live in `src/matching.cpp`. CLI and rendering live in `inc/cli.hpp`, `src/main.cpp`, and `src/cli.cpp`. `CMakeLists.txt` builds `xfeat`, and `run.sh` forwards arguments to `${XFEAT_BIN:-<dir>/build/xfeat}`.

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

On the board use CMake ≥3.16, C++17, OpenCV 4.6 development files, X5 DNN 1.24.5 or S DNN/UCP 3.13.6. Override `SDK_INCLUDE=/usr/include` and `SDK_LIB=/usr/hobot/lib` for other SDK locations.

<a id="build"></a>
## Build

From the repository root select one `RDK_TARGET` per build tree. X5 enables `XFEAT_X5`; all S builds use UCP.

```bash
export D="$HOME/xfeat-work"
cmake -S samples/vision/xfeat/runtime/cpp -B "$D/build-s100" -DRDK_TARGET=s100 -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/build-s100" -j2
export XFEAT_BIN="$D/build-s100/xfeat"
```

<a id="run"></a>
## Run

From the repository root with a downloaded or locally compiled [S100 model](../../model/README.md). Omit `--image1` for single-image feature extraction.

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

Construct one `xfeat::XFeat` per worker. Destruction releases all buffers and the graph. `Prepared` holds owned byte matrices (UV flattened to 240×640), `Heads` flattens C×60 into rows. `Result` survives model teardown. Pass two results to `xfeat::match`.

For HWC BGR uint8 inputs, `preprocess` resizes to 640×480, standardizes channel means and returns packed NV12 (460800 bytes) or Y [1,480,640,1] and UV [1,240,320,2] plus original (width,height). `infer` copies and dequantizes float32 NCHW heads [1,C,60,80] for feats, keypoints and reliability (C=64,65,1). `postprocess` applies 65-way softmax, drops dustbin, unpacks 8×8 cells and retains 3×3 local maxima ≥0.05. Rank by probability × bilinear reliability, breaking ties by y then x. Sample descriptors at clamped (p+0.5)/8−0.5 and L2 normalize. Scale x and y directly to source size. Return owned float32 arrays [N,2], [N] and [N,64]. `predict` composes these stages. MNN takes the first index on ties.

C++ computes 4×8 tiles with AArch64 NEON and updates both nearest neighbors together. Each lane accumulates in double precision in channel order. The portable path uses the same order.

<a id="results-interpretation"></a>
## Results

Exit 0 prints JSON with the model SHA-256. Single input writes `features.json` with original pixel `keypoints`, reliability-weighted `scores` and 64-D `descriptors`. A pair writes `matches.json` with `indices`, `cosines`, `points0`, `points1`, `match_count`, `inliers`, `inlier_count` and a 3×3 `homography` from image0 to image1. Fewer than four correspondences or fit failure gives null. In `matches.png`, green marks inliers and red marks rejected matches.
