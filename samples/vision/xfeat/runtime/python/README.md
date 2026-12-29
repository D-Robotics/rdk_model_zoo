English | [简体中文](README_cn.md)

# XFeat Python runtime

<a id="overview"></a>
## Overview

`XFeat.predict` extracts sparse keypoints and 64-D descriptors from a BGR image. Pass two sets of features to `match` to find correspondences for visual odometry, localization, visual SLAM or stitching.

A lightweight CNN detects sparse keypoints and computes descriptors for real-time use on the board. The CPU keeps mutual nearest neighbors (MNN) and uses RANSAC to estimate a planar homography from the first view to the second.

- **Platforms** — RDK X5, S100, S100P and S600 support both Python and C++.
- **Source** — VeRLab’s [XFeat repository](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) · [CVPR 2024 paper](https://arxiv.org/abs/2404.19174)

<a id="directory"></a>
## Directory

Use `main.py` or `run.sh` for the CLI, `cli.py` for options, `preprocessing.py` for encoding and `matching.py` for the API.

<a id="environment"></a>
## Environment

- **Board** — Use RDK OS with the board-only `hbm_runtime` and X5 DNN 1.24.5 or S series DNN/UCP 3.13.6.
- **Dependencies** — Python 3.10+, NumPy 1.23+ and OpenCV 4.6+.

```bash
sudo apt-get install python3-numpy python3-opencv
```

<a id="usage"></a>
## Usage

Start at the repository root with a [downloaded or locally compiled S100 model](../../model/README.md). The first run matches an image to itself. The second omits `--image1` to extract features only.

```bash
export D="$HOME/xfeat-work"
MODEL="$D/s100/compiled/xfeat_s100.hbm"
IMG=datasets/coco/assets/bus.jpg
bash samples/vision/xfeat/runtime/python/run.sh --target s100 --model-path "$MODEL" --image0 "$IMG" --image1 "$IMG" --output-dir "$D/pair"
bash samples/vision/xfeat/runtime/python/run.sh --model-path "$MODEL" --image0 "$IMG" --output-dir "$D/single"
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

<a id="results"></a>
## Results

Successful inference exits with code 0 and prints JSON with `model_sha256`. Files go to `--output-dir` unless you specify `--no-save`.

- **One image** — `features.json` contains original-pixel `keypoints`, reliability-weighted `scores` and 64-D `descriptors`.
- **Two images** — In `matches.json`, `indices` identifies each pair of feature rows. `points0` and `points1` give coordinates in the respective source images and `cosines` gives descriptor similarity.
- **Geometry** — `match_count` counts pairs, `inliers` marks the RANSAC inliers and `inlier_count` counts them. In `matches.png` green lines connect inliers and red lines connect outliers.

The 3×3 `homography` maps the first image to the second. With fewer than four matches or a failed fit, the matrix is `null` and all pairs remain available.

<a id="integration-example"></a>
## Integration

From the repository root, use a [downloaded or locally compiled S100 model](../../model/README.md) to match the sample image to itself.

```python
from pathlib import Path
import cv2
from samples.vision.xfeat.runtime.python.matching import XFeat, match

path = Path.home() / "xfeat-work/s100/compiled/xfeat_s100.hbm"
image = cv2.imread("datasets/coco/assets/bus.jpg")
model = XFeat(path, target="s100")
try:
    frame = model.predict(image)
    print(match(frame, frame)["match_count"])
finally:
    model.close()
```

<a id="stage-io"></a>
## Stage contracts

`predict` runs three stages in order.

1. `preprocess` resizes a uint8 BGR image `[H,W,3]` directly to 640×480, averages the channels and standardizes the grayscale image. It retains the original width and height.

   X5 takes 460800 packed NV12 bytes. S series boards take separate Y `[1,480,640,1]` and UV `[1,240,320,2]` arrays.

2. `infer` dequantizes as needed and copies three float32 NCHW arrays `[1,C,60,80]`. C is 64 for `feats`, 65 for `keypoints` and 1 for `reliability`.

3. `postprocess` returns independent float32 keypoints `[N,2]`, scores `[N]` and descriptors `[N,64]`.

The decoder works in model pixels until the last step.

- Apply a 65-way softmax per cell, drop the background channel and unpack the other 64 probabilities into an 8×8 patch.
- Keep 3×3 local maxima ≥0.05. Rank by probability times bilinearly sampled reliability, breaking ties by ascending y then x.
- Clamp `(p+0.5)/8−0.5` to the grid, sample descriptors bilinearly and L2-normalize them. Scale x and y independently to the source width and height.

MNN chooses the first index on ties. Matching time grows quadratically with `--max-kpts` when both images reach the limit.

Python computes similarities in 512×512 tiles. It recalculates candidate maxima in channel order for consistent ties and threshold comparisons. Set `OPENBLAS_NUM_THREADS=1` for multi-process evaluation.

<a id="troubleshooting"></a>
## Troubleshooting

- If detection fails, check the board ID, file suffix and compiler `march`.
- If `homography` is `null`, check that the images overlap in a textured region.
- Use one model per worker and call `close()` in `finally`.
