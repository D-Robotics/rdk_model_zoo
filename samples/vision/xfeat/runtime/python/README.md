English | [简体中文](README_cn.md)

# XFeat Python runtime

<a id="overview"></a>
## Overview

[VerLab XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) extracts sparse 64-dimensional descriptors for SLAM and VO. Match two overlapping views with mutual nearest neighbors and estimate a planar homography using RANSAC. [CVPR 2024 paper](https://arxiv.org/abs/2404.19174).

<a id="directory"></a>
## Directory

Use `main.py` or `run.sh` for the CLI, `cli.py` for options, `preprocessing.py` for encoding and `matching.py` for the API.

<a id="environment"></a>
## Environment

Use a compatible RDK OS image with board-only `hbm_runtime` and X5 DNN 1.24.5 or S DNN/UCP 3.13.6. Use Python 3.10, NumPy 1.23+ and OpenCV 4.6+. Reserve several GB on the host for OE, intermediates and 3.69 MB per calibration image. MNN time grows quadratically with the point limit.

```bash
sudo apt-get install python3-numpy python3-opencv
```

<a id="usage"></a>
## Usage

From the repository root with a [local S100 model](../../model/README.md). Omit image1 for extraction.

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

Exit 0 prints JSON with the model SHA-256. Single input writes `features.json` with original pixel `keypoints`, reliability-weighted `scores` and 64-D `descriptors`. A pair writes `matches.json` with `indices`, `cosines`, `points0`, `points1`, `match_count`, `inliers`, `inlier_count` and a 3×3 `homography` from image0 to image1. Fewer than four correspondences or fit failure gives null. In `matches.png`, green marks inliers and red marks rejected matches.

<a id="integration-example"></a>
## Integration

From the repository root with a [local S100 model](../../model/README.md). Omit image1 for extraction.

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

For HWC BGR uint8 inputs, `preprocess` resizes to 640×480, standardizes channel means and returns packed NV12 (460800 bytes) or Y [1,480,640,1] and UV [1,240,320,2] plus original (width,height). `infer` copies and dequantizes float32 NCHW heads [1,C,60,80] for feats, keypoints and reliability (C=64,65,1). `postprocess` applies 65-way softmax, drops dustbin, unpacks 8×8 cells and retains 3×3 local maxima ≥0.05. Rank by probability × bilinear reliability, breaking ties by y then x. Sample descriptors at clamped (p+0.5)/8−0.5 and L2 normalize. Scale x and y directly to source size. Return owned float32 arrays [N,2], [N] and [N,64]. `predict` composes these stages. MNN takes the first index on ties.

Python scores 512×512 tiles with matrix multiplication and resums potential row and column winners in channel order to preserve tie and threshold semantics. Set `OPENBLAS_NUM_THREADS=1` for multi-process evaluation.

<a id="troubleshooting"></a>
## Troubleshooting

Check the board model and suffix if target detection fails. Use the compiled file for that specific march. Use textured overlapping views for a non-null fit. Close the session in finally and use one instance per worker.
