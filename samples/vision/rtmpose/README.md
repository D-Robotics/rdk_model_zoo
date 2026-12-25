English | [简体中文](README_cn.md)

# RTMPose top-down pose

<a id="overview"></a>
## Overview

[MMPose RTMPose](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose) estimates landmarks inside a supplied hand or person box. SimCC predicts independent horizontal and vertical logits. Supply one box per subject.

<a id="directory"></a>
## Directory

`conversion/` exports and compiles graphs. `model/` provides downloads and local build instructions. `runtime/{python,cpp}/` runs one graph. `test_data/` describes example regions. `evaluator/` compares model pairs. `tests/` covers offline behavior. `NOTICE` records OpenMMLab attribution.

<a id="support-matrix"></a>
## Targets and profiles

Python and C++ implement all combinations below. Build X5 locally. S100, S100P and S600 each have three [verified downloads](model/README.md). See [paired AP](evaluator/README.md#reference-results) and [performance](tests/README.md#performance).

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="prerequisites"></a>
## Prerequisites

Python 3.10, NumPy 1.23, OpenCV 4.6 and image-provided `hbm_runtime`. Use X5 DNN 1.24.5 or S UCP/DNN 3.13.6 with a compatible RDK OS image. Use OE 1.2.8 for X5 or 3.7.0 for S. Budget several GB for dependencies, intermediate graphs and calibration. Memory use grows with crop count.

<a id="quickstart"></a>
## Quick start

### S100 / S100P / S600

From the repository root on an S board, set `TARGET` to `s100`, `s100p` or `s600`. Use the same target and variant for download and inference.

```bash
export D="$HOME/rtmpose-work"
export TARGET=s100
python3 -m pip install PyYAML
bash samples/vision/rtmpose/model/download.sh --target "$TARGET" --variant body-17 --output-dir "$D/models"
export MODEL="$D/models/rtmpose_body_17_${TARGET}.hbm"
```

```bash
bash samples/vision/rtmpose/runtime/python/run.sh --target "$TARGET" --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

### X5

Run each block from the repository root. On an x86 Linux host with Python 3.10 use a fresh export environment. Keep `D` outside the checkout.

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
export PYTHONPATH="$PWD"
```

```bash
python3 -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install numpy==1.23.5 onnx==1.15.0 onnxruntime==1.19.0 opencv-python==4.6.0.66 mmengine==0.10.7 mmcv==2.1.0 mmdet==3.3.0 xtcocotools==1.14.3 mmpose==1.3.2 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html
```

```bash
python3 -m samples.vision.rtmpose.conversion.export --target x5 --variant body-17 --output-dir "$D/export"
```

Use these nine crops only for an INT8 smoke build. For accuracy tests, follow the [evaluation recipe](evaluator/README.md) with representative crops and `--activation-int16`. Use independent representative subjects for deployment.

```bash
mkdir -p "$D/people"
python3 - "$D/people" <<'END'
import cv2, sys
from pathlib import Path
im = cv2.imread('datasets/coco/assets/bus.jpg')
for i,(x,y,r,b) in enumerate([(48,390,245,905),(221,400,345,860),(667,375,809,878)]):
    for j in range(3):
        crop = im[y-j*10:b+j*10,x-j*6:r+j*6]
        assert cv2.imwrite(str(Path(sys.argv[1])/f'{i}-{j}.png'), crop)
END
```

In X5 OE 1.2.8 mount the repository and the same workspace, repeat the environment block with the mounted path, then compile in the original OE Python environment.

```bash
python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/export" --images "$D/people" --output-dir "$D/build"
sha256sum "$D/build/compiled/rtmpose_body_17_x5.bin"
```

Copy the compiled file to the same relative path under `D` on X5 and compare its SHA-256 before running.

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

<a id="expected-results"></a>
## Expected results

Exit 0 prints a `1 × 17 × 3` JSON array (one `17 × 3` `[x,y,score]` table per input box) and writes `$D/results/pose.png`. Inspect the person at the left of the bus.

<a id="entry-points"></a>
## Entry points

[Weights and compilation](conversion/README.md) · [Artifacts](model/README.md) · [Python](runtime/python/README.md) · [C++](runtime/cpp/README.md) · [Evaluation](evaluator/README.md) · [Example](test_data/README.md) · [Tests](tests/README.md)

<a id="license"></a>
## License

Sample code follows [Apache-2.0](../../../LICENSE). See [NOTICE](NOTICE) for OpenMMLab attribution. Check upstream checkpoint and training dataset terms separately before redistribution.
