English | [简体中文](README_cn.md)

# YOLO26 SemSeg · Python

<a id="overview"></a>
## Python inference

Run NV12 inference and restore class IDs to the source image.

<a id="directory"></a>
## Directory structure

run.sh invokes main.py. cli.py selects the artifact and semseg.py implements the stages.

<a id="environment"></a>
## Environment

Use Python 3.10+, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and hbm_runtime.

<a id="usage"></a>
## Usage

Run from this directory after placing the matching compiled artifact under `../../model/<target>/` (see [model preparation](../../model/README.md)).

```bash
bash run.sh --help
bash run.sh --target x5 --dry-run
bash ../../model/download.sh --target x5
bash run.sh --target x5 --output result
```

<a id="parameters"></a>
## Parameters

| Option | Default | Meaning |
|---|---|---|
| `--target` | `auto` | Board identity |
| `--variant` | `n` | Model size |
| `--model-path` | `null` | Local override |
| `--test-img` | `samples/vision/yolo26_semseg/test_data/bus.jpg` | Input image |
| `--output` | `result` | New directory |
| `--list-models` | `false` | Show manual paths |
| `--dry-run` | `false` | Resolve only |
| `--no-save` | `false` | Disable writes |

`--target auto|x5|s100|s100p|s600` · `--variant n|s|m|l|x` · `--model-path PATH` · `--test-img PATH` · `--list-models` · `--dry-run` · `--no-save`

Defaults are auto, n and test_data/bus.jpg. Use an explicit target for host inspection. --output selects a new directory (default result).

<a id="results"></a>
## Results

canvas.png contains zero-based IDs, labels.png restores the original size, and overlay.png blends the colors with the source.

<a id="integration-example"></a>
## Integration example

From the repository root on X5

```python
import cv2
from samples.vision.yolo26_semseg.runtime.python.semseg import YOLO26SemSeg
from samples.vision.yolo26_semseg.runtime.python.cli import model_path, ROOT

model = YOLO26SemSeg(model_path("x5", "n"), "x5")
try:
    image = cv2.imread(str(ROOT / "test_data/bus.jpg"))
    inputs, roi = model.preprocess(image)
    outputs = model.infer(inputs)
    result = model.postprocess(outputs, image, roi)
    print(result.canvas.shape)
finally:
    model.close()
```

<a id="stage-io"></a>
## Stage contracts

preprocess uses ceil rounding and centered 114 padding. infer consumes packed X5 or split S NV12. postprocess accepts float32 or SCALE 1×150×80×80 / 1×80×80×150 logits, resizes each channel linearly and keeps the first maximum. predict combines these calls.

<a id="troubleshooting"></a>
## Troubleshooting

For binding errors verify the target, NV12 profile and quantization metadata. Choose a fresh output path.
