English | [简体中文](README_cn.md)

# YOLO26 SemSeg · Python

<a id="overview"></a>
## Python inference

Run NV12 inference and restore class IDs to the source image.

<a id="directory"></a>
## Directory structure

```text
python/
├── run.sh                  # Forward arguments to main.py
├── main.py                 # Load the model and predict one frame
├── cli.py                  # Parse arguments, select models and save PNGs
└── semseg.py               # Prepare NV12 inputs, run inference and decode class IDs
```

<a id="environment"></a>
## Environment

Use Python 3.10+, PyYAML, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and hbm_runtime.

<a id="usage"></a>
## Usage

Run from this directory. You can try the first two commands on a development host. On X5, use the last two to [download the model](../../model/README.md) and run the sample in a fresh `result` directory.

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
| `--list-models` | `false` | List release URLs, checksums and paths |
| `--dry-run` | `false` | Show the selected board and model path |
| `--no-save` | `false` | Disable writes |

`--target` accepts `auto`, `x5`, `s100`, `s100p` or `s600`. Choose `n/s/m/l/x` with `--variant`.

On a board, `bash run.sh` detects the target and uses model `n` with `test_data/bus.jpg`. Specify the target for a host preview.

<a id="results"></a>
## Results

`canvas.png` holds the 640×640 class map including padding. `labels.png` stores IDs 0–149 at source resolution. `overlay.png` blends class colors and the original image with equal weights.

<a id="integration-example"></a>
## Integration example

Run from the repository root on X5. The example calls `predict`, then processes the same frame in three stages so you can inspect intermediate results.

```python
import cv2
from samples.vision.yolo26_semseg.runtime.python.semseg import YOLO26SemSeg
from samples.vision.yolo26_semseg.runtime.python.cli import model_path, ROOT

model = YOLO26SemSeg(model_path("x5", "n"), "x5")
try:
    image = cv2.imread(str(ROOT / "test_data/bus.jpg"))
    result = model.predict(image)
    print(result.labels.shape)

    inputs, roi = model.preprocess(image)
    outputs = model.infer(inputs)
    result = model.postprocess(outputs, image, roi)
    print(result.canvas.shape)
finally:
    model.close()
```

<a id="stage-io"></a>
## Stage contracts

- `preprocess` scales the `uint8` BGR image proportionally, rounds dimensions up and centers it with padding value 114. X5 uses packed NV12 bytes and S boards use separate Y and UV planes.
- `infer` returns 1×150×80×80 or 1×80×80×150 logits in `float32` or SCALE-quantized form. Copy the raw tensor before another inference or closing the model if you need to retain it.
- `postprocess` dequantizes integer scores and upsamples each class with bilinear interpolation. Ties go to the lowest ID. It crops the padding and restores source dimensions with nearest-neighbor interpolation.

<a id="troubleshooting"></a>
## Troubleshooting

For binding errors verify the target, NV12 profile and quantization metadata. Choose a fresh output path.
