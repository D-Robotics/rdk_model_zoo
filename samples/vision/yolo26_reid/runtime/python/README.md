English | [简体中文](README_cn.md)

# YOLO26 ReID · Python

<a id="overview"></a>
## Python inference

`Yolo26ReID` extracts a float64 unit vector of shape `(1, 512)` from one BGR person crop. All ten variants run on X5, S100, S100P and S600.

<a id="directory"></a>
## Directory structure

```text
python/
├── run.sh   # Launch main.py
├── main.py  # Read a crop, call predict and print the embedding
├── cli.py   # Parse options and select a board model
└── reid.py  # NV12 preprocessing, inference and normalization
```

<a id="environment"></a>
## Environment

Use the board's Python 3.10+ environment with `hbm_runtime`. Install NumPy and OpenCV 4.x if needed.

```bash
python3 -m pip install numpy 'opencv-python>=4,<5'
```

<a id="usage"></a>
## Usage

In `samples/vision/yolo26_reid/runtime/python`, preview the selection on your host or board. These commands run without the board SDK.

```bash
bash run.sh --help
bash run.sh --list-models
bash run.sh --target x5 --dry-run
```

On X5, download the default model and let `run.sh` detect the board. The last command prints the embedding without saving it.

```bash
bash ../../model/download.sh --target x5
bash run.sh
bash run.sh --target x5 --variant n --test-img ../../test_data/person.jpg --no-save
```

<a id="parameters"></a>
## Parameters

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Choose auto, x5, s100, s100p or s600 |
| `--variant` | str | `n` | Choose n, s, m, l, x, n-market, s-market, m-market, l-market or x-market |
| `--model-path` | Path | `null` | Local artifact override |
| `--test-img` | Path | `samples/vision/yolo26_reid/test_data/person.jpg` | Input BGR person crop |
| `--output` | Path | `result` | New output directory. For example, `--output crops` creates `crops/embedding.json`. |
| `--list-models` | flag | `false` | Print release URLs, hashes, sizes and paths and exit |
| `--dry-run` | flag | `false` | Resolve and print the target and path without loading the SDK |
| `--no-save` | flag | `false` | Disable directory and file output |
| `--resize-type` | int | `0` | Direct 448×448 stretch (only mode 0) |

`--list-models` shows all 40 models with `auto` or ten for a specific board. Each row includes the URL, SHA-256, byte count and local path.

<a id="results"></a>
## Results

A successful run exits with code 0. The CLI prints the board and model path first. The next line is the 512-value JSON array saved to `result/embedding.json` with a trailing newline.

Compare vectors from the same model using their dot product. See [retrieval accuracy and throughput](../../evaluator/README.md#reference-results).

<a id="integration-example"></a>
## Integration example

After downloading the X5 `n` model, run this example from the repository root. It extracts one vector with `predict` and repeats the operation stage by stage.

```python
import cv2
import numpy as np
from samples.vision.yolo26_reid.runtime.python.cli import ROOT, model_path
from samples.vision.yolo26_reid.runtime.python.reid import Yolo26ReID

image = cv2.imread(str(ROOT / "test_data/person.jpg"))
model = Yolo26ReID(model_path("x5", "n"), "x5", resize_type=0)
try:
    embedding = model.predict(image)
    print(embedding.shape, embedding.dtype, np.linalg.norm(embedding))

    inputs = model.preprocess(image)
    outputs = model.infer(inputs)
    staged = model.postprocess(outputs)
    print(embedding[0] @ staged[0])
finally:
    model.close()
```

<a id="stage-io"></a>
## Stage inputs and outputs

| Method | Input | Output |
| --- | --- | --- |
| `preprocess` | uint8 BGR `(H, W, 3)` | Bilinear stretch to 448×448, then uint8 NV12 in `{model_name: tensors}` |
| `infer` | Named NV12 tensors | Synchronous BPU result copied into `{model_name: {output_name: array}}` |
| `postprocess` | Raw feature tensor in the output mapping | Dequantize integers and L2-normalize in float64 to `(1, 512)` |

- **X5** One flat tensor holds 301,056 bytes, Y followed by interleaved UV. The graph supplies its name.
- **S series** Bind `y` and `uv` or `images_y` and `images_uv` with shapes `(1, 448, 448, 1)` and `(1, 224, 224, 2)`.
- **Output** One tensor shaped `(1, 512)`, `(1, 512, 1, 1)` or `(1, 1, 1, 512)`. Types are float32, int8, int16 and int32, plus uint8 on S boards. Integer outputs use one or 512 `SCALE` factors.

The arrays returned by `infer` and `predict` remain valid after another call or `close()`.

<a id="troubleshooting"></a>
## Troubleshooting

- **Missing file** Check `--test-img` and rerun the [model download](../../model/README.md#preparation) for your target.
- **Invalid descriptor** Check the NV12 layout, feature dimensions and quantization metadata against the table above.
- **Output directory already exists** Choose a new `--output` directory or add `--no-save`.
