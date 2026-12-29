English | [简体中文](README_cn.md)

# OSNet Python feature extraction

<a id="overview"></a>
## Overview

Extract a 512-dimensional feature from one decoded RGB person crop. CLI artifact selection is separate from the model API.

<a id="directory"></a>
## Directory

main.py constructs the model and calls predict; cli.py handles options/input/output; matching.py owns all three numerical stages; run.sh forwards arguments.

<a id="environment"></a>
## Environment

- Python ≥3.10, NumPy, Pillow ≥9.1 and the board image's `hbm_runtime`. S100 also supports Pillow 9.0.1.
- X5 uses libdnn 1.24.5 and HBRT 3.15.55.0.
- S100/S100P use OS 4.0.5-Beta and S600 uses 5.1.0 with UCP/DNN 3.13.6 and HBRT 4.7.5.

For host checks, install the Python dependencies from the repository root.

```bash
python3 -m pip install -r samples/vision/osnet/requirements-host.txt
```

<a id="usage"></a>
## Usage

Run at repository root on X5 after preparing the matching BIN and --fixtures. Zero extra arguments use the first fixed crop; a user image can be selected explicitly. Exit 0 and a saved (512,) float32 feature indicate successful execution.

```bash
python3 samples/vision/osnet/runtime/python/main.py
python3 samples/vision/osnet/runtime/python/main.py --target x5 \
  --variant spatial-rgb-late8 --test-img /absolute/path/person_crop.jpg --output person.npy
python3 samples/vision/osnet/runtime/python/main.py --dry-run
```

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| --target | str | x5 | x5 / s100 / s100p / s600 / auto |
| --variant | str | spatial-rgb-late8 | Registered model variant |
| --model-path | Path | null | Registered BIN/HBM filename |
| --test-img | Path | null | Defaults to the first privately prepared fixture crop |
| --output | Path | feature.npy | NumPy feature file |
| --raw | bool | false | Disable L2 normalization |
| --dry-run | bool | false | Show selection without the SDK |
| --list-models | bool | false | List model identities without the SDK |

<a id="results"></a>
## Results

The API returns an owned NumPy float32 (512,) array. Default L2 normalization uses max(norm,1e-12); --raw leaves raw values. No softmax, class ID or detection box is returned. np.save adds .npy if the chosen name lacks it.

<a id="integration-example"></a>
## Integration example

Prerequisites: the prepared default BIN and images.dat. Run this complete snippet from repository root on X5:

```python
from pathlib import Path
from samples.vision.osnet.runtime.python.cli import read_image
from samples.vision.osnet.runtime.python.matching import OSNet, OSNetConfig

image = read_image()  # first crop from prepared test_data/fixture/images.dat
model = OSNet(OSNetConfig(
    Path("samples/vision/osnet/model/spatial-rgb-late8.bin"), target="x5"))
feature = model.predict(image)
prepared = model.preprocess(image)
raw = model.infer(prepared)
same_feature = model.postprocess(raw)
print(feature.shape, same_feature.shape)
```

<a id="stage-io"></a>
## Stage I/O

Pass a Pillow image or H×W×3 uint8 RGB array. Convert OpenCV BGR to RGB first. `preprocess` resizes the whole crop to 128×256 with Pillow bilinear filtering and returns a model/input mapping.

- X5 stores RGB minus 128 as int8 CHW planes viewed as `[1,256,128,3]` for the SDK.
- S-series uses float32 NCHW `[1,3,256,128]`. Divide by 255, subtract `[.485,.456,.406]` and divide by `[.229,.224,.225]` channel by channel.

`infer` returns the SDK model/output mapping. `postprocess` copies 512 finite float32 values and optionally L2-normalizes the vector.

<a id="troubleshooting"></a>
## Troubleshooting

- If `images.dat` is missing, pass `--test-img` or import a [private X5 bundle](../../model/README.md#preparation) with `--fixtures`.
- For a target or SHA-256 mismatch, match `--variant` to the board and registered model. `--target auto` checks the board but leaves the variant unchanged.
- For custom models, check the input layout and output dtype above before calling `OSNet` directly. See [S-series examples](../../evaluator/S_SERIES.md).
