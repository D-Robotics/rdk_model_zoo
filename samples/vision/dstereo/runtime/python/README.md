English | [简体中文](README_cn.md)

# Python Runtime — DStereo

<a id="overview"></a>
## Python inference

Estimate source-resolution disparity, and optionally metric depth, from a rectified stereo pair on RDK X5, S100 and S600. [`DStereoEstimator`](depth.py) owns one validated SDK session for the selected target/variant and exposes the readable `preprocess → infer → postprocess` chain. On S600 with `v3.1`, the tested runtime leaves `HB_DNN_USER_DEFINED_L2M_SIZES` untouched and runs normally with the variable unset; no manual L2M configuration is required, and `report.json` records the captured environment value.

<a id="directory"></a>
## Directory structure

```text
python/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── cli.py  # Argument parser, model selection, colorization and result writer
├── depth.py  # DStereoEstimator, tensor binding, fusion and depth conversion
├── main.py  # Command-line entry: parse, load the pair, predict and save
└── run.sh  # Launcher that adds the repository root to PYTHONPATH
```

[`main.py`](main.py) stays thin: it parses arguments, reads the left/right BGR images, constructs [`DStereoEstimator`](depth.py), calls `predict` and always closes the estimator. [`cli.py`](cli.py) holds the parser, model resolution, calibration validation, Turbo preview and NPY/PNG/JSON output.

<a id="environment"></a>
## Environment

- Board: RDK X5 (RDK OS ≥ 3.5.0; tested on `x5-8g`, Ubuntu 22.04.5, hobot-dnn 3.0.4 / DNN Runtime 1.24.5), RDK S100 (tested on Ubuntu 22.04.5, hobot-dnn 4.0.5 / DNN Runtime 3.13.6), or RDK S600 (tested on `s600-64g`, RDK OS V5.1.0, hobot-dnn 5.1.0 / DNN Runtime 3.13.6). RDK S100P is not supported.
- Python: system Python 3.10; runtime dependencies are NumPy and OpenCV. The model downloader uses the Python standard library and shared repository utilities.
- Run inference on the target board with the image-provided `hbm_runtime`; it exists only in the board image and is imported lazily by the shared runtime helper. Host listing and dry-run need no board SDK.

<a id="usage"></a>
## Usage

From the repository root, prepare the matching artifact first (see [model preparation](../../model/README.md)), then run with no extra arguments or with an explicit selection:

```bash
# cwd: repository root
python3 samples/vision/dstereo/runtime/python/main.py
# output: exit 0; results in dstereo-results/ for the detected board and its
# auto variant (x5 -> v2.7, s100/s600 -> v3.1)

# cwd: repository root
python3 samples/vision/dstereo/runtime/python/main.py --target s100 --variant v3.1 \
  --output-dir dstereo-results \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# output: exit 0; disparity.npy, disparity_color.png, depth_m.npy, depth_mm.png, report.json
```

`--variant auto` (the default) resolves to `v2.7` on X5 and `v3.1` on S100/S600. `--fx` and `--baseline` are optional and must be supplied together as finite positive values; without them the CLI writes disparity outputs only. The default inputs are the bundled rectified pair. On a host without a board or artifact, inspect the matrix and selection without loading the SDK:

```bash
# cwd: repository root
python3 samples/vision/dstereo/runtime/python/main.py --list-models
python3 samples/vision/dstereo/runtime/python/main.py --target s100 --variant v3.1 --dry-run
# output: JSON matrix or resolved selection; exit 0, no SDK loaded
```

The convenience launcher `bash samples/vision/dstereo/runtime/python/run.sh <args>` sets `PYTHONPATH` to the repository root and forwards all arguments to `main.py`.

<a id="parameters"></a>
## Parameters

Every option below is defined by `build_parser` in [`cli.py`](cli.py); defaults match the parser exactly.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Execution board: `auto`, `x5`, `s100` or `s600`; must match the local board identity at execution |
| `--variant` | str | `auto` | Graph version: `auto`, `v2.4`, `v2.7` or `v3.1`; `auto` maps `x5` to `v2.7` and `s100`/`s600` to `v3.1` |
| `--model` | Path | `null` | Compiled BIN or HBM; when omitted, resolves to `samples/vision/dstereo/model/<selected filename>` and its extension must match the matrix format |
| `--left` | Path | `samples/vision/dstereo/test_data/left.png` | Rectified left frame decoded as uint8 BGR |
| `--right` | Path | `samples/vision/dstereo/test_data/right.png` | Rectified right frame matching the left geometry |
| `--output-dir` | Path | `dstereo-results` | Directory receiving result files; created if absent |
| `--fx` | float | `null` | Rectified focal length in original source pixels; required together with `--baseline` |
| `--baseline` | float | `null` | Stereo baseline in metres; required together with `--fx` |
| `--vis-max-disp` | float | `null` | Positive maximum in source pixels for the disparity color scale; default uses the current frame maximum |
| `--dry-run` | flag | `false` | Resolve selection and print its JSON metadata without inference |
| `--list-models` | flag | `false` | Print the supported matrix JSON and exit |

`x5 + v2.4`, `x5 + v3.1`, `s100/s600 + v2.7`, `v3.2`, `s100p` and unknown targets/variants fail during selection. The model extension must match the selected matrix row (`.bin` for X5, `.hbm` for S100/S600).

<a id="results"></a>
## Results

The CLI writes these files under `--output-dir`:

| File | Format and meaning |
| --- | --- |
| `disparity.npy` | float32 `(H, W)` source-pixel disparity; invalid or negative pixels are `0` |
| `disparity_color.png` | Turbo colormap preview of positive disparity; pixels with disparity `<= 0` are black |
| `depth_m.npy` | Optional float32 `(H, W)` depth in metres when both `--fx` and `--baseline` are supplied |
| `depth_mm.png` | Optional uint16 depth in millimetres, clipped to `0..65535` |
| `report.json` | JSON with `target`, `variant`, `fx`, `baseline`, model `sha256` and the captured `HB_DNN_USER_DEFINED_L2M_SIZES` value |

`depth_m` is computed as `fx * baseline / disparity` where disparity is positive and is `0` elsewhere. Very small positive disparities produce very large depth values: `depth_m.npy` keeps the raw float32 values while `depth_mm.png` clips to `0..65535` mm (65.535 m). Disparity and depth use the original rectified frame geometry, not the model output geometry. No latency or accuracy measurement is performed by this CLI.

<a id="integration-example"></a>
## Integration Example

Prerequisites: an artifact prepared per [model/README.md](../../model/README.md), OpenCV and NumPy importable, and a board matching the selected target. The calibration constants below match [`test_data/source.json`](../../test_data/source.json) for the bundled 1280×720 pair.

```python
from pathlib import Path

import cv2

from samples.vision.dstereo.runtime.python.depth import DStereoEstimator

model_path = Path("samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm")
left_path = Path("samples/vision/dstereo/test_data/left.png")
right_path = Path("samples/vision/dstereo/test_data/right.png")
fx = 507.53142614849384
baseline = 0.06554171017544054

left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
if left is None or right is None:
    raise FileNotFoundError(f"Could not read {left_path} or {right_path}")

estimator = DStereoEstimator(model_path, target="s100", variant="v3.1")
try:
    disparity, depth = estimator.predict(left, right, fx=fx, baseline=baseline)
finally:
    estimator.close()

print(disparity.shape, depth.shape if depth is not None else None)
```

Reuse one estimator for repeated predictions on the same board and model, and close it when done. Keep concurrent calls serialized per estimator, or use a separate estimator per worker.

<a id="stage-io"></a>
## Three-Stage I/O

- `preprocess(left, right)`: matching nonempty uint8 BGR `H×W×3` frames → `(tensors, size)` where `size` is the original `(width, height)`. Frames are resized with OpenCV `INTER_LINEAR` stretch to the matrix `input_size` and converted to NV12 uint8 planes. All five artifacts take NV12 input: X5 `v2.7` (`640×352`) takes two packed per-view inputs `infra1` and `infra2`; S100/S600 `v2.4` (`640×416`) takes four split Y/UV inputs `infra1_y`, `infra1_uv`, `infra2_y` and `infra2_uv`; S100/S600 `v3.1` (S100 `504×280`, S600 `560×308`) takes four split Y/UV inputs `img1_y`, `img1_uv`, `img2_y` and `img2_uv`. Split inputs are Y `(1, H, W, 1)` and interleaved UV `(1, H/2, W/2, 2)`. Tensor names, shapes, dtypes and quantization metadata are validated against the SDK graph.
- `infer(tensors)`: named physical tensor mapping → dict of owned raw arrays keyed by semantic output name. X5 `v2.7` returns `disp` `(1, 9, 88, 160)` (int32, per-channel SCALE metadata) and `spx` `(1, 9, 352, 640)` (int16, SCALE metadata). S100/S600 `v2.4` returns `disp` `(1, 9, 104, 160)` and `spx` `(1, 9, 416, 640)`, both unquantized float32; the S100 `initdisp` and `initspx` auxiliary outputs are ignored by the runtime. S100/S600 `v3.1` returns the single unquantized float32 `disp_pred` plane, shaped `(1, 320, 576)` on S100 and `(1, 352, 640)` on S600. Integer outputs stay as quantized raw values here and are dequantized in `postprocess`; float32 outputs are already unquantized. Output strides/capacity are checked before use; auxiliary graph outputs that are not semantic heads are not returned.
- `postprocess(outputs, size, fx=None, baseline=None)`: raw outputs + original size + optional calibration → `(disparity, depth)` float32 arrays at the original source size. Integer heads are dequantized with their validated SCALE metadata. `v2.4` and `v2.7` both fuse the nine coarse disparity candidates with the full-resolution weights by nine-channel weighted convex upsampling (`numpy.einsum`); `v3.1` uses the single `disp_pred` plane directly. Negative disparity is clamped to zero, then the plane is resized linearly to source size with disparity scaled by `source_width / plane_width`. Depth is `fx * baseline / disparity` where disparity is positive and `0` otherwise; `depth` is `None` without calibration.
- `predict(left, right, fx=None, baseline=None)`: validates the calibration pair and composes `preprocess → infer → postprocess` once.

<a id="troubleshooting"></a>
## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Local board mismatch`, `Target mismatch: requested s100, detected x5.` or `Local execution requires recognized board identity; an explicit target is not hardware evidence.` | The target was not resolved from the real board or disagrees with the detected board | Run on the matching board or select the correct `--target` |
| `Unsupported DStereo combination s100p v2.7` | Unsupported target or pair (`x5 + v2.4`, `x5 + v3.1`, `s100/s600 + v2.7`, `s100p`, `v3.2`) | Use one of the five supported pairs in the [support matrix](../../README.md#support-matrix) |
| `Provide finite positive fx and baseline together` or `error: Invalid visualization range` | Only one of `--fx`/`--baseline` was given, a calibration value is non-finite/non-positive, or `--vis-max-disp` is not positive | Supply both finite positive calibration values, or omit both; pass a positive `--vis-max-disp` |
| `Expected matching nonempty uint8 BGR images` | Left/right images differ in size or are not 3-channel uint8 | Use a rectified pair with identical geometry |
| `Wrong model extension` | `--model` suffix does not match the selected artifact format | Use `.bin` for X5 and `.hbm` for S100/S600 |
| `FileNotFoundError` printing the model path | Artifact not prepared | Run `bash samples/vision/dstereo/model/download.sh --target <target> --variant <variant>` per [model preparation](../../model/README.md), or pass an existing `--model` |
| `Unexpected output names or shapes`, `Missing or ambiguous input ...` or `Expected packed X5 or split S NV12 inputs` | Artifact metadata does not match the selected matrix row | Verify the target/variant pair and that the compiled graph matches `variants.json`; verify the artifact SHA-256 |
| `error: SHA-256 mismatch for ...` or `error: Size mismatch for ...` from `download.sh` | Incomplete/corrupted download or an artifact that differs from the recorded release file | Remove the file and re-run the downloader (or use `--force`); compare the digest with [model/README.md](../../model/README.md) |
| `error: Unsupported target 's100p' ...` or `error: Unsupported DStereo combination ...` from `download.sh` | Unsupported target/variant selection | Select one of the five supported target/variant pairs |
| `report.json` shows an unexpected `HB_DNN_USER_DEFINED_L2M_SIZES` value | The environment variable was set by the caller; neither runtime sets it automatically | Unset it for the validated default configuration, or record the intentional override in your deployment environment |
