English | [简体中文](README_cn.md)

# DStereo Python Runtime

<a id="overview"></a>
## Python Inference Overview

This directory provides the Python runtime for DStereo on RDK X5, S100, and S600. Given a rectified stereo pair, [`DStereoEstimator`](depth.py) predicts source-resolution disparity and optional metric depth through the `preprocess → infer → postprocess` pipeline.

<a id="directory"></a>
## Directory structure

```text
python/
├── README.md     # English guide
├── README_cn.md  # Chinese guide
├── main.py       # CLI entry: parse args, load pair, call predict(), save results
├── cli.py        # Argument parser, model resolution, colorization, and result writer
├── depth.py      # DStereoEstimator: NV12 preprocessing, BPU inference, disparity/depth decode
└── run.sh        # Launcher setting PYTHONPATH and forwarding arguments to main.py
```

<a id="environment"></a>
## Environment

- **Board & OS**: RDK X5 (RDK OS ≥ 3.5.0), RDK S100 (Ubuntu 22.04 with hobot-dnn 4.0.5), or RDK S600 (RDK OS V5.1.0). RDK S100P is not supported.
- **Python packages**: system Python 3.10, NumPy, and OpenCV.
- **Board SDK**: inference uses the board-provided `hbm_runtime`; host `--list-models` and `--dry-run` require no SDK.

<a id="usage"></a>
## Usage

Download the matching artifact per [model preparation](../../model/README.md), then run from the repository root:

```bash
# 1. Auto-detect local board and default variant (x5 -> v2.7, s100/s600 -> v3.1)
python3 samples/vision/dstereo/runtime/python/main.py

# 2. Explicit target, variant, and calibration (writes disparity + metric depth)
python3 samples/vision/dstereo/runtime/python/main.py \
  --target s100 --variant v3.1 \
  --output-dir dstereo-results \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# expect: exit 0; outputs saved under dstereo-results/
```

Convenience launcher and host inspection:

```bash
# Forward the same arguments via run.sh
bash samples/vision/dstereo/runtime/python/run.sh --target s100 --variant v3.1

# Inspect matrix or resolve paths on a host without a board
python3 samples/vision/dstereo/runtime/python/main.py --list-models
python3 samples/vision/dstereo/runtime/python/main.py --target s100 --variant v3.1 --dry-run
```

<a id="parameters"></a>
## Parameters

All options match `build_parser()` in [`cli.py`](cli.py):

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Execution board: `auto`, `x5`, `s100`, or `s600` |
| `--variant` | str | `auto` | Graph version: `auto`, `v2.4`, `v2.7`, or `v3.1` (`auto`: `x5→v2.7`, `s100/s600→v3.1`) |
| `--model` | Path | `null` | Explicit model path; resolves to `samples/vision/dstereo/model/<filename>` when omitted |
| `--left` | Path | `samples/vision/dstereo/test_data/left.png` | Rectified left uint8 BGR image |
| `--right` | Path | `samples/vision/dstereo/test_data/right.png` | Matching rectified right image |
| `--output-dir` | Path | `dstereo-results` | Output directory (created if missing) |
| `--fx` | float | `null` | Rectified focal length in source pixels (positive; pair with `--baseline`) |
| `--baseline` | float | `null` | Stereo baseline in metres (positive; pair with `--fx`) |
| `--vis-max-disp` | float | `null` | Positive color-scale max in pixels; defaults to current frame maximum |
| `--dry-run` | flag | `false` | Print resolved selection JSON without running inference |
| `--list-models` | flag | `false` | Print the five-row supported matrix JSON and exit |

<a id="results"></a>
## Results

Files written under `--output-dir` at original source resolution:

| File | Format and meaning |
| --- | --- |
| `disparity.npy` | float32 `(H, W)` source-pixel disparity; invalid/negative pixels set to `0` |
| `disparity_color.png` | Turbo colormap preview; disparity `<= 0` rendered black |
| `depth_m.npy` | Optional float32 `(H, W)` metric depth (`fx * baseline / disparity`) |
| `depth_mm.png` | Optional uint16 depth in millimetres, clipped to `0..65535` mm (65.535 m) |
| `report.json` | Target, variant, calibration, model SHA-256, and L2M environment metadata |

See [`evaluator/README.md`](../../evaluator/README.md#reference-results) for board latency benchmarks and Python–C++ parity measurements.

<a id="integration-example"></a>
## Integration Example

Prepare the model artifact first; the calibration values below match the bundled 1280×720 pair ([`test_data/source.json`](../../test_data/source.json)):

```python
from pathlib import Path
import cv2

from samples.vision.dstereo.runtime.python.depth import DStereoEstimator

model_path = Path("samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm")
left = cv2.imread("samples/vision/dstereo/test_data/left.png", cv2.IMREAD_COLOR)
right = cv2.imread("samples/vision/dstereo/test_data/right.png", cv2.IMREAD_COLOR)

estimator = DStereoEstimator(model_path, target="s100", variant="v3.1")
try:
    disparity, depth = estimator.predict(
        left, right, fx=507.53142614849384, baseline=0.06554171017544054
    )
finally:
    estimator.close()

print(disparity.shape, depth.shape if depth is not None else None)
```

Reuse one `DStereoEstimator` across repeated calls on a single thread and call `close()` when finished; create separate instances for concurrent threads.

<a id="stage-io"></a>
## Three-Stage I/O

| Stage | Input | Output | Summary |
| --- | --- | --- | --- |
| `preprocess(left, right)` | Matching uint8 BGR `(H, W, 3)` frames | `(tensors, (W, H))` | `INTER_LINEAR` resize to model input size and pack NV12 (2 packed inputs on X5, 4 split Y/UV inputs on S100/S600) |
| `infer(tensors)` | Physical input tensor dict | Owned semantic output dict | Execute BPU graph, validate shape/dtype/stride, ignore auxiliary outputs (`initdisp`/`initspx`) |
| `postprocess(outputs, size, fx, baseline)` | Raw heads, source size, optional calibration | `(disparity, depth)` float32 `(H, W)` | SCALE dequantization; 9-channel convex upsampling for `v2.4`/`v2.7` or direct `disp_pred` for `v3.1`; clamp negative pixels and scale to source pixels |
| `predict(left, right, fx, baseline)` | Stereo BGR pair and optional calibration | `(disparity, depth)` | Validate calibration and run all three stages sequentially |

Output tensor contracts by variant:

- **X5 `v2.7`**: `disp` `(1, 9, 88, 160)` int32 (per-channel SCALE) + `spx` `(1, 9, 352, 640)` int16 (SCALE).
- **S100 / S600 `v2.4`**: `disp` `(1, 9, 104, 160)` + `spx` `(1, 9, 416, 640)` (float32).
- **S100 / S600 `v3.1`**: single float32 `disp_pred` (`(1, 320, 576)` on S100, `(1, 352, 640)` on S600).

<a id="troubleshooting"></a>
## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Local board mismatch` / `Target mismatch` | `--target` disagrees with local board identity | Run on the matching board or pass the matching `--target` |
| `Unsupported DStereo combination` | Target/variant pair is not in the supported matrix | Choose one of the five pairs in the [support matrix](../../README.md#support-matrix) |
| `Provide finite positive fx and baseline together` | Only one calibration flag was set, or a value is non-positive | Provide both finite positive values, or omit both |
| `Wrong model extension` | Artifact suffix disagrees with platform format | Use `.bin` on X5 and `.hbm` on S100/S600 |
| `FileNotFoundError` | Model artifact has not been downloaded | Run `bash samples/vision/dstereo/model/download.sh --target <target> --variant <variant>` |
| `Expected matching nonempty uint8 BGR images` | Frame sizes differ or image decoding failed | Provide readable, equal-size rectified BGR images |
