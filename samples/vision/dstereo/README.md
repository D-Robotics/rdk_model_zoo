English | [简体中文](README_cn.md)

# DStereo (Stereo Depth Estimation)

<a id="overview"></a>
## Overview

DStereo is D-Robotics' self-developed stereo depth estimation algorithm. Given a rectified left/right image pair it predicts disparity at the original image resolution, and converts disparity to metric depth when the true camera calibration is supplied. The sample delivers the five official precompiled TROS DStereo models (source `D-Robotics/hobot_stereonet@ddaa5d14`) with Python and C++ runtimes only; it intentionally does not include training or quantization tutorials, a `conversion/` directory or an `evaluator/` directory.

The input left and right images must already be epipolar-rectified and share the same resolution. Metric depth conversion requires a real, positive focal length `--fx` (source pixels) and baseline `--baseline` (metres) for the specific camera pair; without them the runtimes return source-pixel disparity only. In the tested S600 `v3.1` environment both runtimes run with `HB_DNN_USER_DEFINED_L2M_SIZES` unset; no manual L2M configuration is required, and the captured value is written to `report.json`.

Sources: DStereo is developed by D-Robotics; the compiled artifacts come from [`D-Robotics/hobot_stereonet`](https://github.com/D-Robotics/hobot_stereonet/tree/ddaa5d14c18e6004e84461fc6e43805007b01ef0/model). The provenance and calibration record of the bundled rectified test pair is [`test_data/source.json`](test_data/source.json).

<a id="directory"></a>
## Directory structure

```text
dstereo/
├── model/               # Artifact matrix, downloader, release manifests and checksum records
├── runtime/
│   ├── python/          # Python inference CLI, estimator, launcher and docs
│   └── cpp/             # C++ inference, board backends, CMake build and docs
├── test_data/           # Rectified left/right pair, calibration record and board result images
├── tests/               # Offline host tests for CLI, stages, assets and C++ ABI
├── README.md            # English instructions
└── README_cn.md         # Chinese instructions
```

There is no `conversion/` or `evaluator/` directory in this sample. Both runtimes read the supported matrix from [`model/variants.json`](model/variants.json); `.bin` and `.hbm` artifacts are never committed.

<a id="support-matrix"></a>
## Support Matrix

| Target | Variant | Language | Artifact and output geometry |
| --- | --- | --- | --- |
| x5 | v2.7 (default) | Python / C++ | `DStereoV2.7_int16.bin`; NV12 `640×352` → `disp[1,9,88,160]` + `spx[1,9,352,640]`; RDK X5, RDK OS ≥ 3.5.0, tested hobot-dnn 3.0.4 / DNN Runtime 1.24.5 |
| s100 | v2.4 | Python / C++ | `S100_DStereoV2.4_416x640.hbm`; split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]`; S100 image, tested hobot-dnn 4.0.5 / DNN Runtime 3.13.6 |
| s100 | v3.1 (default) | Python / C++ | `S100_DStereoV3.1.0_320x576_mix.hbm`; split NV12 `504×280` → `disp_pred[1,320,576]`; S100 image, tested hobot-dnn 4.0.5 / DNN Runtime 3.13.6 |
| s600 | v2.4 | Python / C++ | `S600_DStereoV2.4_640x416.hbm`; split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]`; S600 image, tested hobot-dnn 5.1.0 / DNN Runtime 3.13.6 |
| s600 | v3.1 (default) | Python / C++ | `S600_DStereoV3.1.0_352x640.hbm`; split NV12 `560×308` → `disp_pred[1,352,640]`; S600 image, tested hobot-dnn 5.1.0 / DNN Runtime 3.13.6 |

`--variant auto` (and the downloader's `--variant auto`) maps `x5` to `v2.7` and `s100`/`s600` to `v3.1`. The combinations `x5 + v2.4`, `x5 + v3.1`, `s100 + v2.7`, `s600 + v2.7`, variant `v3.2` and target `s100p` are not supported and are explicitly rejected by the downloader and both runtimes. The exact input/output geometry is recorded in [`model/variants.json`](model/variants.json).

<a id="prerequisites"></a>
## Prerequisites

- Board: RDK X5 with RDK OS ≥ 3.5.0 (tested on `x5-8g`, Ubuntu 22.04.5, hobot-dnn 3.0.4 / DNN Runtime 1.24.5); RDK S100 (tested on Ubuntu 22.04.5, hobot-dnn 4.0.5 / DNN Runtime 3.13.6); RDK S600 (tested on `s600-64g`, RDK OS V5.1.0, hobot-dnn 5.1.0 / DNN Runtime 3.13.6). RDK S100P is not supported.
- Python: system Python 3.10 with NumPy and OpenCV. The model downloader uses the Python standard library and shared repository utilities. `hbm_runtime` exists only in the board image and is imported lazily.
- C++: C++17 compiler, CMake ≥ 3.16, OpenCV `core`/`imgproc`/`imgcodecs`, and the matching board SDK (`libdnn` on X5; `libdnn` + `libhbucp` on S100/S600).
- Model artifact: download the matching target/variant artifact in advance (9.6 MB–350.5 MB per file; see [Quick Start](#quickstart) and [model preparation](model/README.md)).

<a id="quickstart"></a>
## Quick Start

From the repository root, prepare the S100 `v3.1` artifact and run inference with the bundled rectified pair:

```bash
# cwd: repository root
bash samples/vision/dstereo/model/download.sh --target s100 --variant v3.1
# expect: samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm
# with 158795616 bytes and SHA-256 059e85714888775cc1bb5f198cbac71d9c809eb1cc8a2823aba5257f2595cd78 verified

# cwd: repository root
python3 samples/vision/dstereo/runtime/python/main.py --target s100 --variant v3.1 \
  --output-dir dstereo-results \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# expect: exit 0; dstereo-results/disparity.npy, disparity_color.png,
# depth_m.npy, depth_mm.png and report.json
```

Omit `--target`/`--variant` or pass `--target auto --variant auto` to select the local board and its default variant (`x5` → `v2.7`, `s100`/`s600` → `v3.1`); `--target all --variant all` prepares all five artifacts. The calibration values above are the focal length and baseline recorded for the bundled 1280×720 test pair in [`test_data/source.json`](test_data/source.json). Substitute the real calibration of your own rectified camera pair. Omit `--fx` and `--baseline` together to write disparity files only. The convenience launcher `bash samples/vision/dstereo/runtime/python/run.sh --target s100 --variant v3.1 --fx 507.53142614849384 --baseline 0.06554171017544054` forwards the same arguments from the repository root. On a host without a board or artifact, `python3 samples/vision/dstereo/runtime/python/main.py --list-models` and `--dry-run` inspect the matrix without loading the SDK.

<a id="expected-results"></a>
## Expected Results

A successful run exits `0` and writes source-resolution results under `--output-dir` (default `dstereo-results`):

- `disparity.npy`: float32 `(H, W)` disparity in source pixels; the bundled 1280×720 pair yields shape `(720, 1280)`, and invalid or negative pixels are `0`.
- `disparity_color.png`: Turbo colormap preview with invalid pixels black.
- With both `--fx` and `--baseline`: `depth_m.npy` (float32 metres) and `depth_mm.png` (uint16 millimetres clipped to `0..65535`).
- `report.json`: target, variant, calibration values, model SHA-256 and the captured `HB_DNN_USER_DEFINED_L2M_SIZES` value.

The bundled inputs are the rectified pair [`test_data/left.png`](test_data/left.png) and [`test_data/right.png`](test_data/right.png), 1280×720 each. Board-recovered visualizations from the same input pair:

![RDK X5 v2.7 disparity](test_data/result_x5_v2_7.png)

*RDK X5 + `v2.7`: `disparity_color.png` from the bundled 1280×720 pair.*

![RDK S100 v3.1 disparity](test_data/result_s100_v3_1.png)

*RDK S100 + `v3.1`: `disparity_color.png` from the bundled 1280×720 pair.*

![RDK S600 v3.1 disparity](test_data/result_s600_v3_1.png)

*RDK S600 + `v3.1`: `disparity_color.png` from the bundled 1280×720 pair.*

### Board latency measurements

Measurement conditions: fixed 1280×720 pair `test_data/{left,right}.png`; Python and C++ values are the median of 11 `predict()` calls after 3 warm-up calls with CPU governor `performance`; HRT values are the average over 30 frames from single-threaded `hrt_model_exec perf`. These numbers measure single-pair model execution latency and do not represent video pipeline throughput or dataset accuracy. `max_abs_diff` is the maximum absolute source-pixel disparity difference between the Python and C++ outputs.

| Board | Environment | Variant | Python | C++ | HRT `perf` | Py–C++ `max_abs_diff` |
| --- | --- | --- | --- | --- | --- | --- |
| RDK X5 (`x5-8g`) | Ubuntu 22.04.5, hobot-dnn 3.0.4 / DNN Runtime 1.24.5 | `v2.7` (default) | 161.89 ms (6.18 FPS) | 114.71 ms (8.72 FPS) | 65.025 ms | 4.578e-5 px |
| RDK S100 (`s100`) | Ubuntu 22.04.5, hobot-dnn 4.0.5 / DNN Runtime 3.13.6 | `v2.4` | 37.56 ms (26.63 FPS) | 28.80 ms (34.72 FPS) | 14.157 ms | 4.578e-5 px |
| RDK S100 (`s100`) | Ubuntu 22.04.5, hobot-dnn 4.0.5 / DNN Runtime 3.13.6 | `v3.1` (default) | 98.41 ms (10.16 FPS) | 96.34 ms (10.38 FPS) | 89.647 ms | 0 px |
| RDK S600 (`s600-64g`) | RDK OS V5.1.0, hobot-dnn 5.1.0 / DNN Runtime 3.13.6 | `v2.4` | 15.51 ms (64.47 FPS) | 17.53 ms (57.05 FPS) | 6.208 ms | 0 px |
| RDK S600 (`s600-64g`) | RDK OS V5.1.0, hobot-dnn 5.1.0 / DNN Runtime 3.13.6 | `v3.1` (default) | 69.44 ms (14.40 FPS) | 68.03 ms (14.70 FPS) | 63.198 ms | 0 px |

On S600 `v3.1`, both runtimes were also verified after clearing `HB_DNN_USER_DEFINED_L2M_SIZES`; the environment variable is not required to be set manually.

### Depth range behavior

Metric depth is computed as `fx * baseline / disparity` only where disparity is positive. Very small positive disparities (for example residual background disparity near the far range) therefore produce a long tail of very large depth values: `depth_m.npy` keeps the raw float32 metres, while `depth_mm.png` clips the 16-bit millimetre image to `0..65535` mm (65.535 m). Invalid or negative disparity pixels are set to `0` and yield depth `0`; downstream consumers should filter or saturate the depth tail according to their application.

<a id="entry-points"></a>
## Entry Points

- Model preparation: [`model/README.md`](model/README.md) — supported artifact matrix, verified downloader, real URLs and SHA-256 checksums.
- Python runtime: [`runtime/python/README.md`](runtime/python/README.md) — CLI, parameters, result files and estimator API.
- C++ runtime: [`runtime/cpp/README.md`](runtime/cpp/README.md) — board backends, build, run and C++ API lifecycle.
- Conversion: not included — the sample ships precompiled official DStereo artifacts only and provides no export, quantization, calibration or training recipe.
- Evaluation: not included — the sample provides neither an evaluation dataset recipe nor accuracy/performance benchmark scripts.

<a id="license"></a>
## License

Sample code uses the repository [Apache-2.0 license](../../../LICENSE). The DStereo model artifacts and algorithm are official D-Robotics deliverables; no separate public license is declared in this repository, and use is subject to the terms of the official release. The bundled test pair retains the terms of its source record in [`test_data/source.json`](test_data/source.json).
