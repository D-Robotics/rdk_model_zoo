English | [简体中文](README_cn.md)

# DStereo (Stereo Depth Estimation)

<a id="overview"></a>
## Overview

DStereo is D-Robotics' stereo depth estimation model. Given a rectified stereo image pair, it predicts source-resolution disparity and optionally converts positive disparities into metric depth when camera calibration is provided.

- **Core task**: stereo disparity estimation, color visualization, and optional metric depth conversion
- **Supported boards**: RDK X5 (`v2.7`), RDK S100 / S600 (`v2.4`, `v3.1`)
- **Runtimes**: both Python and native C++ on-board implementations
- **Upstream source**: precompiled artifacts from [`D-Robotics/hobot_stereonet`](https://github.com/D-Robotics/hobot_stereonet/tree/ddaa5d14c18e6004e84461fc6e43805007b01ef0/model); sample image provenance in [`test_data/source.json`](test_data/source.json)

<a id="directory"></a>
## Directory structure

```text
dstereo/
├── model/               # Variant matrix, verified downloader, and SHA-256 records
├── runtime/
│   ├── python/          # Python CLI, DStereoEstimator class, and launcher
│   └── cpp/             # C++ runtime sources, CMake build, and launcher
├── evaluator/           # On-board latency benchmark, parity check, and benchmark table
├── test_data/           # Bundled 1280×720 rectified stereo pair and sample previews
├── tests/               # Offline host unit tests and fake-SDK C++ contract tests
├── README.md            # English guide
└── README_cn.md         # Chinese guide
```

<a id="support-matrix"></a>
## Support Matrix

| Board | Variant | Runtime | Precompiled Artifact | Model Input |
| --- | --- | --- | --- | --- |
| `x5` | `v2.7` (default) | Python / C++ | `DStereoV2.7_int16.bin` | NV12 `640×352` |
| `s100` | `v2.4` | Python / C++ | `S100_DStereoV2.4_416x640.hbm` | split NV12 `640×416` |
| `s100` | `v3.1` (default) | Python / C++ | `S100_DStereoV3.1.0_320x576_mix.hbm` | split NV12 `504×280` |
| `s600` | `v2.4` | Python / C++ | `S600_DStereoV2.4_640x416.hbm` | split NV12 `640×416` |
| `s600` | `v3.1` (default) | Python / C++ | `S600_DStereoV3.1.0_352x640.hbm` | split NV12 `560×308` |

`--variant auto` resolves to `v2.7` on `x5` and `v3.1` on `s100`/`s600`. See [`model/variants.json`](model/variants.json) for full tensor geometry.

<a id="prerequisites"></a>
## Prerequisites

- **Board & OS**: RDK X5 (RDK OS ≥ 3.5.0), RDK S100 (Ubuntu 22.04 with hobot-dnn 4.0.5), or RDK S600 (RDK OS V5.1.0). RDK S100P is not supported.
- **Python**: system Python 3.10, NumPy, OpenCV, and board-provided `hbm_runtime`.
- **C++**: C++17 compiler, CMake ≥ 3.16, OpenCV, and board DNN/UCP SDK.
- **Artifact**: download the matching precompiled model (9.6 MB–350.5 MB per file).

<a id="quickstart"></a>
## Quick Start

From the repository root, download the model and run the bundled 1280×720 stereo pair (example for RDK S100 `v3.1`):

```bash
# 1. Download the matching artifact (verifies size and SHA-256)
bash samples/vision/dstereo/model/download.sh --target s100 --variant v3.1

# 2. Run Python inference (pass --fx and --baseline for metric depth)
python3 samples/vision/dstereo/runtime/python/main.py \
  --target s100 --variant v3.1 \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# expect: exit 0; output files saved under dstereo-results/
```

Convenience launcher and host inspection:

- `bash samples/vision/dstereo/runtime/python/run.sh --target s100 --variant v3.1` forwards the same flags; omitting `--fx` and `--baseline` writes disparity outputs only.
- On a development host without a board, use `--list-models` or `--dry-run` to inspect selections without loading the SDK.

<a id="expected-results"></a>
## Expected Results

A successful run writes source-resolution outputs under `--output-dir` (default `dstereo-results/`):

- `disparity.npy`: float32 `(H, W)` source-pixel disparity (negative/invalid pixels set to `0`).
- `disparity_color.png`: Turbo colormap preview of disparity.
- `depth_m.npy` / `depth_mm.png`: optional float32 metric depth (metres) and uint16 depth (millimetres, clipped at 65.535 m) when `--fx` and `--baseline` are provided.
- `report.json`: target, variant, SHA-256 digest, and calibration metadata.

Sample visualizations produced on board for the bundled 1280×720 stereo pair (`test_data/left.png`, `test_data/right.png`):

![RDK X5 v2.7 disparity result](test_data/result_x5_v2_7.png)

*RDK X5 (`v2.7`) disparity preview.*

![RDK S100 v3.1 disparity result](test_data/result_s100_v3_1.png)

*RDK S100 (`v3.1`) disparity preview.*

![RDK S600 v3.1 disparity result](test_data/result_s600_v3_1.png)

*RDK S600 (`v3.1`) disparity preview.*

See [`evaluator/README.md`](evaluator/README.md#reference-results) for full multi-board latency benchmarks (Python / C++ / HRT `perf`), Python–C++ parity results, and profiling commands.

<a id="entry-points"></a>
## Entry Points

- Model preparation: [`model/README.md`](model/README.md) — artifact matrix, downloader script, and SHA-256 digests.
- Python runtime: [`runtime/python/README.md`](runtime/python/README.md) — CLI parameters, outputs, and Python API integration.
- C++ runtime: [`runtime/cpp/README.md`](runtime/cpp/README.md) — CMake build, run flags, and C++ lifecycle guide.
- Evaluation: [`evaluator/README.md`](evaluator/README.md) — latency benchmark script, parity check, and multi-board results.
- Conversion: not included — this sample ships official precompiled TROS binaries only, without training or export recipes.

<a id="license"></a>
## License

Sample code is licensed under the repository [Apache-2.0 License](../../../LICENSE). Precompiled models and sample inputs follow the upstream terms of [`D-Robotics/hobot_stereonet`](https://github.com/D-Robotics/hobot_stereonet) and [`test_data/source.json`](test_data/source.json).
