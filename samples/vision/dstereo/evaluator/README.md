English | [简体中文](README_cn.md)

# DStereo Performance & Parity Evaluation

This directory measures DStereo on-board latency and Python/C++ numerical parity, and records reference benchmark results across supported RDK boards.

<a id="dataset"></a>
## Evaluation Data

By default, benchmarking uses the bundled 1280×720 rectified stereo pair whose provenance and camera calibration are recorded in [`../test_data/source.json`](../test_data/source.json):

- Left image: [`../test_data/left.png`](../test_data/left.png)
- Right image: [`../test_data/right.png`](../test_data/right.png)

To benchmark on custom stereo frames, pass `--left` and `--right` with matching rectified images.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── benchmark.py  # Python latency benchmark and Python/C++ disparity parity checker
├── README.md     # English evaluation guide
└── README_cn.md  # Chinese evaluation guide
```

<a id="environment"></a>
## Environment

- **Execution host**: RDK X5 / S100 / S600 board (development hosts support `--dry-run` only).
- **Dependencies**: same as [`../runtime/python/README.md`](../runtime/python/README.md) (Python 3.10, NumPy, OpenCV, and board `hbm_runtime`).
- **Reused modules**: `DStereoEstimator` from `runtime/python/depth.py` and `select_model` from `runtime/python/cli.py`.
- **Pure BPU profiling**: board-installed `hrt_model_exec`.

<a id="command"></a>
## Evaluation Commands

### 1. Python End-to-End Latency Benchmark

Switch the CPU governor to `performance`, then run from the repository root:

```bash
# cwd: repository root
python3 samples/vision/dstereo/evaluator/benchmark.py \
  --target s100 --variant v3.1 --warmup 3 --runs 11 \
  --output-json dstereo-bench.json
# expect: JSON latency summary (median_ms / median_fps) in ~2 s
```

### 2. Python vs. C++ Parity Check

Generate `disparity.npy` with the C++ runtime first, then pass it via `--compare-npy`:

```bash
# cwd: repository root
python3 samples/vision/dstereo/evaluator/benchmark.py \
  --target s100 --variant v3.1 \
  --compare-npy dstereo-cpp-results/disparity.npy
# expect: JSON output including the parity section (max_abs_diff / mean_abs_diff / rmse)
```

### 3. Pure BPU Forward Latency (`hrt_model_exec perf`)

```bash
# cwd: repository root
hrt_model_exec perf \
  --model_file samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm \
  --thread_num 1 --frame_count 30
```

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Execution board: `auto`, `x5`, `s100`, `s600` |
| `--variant` | str | `auto` | Model version: `auto`, `v2.4`, `v2.7`, `v3.1` |
| `--model` | Path | `null` | Explicit model path; defaults to `model/<filename>` |
| `--left` | Path | `samples/vision/dstereo/test_data/left.png` | Rectified left image |
| `--right` | Path | `samples/vision/dstereo/test_data/right.png` | Rectified right image |
| `--fx` | float | `null` | Optional focal length in pixels (pair with `--baseline`) |
| `--baseline` | float | `null` | Optional stereo baseline in metres (pair with `--fx`) |
| `--warmup` | int | `3` | Untimed warmup iterations |
| `--runs` | int | `11` | Timed iterations |
| `--compare-npy` | Path | `null` | Optional reference `disparity.npy` for parity check |
| `--output-json` | Path | `null` | Optional output path for JSON report |
| `--dry-run` | flag | `false` | Resolve selection without loading the board SDK |

<a id="metrics"></a>
## Metrics

| Metric | Definition | Condition |
| --- | --- | --- |
| `median_ms` / `median_fps` | Median single-pair `predict()` latency and throughput | 3 warmups + 11 timed runs; includes pre/post-processing, excludes disk I/O |
| `HRT perf` | Average pure BPU inference latency | `hrt_model_exec perf --thread_num 1 --frame_count 30` |
| `max_abs_diff` | Max absolute pixel difference between Python and C++ disparity | Identical 1280×720 pair and model file, in source pixels (px) |

<a id="outputs"></a>
## Outputs

Prints formatted JSON to stdout and optionally saves it via `--output-json`:

```json
{
  "target": "s100",
  "variant": "v3.1",
  "input_resolution": [1280, 720],
  "latency": {
    "runs": 11,
    "median_ms": 98.41,
    "mean_ms": 98.62,
    "p95_ms": 99.10,
    "median_fps": 10.16
  },
  "parity": {
    "max_abs_diff": 0.0,
    "mean_abs_diff": 0.0,
    "rmse": 0.0
  }
}
```

<a id="reference-results"></a>
## Reference Results

Measured on the bundled 1280×720 stereo pair (`test_data/{left,right}.png`) with CPU governor set to `performance`:

| Board | OS & SDK Environment | Variant | Python Median | C++ Median | HRT `perf` | Py–C++ `max_abs_diff` |
| --- | --- | --- | --- | --- | --- | --- |
| RDK X5 (8 GB) | Ubuntu 22.04.5, hobot-dnn 3.0.4 / DNN Runtime 1.24.5 | `v2.7` (default) | 161.89 ms (6.18 FPS) | 114.71 ms (8.72 FPS) | 65.025 ms | 4.578e-5 px |
| RDK S100 | Ubuntu 22.04.5, hobot-dnn 4.0.5 / DNN Runtime 3.13.6 | `v2.4` | 37.56 ms (26.63 FPS) | 28.80 ms (34.72 FPS) | 14.157 ms | 4.578e-5 px |
| RDK S100 | Ubuntu 22.04.5, hobot-dnn 4.0.5 / DNN Runtime 3.13.6 | `v3.1` (default) | 98.41 ms (10.16 FPS) | 96.34 ms (10.38 FPS) | 89.647 ms | 0 px |
| RDK S600 (64 GB) | RDK OS V5.1.0, hobot-dnn 5.1.0 / DNN Runtime 3.13.6 | `v2.4` | 15.51 ms (64.47 FPS) | 17.53 ms (57.05 FPS) | 6.208 ms | 0 px |
| RDK S600 (64 GB) | RDK OS V5.1.0, hobot-dnn 5.1.0 / DNN Runtime 3.13.6 | `v3.1` (default) | 69.44 ms (14.40 FPS) | 68.03 ms (14.70 FPS) | 63.198 ms | 0 px |

<a id="boundaries"></a>
## Scope & Boundaries

- **Included**: single-pair end-to-end latency benchmarking, pure BPU profiling commands, and Python/C++ numerical parity checks.
- **Not included**: public stereo accuracy datasets (such as KITTI, Middlebury, or SceneFlow) and EPE/D1 scoring scripts. To evaluate accuracy on a labeled stereo dataset, load your rectified pairs and call `DStereoEstimator.predict()` per sample.
