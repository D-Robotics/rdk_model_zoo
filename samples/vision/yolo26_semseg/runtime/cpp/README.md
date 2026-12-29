English | [简体中文](README_cn.md)

# YOLO26 SemSeg · C++17

<a id="overview"></a>
## C++ inference

Save ID maps or measure one or two independent pipelines.

<a id="directory"></a>
## Directory structure

```text
cpp/
├── inc/                    # Public interfaces in semseg.hpp and cli.hpp
├── src/                    # Entry point, CLI, model stages and private SDK backend
├── CMakeLists.txt          # Select the board SDK and build the executable
├── launcher.py             # Select the model and launch the native executable
└── run.sh                  # Forward arguments to launcher.py
```

<a id="supported-boards"></a>
## Supported boards

| Target | march | Variant | Runtime | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | Python / C++ | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | Python / C++ | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | Python / C++ | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | Python / C++ | nashp · .hbm |

<a id="dependencies"></a>
## Dependencies

CMake 3.16+, C++17, OpenCV 4.x, X5 libdnn or S libdnn and hbucp.

<a id="build"></a>
## Model preparation and build

Native builds use Python `resolve_target()` for `RDK_TARGET=auto`. Keep only the target board’s SDK on the compiler’s include path.

- X5 defines `RDK_EXPECT_X5` and requires `dnn/hb_sys.h`.
- S100, S100P and S600 define `RDK_EXPECT_UCP` and require `hb_ucp_sys.h`.

From this directory, [download the model](../../model/README.md) and build the executable. Cross builds require an explicit target and matching sysroot.

```bash
bash ../../model/download.sh --target x5
cmake -S . -B build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build build/x5 -j2
```

<a id="run"></a>
## Running and benchmarking

From this directory, `bash run.sh` uses the local board’s `n` model and writes `canvas.png`. The examples preview the command, build and run single-image inference, then measure dual-stream throughput.

```bash
bash run.sh --target x5 --dry-run
bash run.sh --target x5 --build --output canvas.png
bash run.sh --target x5 --benchmark --pipeline-streams 2 --warmup 20 --runs 200 --rounds 3 --json timing.json
```

<a id="parameters"></a>
## Parameters

`run.sh` reuses the existing executable by default. Pass `--build` to compile before running. The native executable takes `--key value` pairs.

- `--target` accepts `auto` (default), `x5`, `s100`, `s100p` or `s600`. Set a board explicitly for a host `--dry-run`.
- `--variant` accepts `n` (default), `s`, `m`, `l` or `x`. Use `--list-models` to inspect releases or `--model-path` to select a local file.
- `--test-img` defaults to `test_data/bus.jpg`. Single-image `--output` defaults to `canvas.png`. Choose a new filename.
- `--opencv-threads` accepts `all` (default, all online CPUs) or a positive count.

`--benchmark` defaults to one stream (`--pipeline-streams 1`) and also accepts two. Each stream warms up for 20 frames (`--warmup`) and measures 200 frames (`--runs`) in each of three rounds (`--rounds`).

`--json` selects a new report path. Reports go to stdout by default. `--no-save` disables file output and keeps benchmark JSON on stdout.

<a id="interface-lifecycle"></a>
## API, stages and resource lifetime

Each `Yolo26SemSeg` instance owns its SDK tensors until destruction. Use one instance per stream. `predict` calls three stages in order.

- `preprocess` converts a `CV_8UC3` BGR frame to Y and interleaved UV planes.
- `infer` returns an independent copy of the output bytes, strides and quantization parameters.
- `postprocess` returns a padded 640×640 `CV_8U` class map. Use `RawResult::transform` to map coordinates between the source and canvas.

<a id="results-interpretation"></a>
## Interpreting results

Single-image mode writes a 640×640 single-channel PNG with IDs 0–149, including padding. Compare it directly with `canvas.png` from Python.

The benchmark reports stage timings in milliseconds under `metrics_ms`. The `throughput_fps` field divides frames across all streams by elapsed seconds, excluding image I/O.

See the [reference results](../../evaluator/README.md#reference-results) for single- and dual-stream FPS and the Python and C++ mask comparison.
