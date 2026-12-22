English | [简体中文](README_cn.md)

# YOLO26 SemSeg · C++17

<a id="overview"></a>
## C++ inference

Save ID maps or measure one or two independent pipelines.

<a id="directory"></a>
## Directory structure

inc/ exposes semseg.hpp, cli.hpp and backend.hpp. src/ implements the stages, CLI, SDK and main. run.sh uses launcher.py.

<a id="supported-boards"></a>
## Supported boards and validation

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | manual | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | manual | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | manual | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | manual | nashp · .hbm |

<a id="dependencies"></a>
## Dependencies

CMake 3.16+, C++17, OpenCV 4.x, X5 libdnn or S libdnn and hbucp.

<a id="build"></a>
## Model preparation and build

Native `RDK_TARGET=auto` calls Python `resolve_target()`. X5 sets `RDK_EXPECT_X5` and requires `dnn/hb_sys.h`. S100, S100P and S600 set `RDK_EXPECT_UCP` and require `hb_ucp_sys.h`. The header probe rejects both stacks visible, neither visible or a mismatch with the target.

Run from this directory. Cross builds require an explicit target and matching sysroot.

```bash
bash ../../model/download.sh --target x5
cmake -S . -B build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build build/x5 -j2
```

<a id="run"></a>
## Run or inspect without execution

```bash
bash run.sh --target x5 --dry-run
bash run.sh --target x5 --build --output canvas.png
bash run.sh --target x5 --benchmark --pipeline-streams 2 --warmup 20 --runs 200 --rounds 3 --json timing.json
```

<a id="parameters"></a>
## Parameters

Use `--build` to compile explicitly. The default reuses the built executable. Native options use `--key value`. Set `--opencv-threads all` (default) or a positive count.

`--target auto|x5|s100|s100p|s600` · `--variant n|s|m|l|x` · `--model-path PATH` · `--test-img PATH` · `--list-models` · `--dry-run` · `--no-save`

Defaults are auto, n and test_data/bus.jpg. Use an explicit target for host inspection. --output defaults to canvas.png. Benchmark defaults are one stream, 20 warmups, 200 runs per stream and three rounds. --no-save directs timing JSON to stdout.

Optional benchmark flags `--runtime-source-sha256` and `--executable-sha256` record caller-supplied digests of 64 hexadecimal digits.

<a id="interface-lifecycle"></a>
## API, stages and resource lifetime

Each Yolo26SemSeg owns SDK tensors until destruction. preprocess takes CV_8UC3, infer returns owned bytes plus strides and scales, postprocess returns CV_8U. predict runs all stages.

<a id="results-interpretation"></a>
## Results and verification limits

PNG IDs are 0–149 at 640×640. JSON reports milliseconds per stage and aggregate frames per wall-clock second, excluding image I/O.

At frozen commit `b3b4d222`, we reran the 100-image Python/C++ pixel comparison and the one- and two-stream benchmarks (Runtime and C++ end-to-end) for all 20/20 combinations. Every comparison found zero differing pixels.

- **9/20 full ADE20K runs** (S100, S100P and S600 × `m/l/x`) used the frozen evaluator to measure accuracy on all 2,000 images.
- **11/20 full ADE20K results** (X5 × `n/s/m/l/x` and S100, S100P and S600 × `n/s`) come from earlier board runs. Each artifact's SHA-256 matches the selected artifact exactly. Those runs used the same 2,000 validation images, 584,497,884 valid pixels, 150×150 confusion matrix and decoding steps (letterbox, bilinear upsampling, argmax) as `b3b4d222`. The 100-image checks at that commit confirmed pixel parity for all 11 combinations.

Runtime shows median FPS over three runs with 1/2 submission threads. C++ shows aggregate FPS for 1/2 streams from in-memory BGR to class IDs, excluding file I/O. CPU and BPU governors used performance mode. Temperatures span all thermal zones sampled before and after runs.

| YOLO26 | Platform | Runtime FPS (1 / 2) | C++ FPS (1 / 2) | CPU / BPU (MHz) | Temperature (°C) |
|---|---|---|---|---|---|
| n | X5 | 108.81 / 172.72 | 14.18 / 27.35 | 1500 / 996 | 50.72–55.60 |
| n | S100 | 864.93 / 1131.16 | 63.52 / 73.76 | 1500 / 1000 | 50.24–54.83 |
| n | S100P | 1081.20 / 1452.93 | 82.76 / 96.83 | 2000 / 1500 | 47.67–55.02 |
| n | S600 | 1564.66 / 2475.00 | 134.72 / 235.87 | 2100 / 1500 | 42.84–48.91 |
| s | X5 | 63.24 / 80.40 | 15.78 / 27.52 | 1500 / 996 | 50.86–55.16 |
| s | S100 | 515.41 / 603.15 | 59.36 / 68.82 | 1500 / 1000 | 49.50–55.02 |
| s | S100P | 699.10 / 831.43 | 78.27 / 91.17 | 2000 / 1500 | 47.67–55.75 |
| s | S600 | 993.98 / 1304.68 | 127.54 / 226.65 | 2100 / 1500 | 43.22–50.58 |
| m | X5 | 31.33 / 35.05 | 12.72 / 24.37 | 1500 / 996 | 52.62–58.34 |
| m | S100 | 233.41 / 250.20 | 51.82 / 64.64 | 1500 / 1000 | 49.69–56.49 |
| m | S100P | 318.25 / 344.94 | 67.70 / 85.44 | 2000 / 1500 | 46.94–55.94 |
| m | S600 | 461.02 / 519.24 | 111.34 / 211.72 | 2100 / 1500 | 42.28–52.99 |
| l | X5 | 23.78 / 25.96 | 11.23 / 21.66 | 1500 / 996 | 55.45–60.19 |
| l | S100 | 186.74 / 198.03 | 49.61 / 65.49 | 1500 / 1000 | 51.16–58.52 |
| l | S100P | 258.18 / 275.71 | 66.02 / 84.30 | 2000 / 1500 | 46.94–55.94 |
| l | S600 | 373.44 / 411.14 | 105.32 / 202.22 | 2100 / 1500 | 42.10–52.99 |
| x | X5 | 11.64 / 12.13 | 6.88 / 12.20 | 1500 / 996 | 56.87–62.39 |
| x | S100 | 97.07 / 100.41 | 39.63 / 71.38 | 1500 / 1000 | 50.24–58.50 |
| x | S100P | 136.40 / 141.39 | 53.50 / 92.47 | 2000 / 1500 | 46.94–58.69 |
| x | S600 | 183.02 / 191.59 | 81.72 / 159.31 | 2100 / 1500 | 42.66–54.66 |
