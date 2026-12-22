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
