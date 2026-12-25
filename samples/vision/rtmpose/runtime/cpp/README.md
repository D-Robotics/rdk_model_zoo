English | [简体中文](README_cn.md)

# RTMPose C++

<a id="overview"></a>
## Overview

Native C++17 top-down inference using DNN or UCP.

<a id="directory"></a>
## Directory

`inc/pose.hpp` defines the public API. `src/pose.cpp` owns SDK resources. `inc/cli.hpp` and `src/cli.cpp` implement options and output. `src/main.cpp` runs predictions via the binary selected by `run.sh`.

<a id="supported-boards"></a>
## Board builds

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="dependencies"></a>
## Dependencies

Use CMake ≥3.16, GCC 11+, OpenCV 4 development packages (`core`, `imgproc`, `imgcodecs`), X5 `dnn/hb_dnn.h` and libdnn 1.24.5 or S `hobot/dnn/hb_dnn.h`, `hobot/hb_ucp.h`, libdnn and libhbucp 3.13.6.

<a id="build"></a>
## Build

From the repository root on the board. Replace `x5` in the build path, `RDK_TARGET`, and `RTMPOSE_BIN` for S targets. Only X5 defines `RTMPOSE_X5`. Use explicit targets at configure time.

```bash
export D="$HOME/rtmpose-work"
cmake -S samples/vision/rtmpose/runtime/cpp -B "$D/cpp-x5" -DRDK_TARGET=x5 -DSDK_INCLUDE=/usr/include -DSDK_LIB=/usr/hobot/lib
cmake --build "$D/cpp-x5" -j2
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
```

<a id="run"></a>
## Run

From the repository root on S100/S100P/S600, fetch a verified model with [model/download.sh](../../model/README.md) (e.g. `$D/models/rtmpose_body_17_s100.hbm`). On X5, build locally with [conversion](../../conversion/README.md) and place the `.bin` at the path below. There is no zero-argument model selection. With required files only, defaults use auto detection and the full image.

```bash
export D="$HOME/rtmpose-work"
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/cpp/run.sh --image datasets/coco/assets/bus.jpg --model-path "$MODEL" --no-save
bash samples/vision/rtmpose/runtime/cpp/run.sh --target x5 --dry-run --bbox '[[48,390,245,905],[221,400,345,860]]'
```

```bash
export D="$HOME/rtmpose-work"
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/cpp/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

<a id="parameters"></a>
## Parameters

Use separate option and value tokens. `--list-models` lists this build target.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Detect board or select x5, s100, s100p, s600 |
| `--variant` | str | `body-17` | body-17, hand-21, wholebody-133 |
| `--model-path` | path | `null` | Required compiled file |
| `--image` | path | `null` | Required source image |
| `--bbox` | str | `null` | Full frame, xyxy CSV, nested JSON array or .json path |
| `--score-thres` | float | `0.3` | Draw peaks ≥ threshold in [0,1] |
| `--output-dir` | path | `outputs` | Destination for pose.png |
| `--no-save` | flag | `false` | Print only |
| `--list-models` | flag | `false` | List supported profiles for this build target |
| `--dry-run` | flag | `false` | Check arguments without inference |

<a id="interface-lifecycle"></a>
## API and lifetime

Construct `pose::RTMPose(path,target,variant)` per synchronous worker with a concrete board. `predict(bgr,box)` runs all stages. `Prepared`, `Heads` (K×2W and K×2H) and `Result` own storage beyond destruction. RAII releases tasks, buffers and the graph.

Each uint8 HWC BGR region expands by 1.25 about its center, preserving the target ratio with bilinear sampling and black padding. `preprocess` returns owned NV12 bytes and inverse affine geometry. X5 packs Y then UV. S uses Y [1,H,W,1] and UV [1,H/2,W/2,2]. `infer` validates named heads, applies SCALE to signed 16/32-bit data and returns owned float32 logits. X5 may append a singleton dimension. `postprocess` takes the first argmax, divides by two and applies the inverse in float64 before casting to float32. No softmax.

<a id="results-interpretation"></a>
## Results

Exit 0 prints JSON in box order, one `K × 3` array per ROI. The columns are unclipped source pixels x, y and the smaller of the two raw maxima. Scores can be negative or above one. The threshold only controls the yellow points in `pose.png`. Rendering rounds to nearest integer with ties to even. Errors exit nonzero.
