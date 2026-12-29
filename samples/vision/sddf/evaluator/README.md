English | [简体中文](README_cn.md)

# SDDF accuracy and performance

<a id="dataset"></a>
## Dataset

- **Throughput** · Use the bundled [owl image](../test_data/owl.jpg) for both Runtime and C++ measurements.
- **Accuracy and Python/C++ comparison** · Download the [OVCOD-D test split](https://modelscope.cn/datasets/yifengzhan/OVCOD-D). Extract 4,354 images to `images/test/` and the annotations to `annotations/test.json` under the repository root. Keep class IDs 0–86 in order.

<a id="directory"></a>
## Directory

```text
evaluator/
├── benchmark.sh       # Runtime benchmark entry point
├── perf.py            # Runtime and C++ timing, clocks and temperature
├── evaluate.py        # X5 prediction and host scoring
├── profile_onnx.py    # ONNX parameters and convolution cost
├── results.yaml       # Published model metrics
└── measurements.json  # Per-model results and timing distributions
```

<a id="environment"></a>
## Environment

- **RDK X5** · Prepare the [Python runtime](../runtime/python/README.md), [C++ dependencies](../runtime/cpp/README.md#dependencies) and `hrt_model_exec`.
- **Scoring host** · Use Python 3.10 and run `python3 -m pip install numpy pycocotools lvis==0.5.3`.

<a id="command"></a>
## Commands

### 1. Prepare the model on X5

From the repository root, select S and keep the same shell for the board commands. For M or L, change both the variant and the BIN filename.

```bash
S=samples/vision/sddf
bash "$S/model/download.sh" --target x5 --variant s
BIN=$S/model/sddf-s-sf-glu-bpu.bin
```

### 2. Measure throughput on X5

Run the Runtime benchmark, then build and time the C++ pipeline. For a repeat run, choose a fresh directory for the third argument of `benchmark.sh` and for `perf.py --output`.

```bash
bash "$S/evaluator/benchmark.sh" "$BIN"
cmake -S "$S/runtime/cpp" -B "$S/runtime/cpp/build" -DTARGET_PLATFORM=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$S/runtime/cpp/build" -j4
python3 "$S/evaluator/perf.py" "$BIN" --cpp "$S/runtime/cpp/build/sddf"
```

| `perf.py` argument | Default | Meaning |
| --- | --- | --- |
| `model` | Required | Path to the X5 BIN |
| `--image` | `test_data/owl.jpg` | Image used for all frames |
| `--output` | `sddf-perf` | Parent of the run directories |
| `--frames` | `200` | Timed frames per run (≥ 2) |
| `--warmup` | `8` | Warmup frames (≥ 2) |
| `--cpp` | — | Path to `sddf` for C++ timing, otherwise use `hrt_model_exec perf` |

`benchmark.sh MODEL.bin [IMAGE] [RESULTS_DIR]` forwards the first three settings. With S, the single-stream C++ test takes about 15 seconds for 200 timed frames.

### 3. Compare the runtimes and predict on X5

[check_board.py](../tests/check_board.py) compiles [reference.cpp](../tests/reference.cpp) with the C++ detector and samples 100 evenly spaced images by default (`--count`). The `predict` command uses all 4,354 images.

```bash
python3 "$S/tests/check_board.py" --model "$BIN" --images images/test --annotations annotations/test.json --output parity.json
python3 "$S/evaluator/evaluate.py" predict --model "$BIN" --images images/test --annotations annotations/test.json --results predictions.jsonl.gz
```

### 4. Score predictions on the host

Copy `predictions.jsonl.gz` to the host repository root and use the same annotation file.

```bash
python3 samples/vision/sddf/evaluator/evaluate.py score --annotations annotations/test.json --results predictions.jsonl.gz
```

<a id="metrics"></a>
## Metrics

- **LVIS bbox AP** · PyTorch and BIN use the same test split. Scores range from 0 to 100. AP averages IoU thresholds 0.50–0.95 in steps of 0.05, while AP50 and AP75 use 0.50 and 0.75.
- **Box selection** · Keep scores above 0.001, apply per-class NMS at IoU 0.7 and retain up to 300 boxes per image.
- **Runtime** · Run `hrt_model_exec perf` with one or two submission threads on packed NV12. Warm up with 8 frames, then time 200 frames.
- **C++** · Warm up each stream with 8 frames. Time from decoded BGR through box decoding and NMS, with 200 frames on one stream or 100 per stream on two. FPS is total frames divided by shared wall time in seconds.

<a id="outputs"></a>
## Outputs

- `predictions.jsonl.gz` has one row per image. Scoring prints AP, AP50 and AP75 as JSON.
- `parity.json` reports one-to-one matches by class with IoU ≥ 0.99 and absolute score difference ≤ 0.001.
- `sddf-perf/{runtime1,runtime2,cpp1,cpp2}/` contains `raw.log` and `result.json` with timing, clock and temperature data. C++ also writes `frames.csv` and `timings.json`.

<a id="reference-results"></a>
## RDK X5 reference results

RDK OS 3.5.0 · DNN 1.24.5 · HBRT 3.15.55 · BPU 996 MHz · OpenCV 4.5.4 (C++, 8 threads)

| Size | Precision | PyTorch AP | BIN AP | Runtime 1 FPS | Runtime 2 FPS | C++ 1 FPS | C++ 2 FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | INT8 + INT16 | 48.64 | 46.21 | 21.61 | 23.07 | 13.21 | 23.16 |
| M | INT8 + INT16 | 54.61 | 50.76 | 15.30 | 16.01 | 10.57 | 15.94 |
| L | INT8 + INT16 | 57.33 | 56.25 | 10.58 | 10.92 | 7.81 | 10.87 |

Mean latency per frame and Python/C++ matches on the 100-image subset are shown below. See [measurements.json](measurements.json) for per-stage percentiles, AP and SHA-256 values, and [results.yaml](results.yaml) for the published metrics.

| Size | Runtime 1 (ms) | Runtime 2 (ms) | C++ 1 (ms) | C++ 2 (ms) | Matches / total boxes per language |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | 46.25 | 86.43 | 75.67 | 86.16 | 20,159 / 20,159 |
| M | 65.32 | 124.59 | 94.57 | 125.15 | 10,285 / 10,285 |
| L | 94.54 | 182.69 | 126.73 | 182.32 | 11,435 / 11,435 |

<a id="boundaries"></a>
## ONNX profiling

With ONNX installed in OpenExplorer, run from the repository root with the exported ONNX file. Parameters count initializer elements. Compute counts Conv MACs × 2 for one 640 × 640 image.

```bash
python3 samples/vision/sddf/evaluator/profile_onnx.py sddf-s-sf-glu-bpu.onnx
```
