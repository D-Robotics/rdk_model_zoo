English | [简体中文](README_cn.md)

# SDDF evaluation

<a id="dataset"></a>
## Dataset

Use [OVCOD-D](https://modelscope.cn/datasets/yifengzhan/OVCOD-D) with 4,354 test images under `images/test` and `annotations/test.json`. Category IDs are 0–86.

<a id="directory"></a>
## Directory

`evaluate.py` predicts and scores. `benchmark.sh` measures throughput. `results.yaml` records board measurements.

<a id="environment"></a>
## Environment

Use the [X5 runtime](../runtime/python/README.md) and `hrt_model_exec` on X5. On the host use Python 3.10, NumPy, pycocotools and `lvis==0.5.3`.

<a id="command"></a>
## Commands

On X5 from the repository root, run the following. The benchmark accepts a BIN, an optional image (default owl) and log directory (default `sddf-perf`).

```bash
S=samples/vision/sddf
BIN=$S/model/sddf-s-sf-glu-bpu.bin
bash "$S/evaluator/benchmark.sh" "$BIN"
cmake -S "$S/runtime/cpp" -B "$S/runtime/cpp/build" -DTARGET_PLATFORM=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$S/runtime/cpp/build" -j4
python3 "$S/evaluator/perf.py" "$BIN" --cpp "$S/runtime/cpp/build/sddf"
python3 "$S/tests/check_board.py" --model "$BIN" --images images/test --annotations annotations/test.json --output parity.json
python3 "$S/evaluator/evaluate.py" predict --model "$BIN" --images images/test --annotations annotations/test.json --results predictions.jsonl.gz
```

Copy the predictions to the host. Use the same test annotations.

```bash
python3 samples/vision/sddf/evaluator/evaluate.py score --annotations annotations/test.json --results predictions.jsonl.gz
```

<a id="metrics"></a>
## Protocol

Report LVIS bbox AP on a 0–100 scale over the same 4,354 OVCOD-D test images as PyTorch. Use a 0.001 score cutoff, 0.7 class-wise NMS IoU and at most 300 detections per image.

Use the bundled owl image. Warm up with 8 frames and run `hrt_model_exec perf` on 200 NV12 frames. The separate C++ test warms up each stream for 8 frames and times decoded BGR input through usable detections. Two streams process 100 frames each. Throughput divides total frames by shared wall time.

<a id="outputs"></a>
## Outputs

`predictions.jsonl.gz` has one row per image. Scoring prints AP, AP50 and AP75. The runtime1, runtime2, cpp1 and cpp2 subdirectories of `sddf-perf/` contain measurements and environmental records. C++ also writes per-frame CSV. Choose a fresh output path for repeat runs. `check_board.py` takes 100 evenly spaced images and matches same-class detections one to one at IoU ≥ 0.99 and score difference ≤ 0.001.

<a id="reference-results"></a>
## RDK X5 measurements

RDK OS 3.5.0 · DNN 1.24.5 · HBRT 3.15.55 · BPU 996 MHz · OpenCV 4.5.4 (C++, 8 threads)

| Size | Precision | PyTorch AP | BIN AP | Runtime 1 FPS | Runtime 2 FPS | C++ 1 FPS | C++ 2 FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S | INT8 + INT16 | 48.64 | 46.21 | 21.61 | 23.07 | 13.21 | 23.16 |
| M | INT8 + INT16 | 54.61 | 50.76 | 15.30 | 16.01 | 10.57 | 15.94 |
| L | INT8 + INT16 | 57.33 | 56.25 | 10.58 | 10.92 | 7.81 | 10.87 |

<a id="boundaries"></a>
## Interpretation

[Complete measurements](measurements.json) include SHA-256, AP, stage timings and percentiles for all three mixed-precision models. All 20,159, 10,285 and 11,435 detections matched across Python and C++ on the 100-image subsets for mixed S, M and L. Parameters count ONNX initializer elements. Compute counts Conv MACs × 2 at 640 × 640 for a single image. Run the following with ONNX in OpenExplorer.

```bash
python3 samples/vision/sddf/evaluator/profile_onnx.py sddf-s-sf-glu-bpu.onnx
```
