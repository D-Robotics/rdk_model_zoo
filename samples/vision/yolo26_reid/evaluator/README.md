English | [简体中文](README_cn.md)

# YOLO26 ReID evaluation

<a id="dataset"></a>
## Dataset

Download [Market-1501-v15.09.15](https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view) under its dataset terms and point `MARKET1501_ROOT` at the extracted directory.

Archive MD5 is `65005ab7d12ec1c44de4eeafe813e68a`. Check the JPEG counts before evaluation.

| Directory | Images | Use |
| --- | ---: | --- |
| `bounding_box_train/` | 12,936 | Source of the 32 calibration crops |
| `query/` | 3,368 | Queries |
| `bounding_box_test/` | 15,913 | Gallery after filtering `-1_*` |

```bash
ROOT="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
set -- "$ROOT"/query/*.jpg
test "$#" -eq 3368 || exit 1
valid=0
for f in "$ROOT"/bounding_box_test/*.jpg; do
  case "$(basename "$f")" in -1_*) ;; *) valid=$((valid + 1)) ;; esac
done
test "$valid" -eq 15913 || exit 1
test "$(find "$ROOT/bounding_box_train" -maxdepth 1 -name '*.jpg' | wc -l)" -eq 12936 || exit 1
```

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── eval_yolo_reid.py  # Retrieval (evaluate) and Python/C++ comparison (parity)
├── README.md
└── README_cn.md
```

The evaluator uses the [OSNet Market-1501 metrics](../../osnet/evaluator/metrics.py) to parse `<pid>_c<camera>...` filenames and rank gallery images.

<a id="environment"></a>
## Environment

- **Common dependencies** Python 3.10+, NumPy and OpenCV 4.x. Allow about 40 MB per full feature matrix in addition to the dataset.
- **CPU** Install ONNX Runtime and [export the FP32 graph](../conversion/README.md#export) for the target board.
- **Board** Use the RDK image with `hbm_runtime` and [download the matching model](../model/README.md#preparation). Build the [C++ executable](../runtime/cpp/README.md#build) for parity and timing.

<a id="command"></a>
## Commands

Run from `samples/vision/yolo26_reid/evaluator`. Use a new output directory for each run.

### 1. FP32 baseline on the host

```bash
ROOT="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
WORK_DIR="${WORK_DIR:-$HOME/yolo26_reid_work}"
python3 eval_yolo_reid.py evaluate --backend onnx --dataset "$ROOT" \
  --model "$WORK_DIR/onnx/yolo26n-reid_op11.onnx" --output-dir "$WORK_DIR/eval-n-onnx"
```

### 2. Retrieval and Python/C++ comparison on X5

```bash
ROOT="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
WORK_DIR="${WORK_DIR:-$HOME/yolo26_reid_work}"
MODEL=../model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
CPP=../runtime/cpp/build/x5/yolo26_reid
python3 eval_yolo_reid.py evaluate --backend x5 --dataset "$ROOT" \
  --model "$MODEL" --output-dir "$WORK_DIR/eval-n-x5"
python3 eval_yolo_reid.py parity --backend x5 --dataset "$ROOT" \
  --model "$MODEL" --cpp "$CPP" --output-dir "$WORK_DIR/parity-n-x5"
```

| Argument | Mode | Default | Value |
|---|---|---|---|
| `--dataset` | evaluate, parity | required | Market-1501 root containing `query` and `bounding_box_test` |
| `--model` | evaluate, parity | required | Matching `.onnx`, `.bin` or `.hbm` artifact |
| `--output-dir` | evaluate, parity | required | New output directory |
| `--backend` | evaluate | `onnx` | `onnx`, `x5`, `s100`, `s100p` or `s600` |
| `--backend` | parity | required | `x5`, `s100`, `s100p` or `s600` |
| `--batch-size` | evaluate, parity | `100` | Images between feature flushes (positive integer) |
| `--ort-threads` | evaluate | `null` (4) | Positive ONNX Runtime intra-op thread count for `--backend onnx` |
| `--cpp` | parity | required | Native `yolo26_reid` executable |
| `--min-cosine` | parity | `0.999999` | Minimum accepted per-row cosine similarity (-1 to 1) |

A full run reads 19,281 images, saves features and ranks the gallery for each query. Use the `Captured` counter to estimate extraction time. The parity check starts the native executable once per crop.

### 3. Single- and dual-stream throughput

On X5, keep `MODEL` and `CPP` from step 2. Run `hrt_model_exec perf` for BPU throughput and use the bundled crop for the C++ pipeline.

```bash
for streams in 1 2; do
  hrt_model_exec perf --model_file "$MODEL" --thread_num "$streams"
  "$CPP" --model-path "$MODEL" --test-img ../test_data/person.jpg \
    --benchmark --pipeline-streams "$streams" --warmup 20 --runs 200 --rounds 3 \
    --json "timing-$streams.json"
done
```

<a id="metrics"></a>
## Metrics

The evaluator sorts filenames and excludes PID `-1`. For each query it removes same-person, same-camera entries and skips queries without a cross-camera match. It ranks L2-normalized features by squared Euclidean distance with a stable sort and no reranking.

| Metric | Calculation |
| --- | --- |
| Rank-1 | Fraction of valid queries whose first result has the correct identity |
| mAP | Average precision at all correct ranks per query, then average over valid queries |
| `min_cosine` / `mean_cosine` | Minimum and mean dot product of Python and C++ vectors renormalized in float64 for the first 100 sorted queries |
| HRT FPS | Board runtime throughput from `hrt_model_exec` |
| C++ E2E FPS | Total timed frames across streams divided by elapsed seconds, from decoded BGR in memory to unit vector, excluding file I/O |

<a id="outputs"></a>
## Outputs

Each subcommand prints the scores and saves files under `--output-dir`.

| Mode | Feature files | Key fields in `metrics.json` |
| --- | --- | --- |
| `evaluate` | `features.npy` · float32 `(19281, 512)`, queries first | `rank1_percent`, `mAP_percent`, `valid_queries`, `samples`, `normalized`, `distance`, `reranking`, `ort_threads` (ONNX) |
| `parity` | `features.npy` (Python), `cpp.npy` (C++), both float64 `(100, 512)` | `min_cosine`, `mean_cosine`, `min_cosine_threshold`, `status`, `cpp_sha256`, `paths` |

- Both reports include the model and dataset SHA-256, backend, runtime version, input size and query/gallery counts. The dataset hash covers ordered relative paths and file digests.
- `parity` writes `status` as `passed` or `failed`. If `min_cosine` falls below `--min-cosine`, it saves the report and exits with code 1.
- The timing loop writes `timing-1.json` and `timing-2.json` in the current directory. See [C++ timing fields](../runtime/cpp/README.md#results-interpretation).

<a id="reference-results"></a>
## Reference results

### Market-1501 retrieval and Python/C++ similarity

Both the MSMT17-trained and Market-1501 fine-tuned (`-market`) models use the same 3,368 queries and 15,913 gallery images. FP32 refers to the ONNX graph used to compile each board model.

The mAP drop is FP32 minus board mAP in percentage points (pp). Across the 40 combinations it ranges from -0.89 to +4.83 pp, below the 5.0 pp limit. The lowest Python/C++ cosine similarity is 0.9999999999999994.

| Variant | Platform | FP32 Rank-1 (%) | FP32 mAP (%) | Board Rank-1 (%) | Board mAP (%) | mAP drop (pp) | 100-crop min cosine |
|---|---|---|---|---|---|---|---|
| yolo26n-reid | X5 | 37.95 | 15.89 | 36.37 | 15.09 | +0.81 | 0.9999999999999996 |
| yolo26n-reid | S100 | 37.95 | 15.89 | 36.46 | 15.32 | +0.57 | 0.9999999999999996 |
| yolo26n-reid | S100P | 37.95 | 15.89 | 36.46 | 15.32 | +0.57 | 0.9999999999999996 |
| yolo26n-reid | S600 | 37.95 | 15.89 | 36.82 | 15.44 | +0.45 | 0.9999999999999996 |
| yolo26n-reid-market | X5 | 86.88 | 68.71 | 85.21 | 65.63 | +3.08 | 0.9999999999999996 |
| yolo26n-reid-market | S100 | 86.88 | 68.71 | 83.73 | 63.88 | +4.83 | 0.9999999999999996 |
| yolo26n-reid-market | S100P | 86.88 | 68.71 | 83.73 | 63.88 | +4.83 | 0.9999999999999996 |
| yolo26n-reid-market | S600 | 86.88 | 68.71 | 83.94 | 63.94 | +4.77 | 0.9999999999999994 |
| yolo26s-reid | X5 | 37.92 | 15.79 | 38.00 | 16.28 | -0.49 | 0.9999999999999996 |
| yolo26s-reid | S100 | 37.92 | 15.79 | 38.00 | 16.52 | -0.73 | 0.9999999999999996 |
| yolo26s-reid | S100P | 37.92 | 15.79 | 38.00 | 16.52 | -0.73 | 0.9999999999999996 |
| yolo26s-reid | S600 | 37.92 | 15.79 | 38.24 | 16.52 | -0.73 | 0.9999999999999994 |
| yolo26s-reid-market | X5 | 89.55 | 73.97 | 87.92 | 71.17 | +2.80 | 0.9999999999999996 |
| yolo26s-reid-market | S100 | 89.55 | 73.97 | 87.83 | 70.92 | +3.05 | 0.9999999999999996 |
| yolo26s-reid-market | S100P | 89.55 | 73.97 | 87.83 | 70.92 | +3.05 | 0.9999999999999996 |
| yolo26s-reid-market | S600 | 89.55 | 73.97 | 87.80 | 70.90 | +3.07 | 0.9999999999999996 |
| yolo26m-reid | X5 | 35.63 | 15.44 | 35.60 | 15.60 | -0.16 | 0.9999999999999994 |
| yolo26m-reid | S100 | 35.63 | 15.44 | 36.02 | 15.79 | -0.35 | 0.9999999999999996 |
| yolo26m-reid | S100P | 35.63 | 15.44 | 36.02 | 15.79 | -0.35 | 0.9999999999999996 |
| yolo26m-reid | S600 | 35.63 | 15.44 | 35.66 | 15.76 | -0.32 | 0.9999999999999996 |
| yolo26m-reid-market | X5 | 90.17 | 75.37 | 88.78 | 71.16 | +4.20 | 0.9999999999999996 |
| yolo26m-reid-market | S100 | 90.17 | 75.37 | 88.15 | 70.59 | +4.78 | 0.9999999999999996 |
| yolo26m-reid-market | S100P | 90.17 | 75.37 | 88.15 | 70.59 | +4.78 | 0.9999999999999996 |
| yolo26m-reid-market | S600 | 90.17 | 75.37 | 87.68 | 70.58 | +4.79 | 0.9999999999999996 |
| yolo26l-reid | X5 | 44.27 | 20.50 | 44.83 | 20.61 | -0.12 | 0.9999999999999996 |
| yolo26l-reid | S100 | 44.27 | 20.50 | 44.09 | 20.59 | -0.10 | 0.9999999999999996 |
| yolo26l-reid | S100P | 44.27 | 20.50 | 44.09 | 20.59 | -0.10 | 0.9999999999999996 |
| yolo26l-reid | S600 | 44.27 | 20.50 | 44.15 | 20.59 | -0.10 | 0.9999999999999996 |
| yolo26l-reid-market | X5 | 91.60 | 78.41 | 91.24 | 77.08 | +1.33 | 0.9999999999999996 |
| yolo26l-reid-market | S100 | 91.60 | 78.41 | 91.12 | 76.98 | +1.43 | 0.9999999999999996 |
| yolo26l-reid-market | S100P | 91.60 | 78.41 | 91.12 | 76.98 | +1.43 | 0.9999999999999996 |
| yolo26l-reid-market | S600 | 91.60 | 78.41 | 91.30 | 77.00 | +1.41 | 0.9999999999999996 |
| yolo26x-reid | X5 | 38.54 | 17.45 | 38.60 | 17.87 | -0.42 | 0.9999999999999996 |
| yolo26x-reid | S100 | 38.54 | 17.45 | 39.58 | 18.33 | -0.89 | 0.9999999999999996 |
| yolo26x-reid | S100P | 38.54 | 17.45 | 39.58 | 18.33 | -0.89 | 0.9999999999999996 |
| yolo26x-reid | S600 | 38.54 | 17.45 | 39.43 | 18.27 | -0.82 | 0.9999999999999996 |
| yolo26x-reid-market | X5 | 90.50 | 76.41 | 90.11 | 75.17 | +1.25 | 0.9999999999999996 |
| yolo26x-reid-market | S100 | 90.50 | 76.41 | 89.58 | 74.97 | +1.44 | 0.9999999999999994 |
| yolo26x-reid-market | S100P | 90.50 | 76.41 | 89.58 | 74.97 | +1.44 | 0.9999999999999994 |
| yolo26x-reid-market | S600 | 90.50 | 76.41 | 89.52 | 74.94 | +1.47 | 0.9999999999999996 |

### Throughput by board and variant

Each FPS pair lists one stream followed by two streams. CPU and BPU frequencies come from sysfs during the run. Temperatures cover all thermal zones sampled before and after each run.

| Variant | Platform | HRT FPS (1 / 2) | C++ E2E FPS (1 / 2) | CPU / BPU (MHz) | Temperature (°C) |
|---|---|---|---|---|---|
| yolo26n-reid | X5 | 235.01 / 252.16 | 156.00 / 252.66 | 1500 / 996 | 47.93–53.84 |
| yolo26n-reid | S100 | 1627.38 / 2991.41 | 651.25 / 923.72 | 1500 / 1000 | 48.03–51.88 |
| yolo26n-reid | S100P | 2076.50 / 3623.78 | 799.50 / 1246.14 | 2000 / 1500 | 45.47–50.60 |
| yolo26n-reid | S600 | 2356.68 / 4123.54 | 880.27 / 1508.00 | 2100 / 1500 | 41.64–44.64 |
| yolo26n-reid-market | X5 | 233.12 / 250.43 | 155.38 / 250.87 | 1500 / 996 | 52.43–55.99 |
| yolo26n-reid-market | S100 | 1757.14 / 3204.72 | 635.91 / 966.47 | 1500 / 1000 | 48.03–51.88 |
| yolo26n-reid-market | S100P | 2162.75 / 3639.61 | 824.22 / 1269.32 | 2000 / 1500 | 41.79–47.85 |
| yolo26n-reid-market | S600 | 2415.40 / 4357.01 | 897.05 / 1528.73 | 2100 / 1500 | 41.46–44.27 |
| yolo26s-reid | X5 | 127.87 / 132.87 | 100.10 / 132.87 | 1500 / 996 | 52.43–56.33 |
| yolo26s-reid | S100 | 1033.82 / 1441.71 | 522.94 / 969.67 | 1500 / 1000 | 48.03–51.15 |
| yolo26s-reid | S100P | 1333.16 / 1920.93 | 662.26 / 1228.58 | 2000 / 1500 | 43.26–49.13 |
| yolo26s-reid | S600 | 1613.48 / 2634.04 | 766.90 / 1412.47 | 2100 / 1500 | 41.64–44.64 |
| yolo26s-reid-market | X5 | 126.57 / 131.47 | 99.38 / 131.46 | 1500 / 996 | 52.82–56.53 |
| yolo26s-reid-market | S100 | 1075.78 / 1550.77 | 538.60 / 994.01 | 1500 / 1000 | 47.30–51.15 |
| yolo26s-reid-market | S100P | 1363.91 / 2030.42 | 668.99 / 1245.17 | 2000 / 1500 | 42.53–48.40 |
| yolo26s-reid-market | S600 | 1741.55 / 2971.99 | 792.27 / 1446.82 | 2100 / 1500 | 40.91–44.17 |
| yolo26m-reid | X5 | 71.98 / 73.57 | 62.30 / 73.45 | 1500 / 996 | 53.40–57.36 |
| yolo26m-reid | S100 | 541.60 / 637.12 | 361.23 / 635.70 | 1500 / 1000 | 47.30–51.70 |
| yolo26m-reid | S100P | 711.71 / 860.84 | 466.33 / 856.56 | 2000 / 1500 | 45.47–50.60 |
| yolo26m-reid | S600 | 990.49 / 1292.59 | 581.53 / 1125.09 | 2100 / 1500 | 39.81–43.33 |
| yolo26m-reid-market | X5 | 72.21 / 73.84 | 62.47 / 73.70 | 1500 / 996 | 50.81–56.04 |
| yolo26m-reid-market | S100 | 558.49 / 661.48 | 366.49 / 655.75 | 1500 / 1000 | 45.83–49.68 |
| yolo26m-reid-market | S100P | 733.34 / 895.05 | 469.41 / 880.53 | 2000 / 1500 | 45.47–50.60 |
| yolo26m-reid-market | S600 | 1026.44 / 1351.37 | 599.40 / 1140.02 | 2100 / 1500 | 41.28–44.25 |
| yolo26l-reid | X5 | 49.34 / 50.11 | 44.62 / 50.04 | 1500 / 996 | 53.70–57.51 |
| yolo26l-reid | S100 | 431.38 / 491.86 | 306.31 / 490.96 | 1500 / 1000 | 45.83–49.68 |
| yolo26l-reid | S100P | 567.25 / 662.98 | 398.15 / 661.14 | 2000 / 1500 | 41.05–47.66 |
| yolo26l-reid | S600 | 783.09 / 965.40 | 503.86 / 973.16 | 2100 / 1500 | 39.08–42.04 |
| yolo26l-reid-market | X5 | 49.96 / 50.74 | 45.08 / 50.67 | 1500 / 996 | 53.84–57.60 |
| yolo26l-reid-market | S100 | 431.43 / 490.90 | 306.25 / 487.58 | 1500 / 1000 | 45.09–49.68 |
| yolo26l-reid-market | S100P | 565.47 / 652.54 | 394.88 / 649.43 | 2000 / 1500 | 41.79–47.66 |
| yolo26l-reid-market | S600 | 782.02 / 962.22 | 504.36 / 971.63 | 2100 / 1500 | 37.06–42.96 |
| yolo26x-reid | X5 | 26.42 / 26.64 | 25.00 / 26.65 | 1500 / 996 | 53.84–58.29 |
| yolo26x-reid | S100 | 229.12 / 245.36 | 187.96 / 245.14 | 1500 / 1000 | 45.83–51.88 |
| yolo26x-reid | S100P | 319.03 / 345.08 | 256.07 / 344.46 | 2000 / 1500 | 45.47–50.60 |
| yolo26x-reid | S600 | 431.19 / 479.45 | 329.17 / 642.88 | 2100 / 1500 | 40.18–43.24 |
| yolo26x-reid-market | X5 | 26.51 / 26.73 | 25.09 / 26.73 | 1500 / 996 | 48.37–57.07 |
| yolo26x-reid-market | S100 | 227.42 / 243.61 | 187.22 / 243.56 | 1500 / 1000 | 45.83–49.68 |
| yolo26x-reid-market | S100P | 312.18 / 338.06 | 253.33 / 337.77 | 2000 / 1500 | 44.73–50.60 |
| yolo26x-reid-market | S600 | 425.26 / 474.63 | 327.28 / 638.48 | 2100 / 1500 | 40.18–43.52 |

### FPS ranges across ten variants

| Board | HRT × 1 | HRT × 2 | C++ E2E × 1 | C++ E2E × 2 |
| --- | ---: | ---: | ---: | ---: |
| X5 | 26.42–235.01 | 26.64–252.16 | 25.00–156.00 | 26.65–252.66 |
| S100 | 227.42–1757.14 | 243.61–3204.72 | 187.22–651.25 | 243.56–994.01 |
| S100P | 312.18–2162.75 | 338.06–3639.61 | 253.33–824.22 | 337.77–1269.32 |
| S600 | 425.26–2415.40 | 474.63–4357.01 | 327.28–897.05 | 638.48–1528.73 |

<a id="boundaries"></a>
## Input requirements

- **ONNX** Convert BGR to float32 RGB in [0, 1], then resize bilinearly to 448×448 and arrange in NCHW order.
- **Board** `Yolo26ReID` stretches BGR to 448×448 and converts it to NV12. Each crop must yield one finite 512-dimensional vector with a nonzero norm.
- **Protocol** Use the full Market-1501 split for retrieval. Parity needs a board backend, a native executable and at least 100 queries.
