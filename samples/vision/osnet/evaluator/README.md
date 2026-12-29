English | [简体中文](README_cn.md)

# OSNet evaluation

<a id="dataset"></a>
## Dataset

Acquire [Market-1501-v15.09.15](https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view) under its dataset terms and extract to /data/Market-1501-v15.09.15.

Expected directories include bounding_box_train (12936), query (3368), bounding_box_test (15913 after excluding pid=-1).

Archive MD5 is 65005ab7d12ec1c44de4eeafe813e68a. Training images are calibration only; full evaluation uses query + gallery.

<a id="directory"></a>
## Directory

main.py captures or re-scores features; metrics.py defines the retrieval protocol; evidence/ preserves original measurements and source identities.

<a id="environment"></a>
## Environment

Board capture uses the same runtime and preprocessing as the Python sample. Host ONNX capture additionally needs ONNX Runtime. NumPy/Pillow are needed for capture/scoring. Existing captures can be scored on the host without a board SDK. Keep about 40 MB per feature matrix plus the dataset. Use hrt_model_exec for Runtime throughput and the C++ executable for end-to-end latency.

<a id="command"></a>
## Commands

Run at repository root. Output directories must be new. The first command executes on X5; the others run on a host. Capture and scoring time depend on the device. Use the separate benchmark commands below to measure latency.

```bash
python3 samples/vision/osnet/evaluator/main.py \
  --dataset /data/Market-1501-v15.09.15 \
  --model-path samples/vision/osnet/model/spatial-rgb-late8.bin \
  --output-dir /data/osnet-eval-x5
python3 samples/vision/osnet/evaluator/main.py --backend onnx \
  --dataset /data/Market-1501-v15.09.15 \
  --model-path /work/weights/osnet_x1_0_spatial.onnx --output-dir /data/osnet-eval-float
python3 samples/vision/osnet/evaluator/main.py \
  --dataset /data/Market-1501-v15.09.15 \
  --capture-dir /data/osnet-eval-x5 --output-dir /data/osnet-score-raw --raw
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| --dataset | required | Market1501 root / 数据集根目录 |
| --output-dir | required | New result directory / 新结果目录 |
| --capture-dir | null | Re-score saved raw features / 复算特征 |
| --backend | x5 | x5 / s100 / s100p / s600 / onnx / 执行后端 |
| --model-path | null | Required for capture / 采集必需 |
| --variant | spatial-rgb-late8 | Registered variant / 登记版本 |
| --capture-only | false | Save features for later scoring / 仅采集特征 |
| --onnx-threads | 4 | ONNX CPU threads / ONNX CPU 线程数 |
| --raw | false | Score without L2 / 不做 L2 检索 |

<a id="metrics"></a>
## Metrics

Sort filenames; exclude pid=-1 but retain pid=0 distractors. For each query exclude same-person/same-camera gallery images. Rank-1 is the first valid match rate; mAP averages per-query precision at matching ranks. Default distance is squared Euclidean on L2-normalized features, equivalent to cosine ordering; --raw uses unnormalized features. No reranking. Queries without valid matches are excluded from the denominator.

<a id="outputs"></a>
## Outputs

`features.npy` stores raw features in `manifest.json` order. `--capture-only` writes `capture.json`. Re-scoring checks `dataset-sha256.json` against the current image bytes. `accuracy.json` contains `rank1_percent`, `mAP_percent`, `valid_queries`, `distance` and `provenance`.

<a id="reference-results"></a>
## Reference results

### X5 variants · 2026-10-29

| x1.0 variant | Rank-1 | mAP | C++ E2E P50 / P95 |
| --- | --- | --- | --- |
| FP32 reference | 94.2399% | 83.5696% | — |
| spatial-rgb-late8 | 94.0618% | 83.3643% | 8.614 / 9.641 ms |
| spatial-rgb-int16 | 94.2102% | 83.5551% | 9.018 / 10.040 ms |
| spatial-rgb | 93.3195% | 81.7215% | 1.670 / 3.488 ms |

Market1501 uses 3,368 queries and 15,913 gallery images with L2 normalization, squared Euclidean distance and no reranking. Relative to FP32, mAP drops by 0.2053 percentage points for late8 and 1.8481 points for INT8.

- X5 libdnn 1.24.5, HBRT 3.15.55.0, BPU 996 MHz, CPU `schedutil`.
- Batch 1, one stream, 50 warmups and 3,000 timed iterations.
- E2E starts with a decoded 64×128 RGB crop and includes Pillow-equivalent NEON resize to 128×256, synchronous inference and L2 normalization. Decoding, detection and matching are outside the interval.

[Original report](evidence/2026-10-29-report.zh-CN.md) · [Measurement files](evidence/README.md)

### X5 spatial-rgb-late8 · 2026-10-30

The same BIN scored 94.0618% Rank-1 and 83.3643% mAP against the FP32 ONNX baseline of 94.2399% and 83.5696%. BPU frequency was 996 MHz with CPU `schedutil` and native workers. [X5 results](evidence/2026-10-30-acceptance.json)

| Path | Mean latency 1 / 2 (ms) | Aggregate 1 / 2 (FPS) |
| --- | --- | --- |
| Runtime | 8.189 / 15.048 | 121.936 / 132.422 |
| C++ E2E | 8.768 / 15.071 | 114.040 / 132.530 |

### S-series INT16 · 2026-10-30

| Target | Rank-1 | mAP | Runtime FPS 1 / 2 | C++ E2E ms 1 / 2 | C++ FPS 1 / 2 |
| --- | --- | --- | --- | --- | --- |
| S100 | 94.0914% | 83.5073% | 534.01 / 622.06 | 2.263 / 3.202 | 441.87 / 623.81 |
| S100P | 94.0914% | 83.5073% | 655.52 / 779.28 | 1.832 / 2.560 | 545.71 / 780.36 |
| S600 | 94.0914% | 83.5121% | 816.89 / 1008.27 | 1.515 / 1.973 | 660.05 / 1012.55 |

S100, S100P and S600 each used their own INT16-activation HBM on BPU core 0 (`core_id=1`) with UCP/DNN 3.13.6 and HBRT 4.7.5. All used the full dataset, the same FP32 baseline and the one-percentage-point limit on each metric.

For both October 30 tables, 1 / 2 means Runtime submission concurrency or C++ native worker count. Each condition used 20 warmup frames and three rounds of 200 frames (Runtime total, C++ per stream). C++ E2E reports mean latency. Board clock policies were unchanged.

[S-series results](evidence/2026-10-30-s-series-acceptance.json) · [Commands](S_SERIES.md)

### Model size

The x1.0 inference path has 2,169,508 parameters and 0.978875392 GMAC, or 1.957750784 GFLOPs counting two operations per Conv/Linear MAC. At 256×128 the [upstream table](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html) counts each MAC once.

- x1.0 is approximately 2.2 M parameters / 0.98 GFLOPs.
- Upstream x0.25, x0.5 and x0.75 have about 0.2/0.6/1.3 M parameters and 0.08/0.27/0.57 GFLOPs respectively.

<a id="boundaries"></a>
## Evaluation scope

Full scoring requires all query and gallery images and 512-dimensional embeddings. The 32-crop fixture checks preprocessing and raw embeddings separately. Repeat both checks after changing a model or resize policy.

### Capture on a board and score on the host

```bash
python3 samples/vision/osnet/evaluator/main.py --backend onnx --model-path /absolute/spatial.onnx --dataset /absolute/Market1501 --output-dir /absolute/new/float
python3 samples/vision/osnet/evaluator/main.py --backend x5 --model-path /absolute/spatial-rgb-late8.bin --dataset /absolute/Market1501 --output-dir /absolute/new/board --capture-only
python3 samples/vision/osnet/evaluator/main.py --capture-dir /absolute/new/board --dataset /absolute/Market1501 --output-dir /absolute/new/board-score
```

### Reproduce the measurements

With a clean Git worktree, run from `samples/vision/osnet/evaluator`. Use the following Workbench commands with your paths and a full SHA-256 image ID. The frozen configuration records source, model, dataset bytes, input and the 0.01 absolute loss budget for both Rank-1 and mAP.

```bash
python3 workbench.py measure --weights WEIGHTS --output MEASUREMENT
python3 workbench.py freeze --workspace WB --dataset DATASET --model BIN --measurement MEASUREMENT --guide GUIDE --fixture FIXTURE --build-id ID --image-id IMAGE_ID
```

Run `hrt_model_exec perf` with fixed inputs at concurrency 1 and 2. Warm the device with 20 frames in a separate process, then collect three 200-frame rounds per setting. Use the [C++ benchmark](../runtime/cpp/README.md#run) for one and two streams. Save frame times and environment readings before, during and after measurement.

Generate the OE report for the exact BIN with `hb_perf`. Place board outputs under `runs/benchmark/BUILD/work/board`. The tools below compute throughput from completed frames and common wall time, then package the model, `release.json`, `SHA256SUMS` and `oe_report.html`.

```bash
python3 workbench.py aggregate-runtime --logs LOGS --input INPUT_BIN --output PERFORMANCE
python3 stage_local.py --workspace WB --build-id BUILD --float-run-id FLOAT_BUILD --oe-run-id OE_BUILD
```
