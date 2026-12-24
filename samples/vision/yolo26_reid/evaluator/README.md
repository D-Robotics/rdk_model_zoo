English | [简体中文](README_cn.md)

# YOLO26 ReID · Market-1501

<a id="dataset"></a>
## Dataset and input identity

Obtain [Market-1501-v15.09.15](https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view) under its dataset terms (archive MD5 in the original record: `65005ab7d12ec1c44de4eeafe813e68a`) and extract it to `/data/Market-1501-v15.09.15`. The expected directories are `bounding_box_train` (12,936 training crops), `query` (3,368 queries) and `bounding_box_test` (15,913 valid gallery images after excluding `-1_*` distractors). Verify the split on the data host:

```bash
ROOT=/data/Market-1501-v15.09.15
set -- "$ROOT"/query/*.jpg
test "$#" -eq 3368 || exit 1
valid=0
for f in "$ROOT"/bounding_box_test/*.jpg; do
  case "$(basename "$f")" in -1_*) ;; *) valid=$((valid + 1)) ;; esac
done
test "$valid" -eq 15913 || exit 1
test "$(find "$ROOT/bounding_box_train" -maxdepth 1 -name '*.jpg' | wc -l)" -eq 12936 || exit 1
```

Evaluation uses the ordered `query` and valid `bounding_box_test` records (3,368 + 15,913 = 19,281 images). File names encode `<pid>_c<camera>...`; `-1_*` gallery entries are skipped by the shared Market-1501 record parser. No training crops are used for accuracy; they are only a source for the 32-image calibration set.

<a id="directory"></a>
## Directory structure

`eval_yolo_reid.py` provides the `evaluate` and `parity` commands. Retrieval metrics are reused from `samples/vision/osnet/evaluator/metrics.py`. Keep reports and feature matrices outside this directory.

<a id="environment"></a>
## Environment

Use Python 3.10+, NumPy and OpenCV 4.x. CPU evaluation additionally needs ONNX Runtime; board evaluation (`x5`, `s100`, `s100p`, `s600`) requires the matching RDK system image and `hbm_runtime`. `parity` also requires the compiled native executable from `runtime/cpp`. Reserve about 40 MB for the float32 feature matrix of 19,281 rows plus the dataset.

<a id="command"></a>
## Commands and saved-output format

The command is a required subcommand (`evaluate` or `parity`):

| Argument | Mode | Default | Value |
|---|---|---|---|
| `--dataset` | evaluate, parity | required | Market-1501 root containing `query` and `bounding_box_test` |
| `--model` | evaluate, parity | required | Matching `.onnx`, `.bin` or `.hbm` artifact |
| `--output-dir` | evaluate, parity | required | New output directory (must not exist) |
| `--backend` | evaluate | `onnx` | `onnx`, `x5`, `s100`, `s100p` or `s600` |
| `--backend` | parity | required | `x5`, `s100`, `s100p` or `s600` |
| `--batch-size` | evaluate, parity | `100` | Positive feature-flush interval |
| `--ort-threads` | evaluate | `null` (4) | Positive ONNX Runtime intra-op thread count; only with `--backend onnx` |
| `--cpp` | parity | required | Native `yolo26_reid` executable |
| `--min-cosine` | parity | `0.999999` | Minimum accepted per-row cosine similarity (-1 to 1) |

`--batch-size` must be positive. `--min-cosine` must be between -1 and 1; parity records `min_cosine_threshold` and `status` (`passed` or `failed`) in `metrics.json` and exits non-zero when `min_cosine < min_cosine_threshold`. `--ort-threads` requires `--backend onnx` and a value of at least 1; when omitted ONNX Runtime uses 4 intra-op threads. Wall-clock time for all 19,281 crops includes file I/O, preprocessing, inference, saving features and metric accumulation; inference FPS alone cannot predict it. Parity also starts the native executable once per image for the first 100 sorted query crops. See [Reference results](#reference-results).

Run from this directory. Use new output paths and an existing writable parent. Build the native executable first for parity.

```bash
ROOT=/data/Market-1501-v15.09.15
MODEL=../model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
CPP=../runtime/cpp/build/x5/yolo26_reid
python3 eval_yolo_reid.py evaluate --backend onnx --dataset "$ROOT" --model /data/reid/onnx/yolo26n-reid_op11.onnx --output-dir /data/eval-n-onnx
python3 eval_yolo_reid.py evaluate --backend x5 --dataset "$ROOT" --model "$MODEL" --output-dir /data/eval-n-x5
python3 eval_yolo_reid.py parity --backend x5 --dataset "$ROOT" --model "$MODEL" --cpp "$CPP" --output-dir /data/parity-n-x5
```

<a id="metrics"></a>
## Metrics and alignment

The shared retrieval protocol sorts file names, excludes PID `-1`, and excludes same-person same-camera gallery matches for each query. Features are converted to double precision and L2-normalized; ordering uses squared Euclidean distance (equivalent to cosine ordering for unit vectors), stable sort and no reranking. Rank-1 is the share of queries whose first valid match has the same identity; mAP averages per-query precision at matching ranks. Queries without a valid cross-camera match are excluded from the denominator and reported through `valid_queries`.

`parity` compares the Python backend and native executable on the first 100 sorted query crops: both are normalized to unit vectors in double precision (the Python vector is stored float64 in `features.npy`, the native vector float64 in `cpp.npy`), both are L2-normalized again before the dot product, and the report contains the per-row cosine similarity (`min_cosine` and `mean_cosine`). The report also records `min_cosine_threshold` (the `--min-cosine` value, default `0.999999`) and `status`; `status` is `failed` and the process exits non-zero when `min_cosine < min_cosine_threshold`, after `metrics.json` has been written. Any missing or malformed 512-dimensional vector raises `ValueError`.

<a id="outputs"></a>
## Output artifacts

Each new `--output-dir` contains:

- `evaluate`: `features.npy` as float32 with shape `(19281, 512)` (3,368 query rows followed by 15,913 gallery rows) and `metrics.json` with `rank1_percent`, `mAP_percent`, `valid_queries`, `normalized: true`, `reranking: false`, `distance: "squared Euclidean"`, `samples: 19281`, `dataset: "Market1501"`, `dataset_sha256` (hash of each ordered `<relative path>\0<file sha256>` pair), `backend`, `runtime_version`, `model_sha256`, `model`, `query: 3368`, `gallery: 15913`, `input_size: 448` and, for ONNX, `ort_threads`.
- `parity`: `features.npy` as float64 with shape `(100, 512)`, `cpp.npy` as float64 with shape `(100, 512)` and `metrics.json` with `min_cosine`, `mean_cosine`, `min_cosine_threshold`, `status` (`passed` or `failed`), `cpp_sha256`, `paths` (100 file names), `dataset`, `dataset_sha256`, `backend`, `runtime_version`, `model_sha256`, `model`, `query: 100`, `gallery: 0`, `input_size: 448`.

The script prints the metrics object to stdout and writes `metrics.json` with NaN values rejected. Model and dataset digests are computed by streaming files in bounded chunks.

<a id="reference-results"></a>
## Reference results

All 40/40 target/variant combinations were evaluated on the full Market-1501 split (3,368 queries and 15,913 valid gallery images, 19,281 images per run) with both the FP32 ONNX baseline and the board backend, and the 100-crop Python/C++ parity check passed for every combination (minimum cosine similarity at least 0.9999999999999994). All 40/40 mAP drops remain below 5.0 pp (range -0.89 to +4.83 pp) with zero quarantined combinations. Parity scores were recomputed from archived Python float32 and C++ float64 vectors after L2 renormalization in float64.

FP32 uses the ONNX graph compiled for each platform. Rank-1 and mAP are percentages on Market-1501; the drop is FP32 mAP minus board mAP in percentage points, so positive values are degradations.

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

Do not report a partial capture as retrieval accuracy. Record the model SHA-256, dataset SHA-256, backend, runtime version and query/gallery counts from `metrics.json` with every reported result.

<a id="boundaries"></a>
## Supported evaluation scope

`evaluate` supports `onnx`, `x5`, `s100`, `s100p` and `s600`; it requires complete Market-1501 `query` (3,368) and valid `bounding_box_test` (15,913) sets, 512-dimensional embeddings and the fixed input geometry 448×448. ONNX crops are converted from BGR to RGB, scaled to [0, 1] and bilinearly resized to 448×448; board inference uses `Yolo26ReID` with BGR stretch to 448×448 and NV12 conversion. `parity` requires a board backend, an existing native executable and at least 100 query crops; it evaluates only the first 100 sorted query crops and writes no comparison image. Evaluation excludes person detection, tracking, reranking and cross-dataset protocol changes; MSMT17-trained and Market-1501 fine-tuned weights are both scored with the same Market-1501 protocol.
