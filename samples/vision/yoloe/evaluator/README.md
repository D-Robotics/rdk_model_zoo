English | [简体中文](README_cn.md)

# YOLOE PF evaluation

Evaluate a local ONNX model on CPU or a compiled BIN/HBM on its target board. Both paths reuse the [Python decoder](../runtime/python/README.md). Prepare the model and dataset before running.

<a id="dataset"></a>
## Dataset and category mapping

Prepare the held-out validation images and instance JSON using the [COCO guide](../../../../datasets/coco/README.md).

- `images` needs an integer `id`, relative `file_name`, `width` and `height`.
- `categories` needs an integer `id` and `name`.
- `annotations` needs boxes, segmentations, areas and crowd flags for scoring. An empty list works with `--predictions-only`.

The [COCO-80 map](mapping.coco80.json) assigns one PF class per category. It includes 69 exact names and 11 aliases, such as suitcase → luggage, cell phone → smartphone and dining table → dinning table.

For full comparisons under this mapping, use `--score-thres 0.001` on both sides and omit `--limit`.

S-series YOLOE-11 and v8 preserve empty integer ROI axes and binary masks. For older outputs, scoring trims a one-pixel scratch axis and treats nonzero Lanczos values as foreground. Boxes and scores stay unchanged, and other shape mismatches stop scoring.

Match names in the [4585-class vocabulary](../test_data/classes.names) to dataset categories before scoring. PF and COCO use different IDs.

Extend [mapping.example.json](mapping.example.json) for your dataset. It covers only person (PF 2163 → COCO 1) and chair (PF 821 → COCO 62).

```json
{
  "vocabulary_sha256": "1a6c943dd251993770e7cf6fed23a38b7ac068f4c8fbc7a0db85cbe0fe5221b3",
  "mapping": [
    {"pf_id": 2163, "pf_name": "person", "category_id": 1, "category_name": "person"},
    {"pf_id": 821, "pf_name": "chair", "category_id": 62, "category_name": "chair"}
  ]
}
```

- Cover every annotation category and use each PF ID once. Several PF names can share a category. Their detections stay separate without a second NMS pass.
- The report counts unmapped PF predictions and excludes them from scoring.
- `--limit 0` selects all images in numeric ID order. A positive limit selects the first N and marks the metrics as a subset.

Duplicate JSON keys, IDs or paths stop evaluation. Check for unreadable images, paths outside `--image-dir` and mismatched image dimensions before retrying in a fresh directory.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── backends.py            # ONNX and board runners
├── dataset.py             # COCO input and mapping checks
├── engine.py              # Per-image evaluation
├── evaluate.py            # CLI
├── tests/                 # Host fixtures
├── mapping.coco80.json    # 80-category mapping
├── mapping.example.json   # Two-category example
├── requirements-host.txt  # CPU dependencies
└── results.py             # Prediction files and metrics
```

<a id="environment"></a>
## Environment

For CPU ONNX evaluation, install the host dependencies into your intended Python 3.10+ environment:

```bash
# cwd: repository root
python3 -m pip install -r samples/vision/yoloe/evaluator/requirements-host.txt
python3 samples/vision/yoloe/evaluator/evaluate.py --help
```

- **Host** — Install ONNX, ONNX Runtime, NumPy, OpenCV, SciPy, PyYAML and pycocotools. Only [checkpoint export](../conversion/README.md) needs PyTorch.
- **Board** — Use the image's `hbm_runtime` and install `pycocotools` for RLE encoding even in predictions-only mode. Help needs neither the SDK nor third-party packages.

`CPUExecutionProvider` runs float RGB NCHW inputs with graph optimization disabled. `--target` selects geometry and decoding. CPU evaluation skips NV12 conversion, quantization and BPU execution.

The board backend checks hardware, file SHA-256 and ten output roles. A matching target, variant and catalog digest selects native binding with SCALE metadata for integer heads. Use float32 outputs for private conversions.

<a id="command"></a>
## Commands

All commands below run from the repository root. Replace paths and `REPLACE_WITH_64_HEX_SHA256` with your actual local model identity. Use the ONNX digest from `export.json`, or the digest of the explicitly prepared BIN/HBM; the original publication digest cannot identify a different local conversion.

CPU ONNX box/mask evaluation:

```bash
python3 samples/vision/yoloe/evaluator/evaluate.py \
  --backend onnx --target s100 --variant 26n \
  --model-path /work/export26n/yoloe_26n_seg_pf.onnx \
  --model-sha256 REPLACE_WITH_64_HEX_SHA256 \
  --image-dir /data/coco/val2017 \
  --annotation /data/coco/annotations/instances_val2017.json \
  --category-map /data/coco/pf-category-map.json \
  --output-dir /work/evaluation-26n
```

- Use a new writable directory for each run. Try `--limit 1` first, then remove the limit for the full split.
- Use `--low-memory` to stream predictions and score one task at a time. Add `--predictions-only` to skip scoring and supply just the image/category manifest.

On the target board, supply a published artifact or a local conversion with float outputs. The example uses a local conversion.

```bash
python3 samples/vision/yoloe/evaluator/evaluate.py \
  --backend board --target s100 --variant 26n \
  --model-path /models/yoloe_26n_float.hbm \
  --model-sha256 REPLACE_WITH_64_HEX_SHA256 \
  --image-dir /data/coco/val2017 \
  --annotation /data/coco/annotations/instances_val2017.json \
  --category-map /data/coco/pf-category-map.json \
  --output-dir /work/evaluation-board-26n
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--backend` | required | `onnx` CPU or `board`; never inferred |
| `--target`, `--variant` | required | X5 / S100 / S100P / S600 · v8s/m/l, 11s/m/l, 26n/s/m/l/x |
| `--model-path`, `--model-sha256` | required | Local model and its exact 64-digit SHA-256 |
| `--image-dir`, `--annotation`, `--category-map` | required | Images, COCO JSON and reviewed PF mapping |
| `--output-dir` | required | A new directory; existing content is never overwritten |
| `--limit` | 0 | All images, or first N by sorted numeric image ID |
| `--low-memory` | false | Stream predictions and score one task at a time |
| `--predictions-only` | false | Write predictions without computing metrics |
| `--score-thres` | 0.25 | Sigmoid confidence cutoff, strictly between 0 and 1 |
| `--nms-thres` | null | E11 uses 0.7 when omitted; E26 rejects an explicit NMS threshold |
| `--resize-type` | 1 | Letterbox; E11 also permits 0 (stretch); E26 requires 1 |
| `--no-morph` | false | Disables S E11's CLI-default mask morphology; other routes never enable it |
| `--max-det` | 300 | E26 Top-K cap, 1..8400; E11 requires the unchanged default value |
| `--multi-label` | false | E26 multiple classes per anchor; E11 rejects it |
| `--threads` | 2 | ONNX CPU threads; nondefault values on the board route are rejected |

Record the dataset and thresholds when comparing precision and recall. E11 uses classwise NMS and E26 uses Top-K. X5 E11 returns full masks, while S E11 and E26 return ROI masks.

<a id="metrics"></a>
## Metrics and comparison

`pycocotools.COCOeval` computes bbox and segm AP/AR on selected images and all categories. Read AP as a fraction. Undefined size or category metrics retain `-1`.

Each metric includes IoU thresholds, recall sample count, area labels, image/category IDs and detection limits. COCO defaults to maxDets `[1,10,100]`. E26 keeps up to 300 candidates by default.

An empty prediction set is evaluated as empty detections and yields zero AP when ground truth exists; it is not skipped. If selected images have no non-crowd ground truth, metric evaluation fails and asks for predictions-only mode. It cannot manufacture a score from an unlabeled image.

Use original-image geometry for mask encoding. Match ROI masks to clipped, integer-truncated box bounds and full masks to the image dimensions. Check the runtime geometry if the shapes differ.

Separate box and mask files let COCO measure segmentation area from RLE pixels.

Match model and checkpoint IDs, images, mapping, target, preprocessing, thresholds and metric settings. Check host float precision, board quantization and Top-K rounding separately.

Per-image wall time includes preprocessing, inference, postprocessing and COCO/RLE encoding. It excludes image and JSON file I/O.

<a id="outputs"></a>
## Outputs and failures

A successful run exits 0; handled failures exit 2. Initialization errors may occur before output creation. Once dataset execution begins, `evaluation.json` records final status and errors; completed image evidence is flushed incrementally.

| File | Content |
| --- | --- |
| `evaluation.json` | Model/annotation/map identity, configuration, environment, counts, selected IDs, metrics and status |
| `annotations.json`, `category-map.json` | Snapshots of validated inputs, with input and snapshot digests recorded |
| `images.jsonl` | Per-image ID/path/SHA, dimensions, detection/mapping counts and wall time |
| `bbox-predictions.json` | COCO image/category IDs, score and `[x,y,width,height]` |
| `segm-predictions.json` | COCO image/category IDs, score and RLE mask; no bbox field |
| `metrics.log` | Complete COCO scoring output, when metrics are requested |
| `*-predictions.partial.json` | Explicitly incomplete predictions if an image fails mid-run; never scored as a completed run |

Check `metric_scope` for all images, a subset or no scoring. Compare processed and selected counts and inspect unmapped predictions before applying your accuracy thresholds.

Status is `predictions-only`, `evaluated` or `failed`.

<a id="reference-results"></a>
## Reference results

These published model timings cover Runtime only, excluding preprocessing and postprocessing. Measure locally compiled models separately.

| Published model | Board | Runtime latency / FPS | P50 / P95 |
| --- | --- | --- | --- |
| YOLOE-11s PF | X5 | 146.16 ms / 6.84 | 144.72 / 152.73 ms |
| YOLOE-11m PF | X5 | 177.14 ms / 5.65 | 176.17 / 182.54 ms |
| YOLOE-11l PF | X5 | 189.97 ms / 5.26 | 187.99 / 196.30 ms |
| YOLOE-26n PF | S100 | 4.943 ms / 200.74 | not published |
| YOLOE-26s PF | S100 | 9.944 ms / 100.08 | not published |
| YOLOE-26m PF | S100 | 11.765 ms / 84.55 | not published |
| YOLOE-26l PF | S100 | 13.417 ms / 74.18 | not published |
| YOLOE-26x PF | S100 | 22.013 ms / 45.31 | not published |

- **X5** — RDK X5 V1.0, OS 3.4.1-rp1.0.2, libdnn 1.24.5/HBRT 3.15.55, 1000 MHz. One thread, `core_id=1` (BPU core 0), fixed NV12, three rounds of 10 warmup and 200 timed frames.
- **S100** — V1P0, OS 4.0.5-Beta, UCP 3.13.6/HBRT 4.7.5, OE 3.7.0 INT8 KL, 2026-09-08, 200 frames after warmup, `thread_num=1/core_id=0`.

### X5 memory budget

- With ten FLOAT32 outputs, a 64-channel DFL model needs 153.12 MiB per stream. Two sets use 306.24 MiB of the 320 MiB CMA/ION pool, leaving 13.76 MiB for model and runtime buffers.
- Use one stream for this configuration. The two-thread 11s run exhausted ION memory.
- With INT16 class heads, a two-stream 11l run left only 40 KiB of the 320 MiB heap. Check available memory before adding cameras.

### RDK X5 and X5 Module

This separate reference uses the following model and thread settings.

| Model | Size (pixels) | Number of Classes | Parameters(M)/FLOPs(B) | BPU Latency/BPU Throughput (threads) | Post-processing Time<br/>(Python) |
|---------|---------|-------|---------|---------|----------|
| YOLOE-11S-Seg | 640×640 | 4585 | 13.69 M | 142.9 ms / 7.0 FPS (1 thread) <br/> 149.5 ms / 13.3 FPS (2 threads) <br/> 167.4 ms / 17.8 FPS (3 threads) | 300 ms |

<a id="boundaries"></a>
## Boundaries and checks

Use labeled validation images for COCO AP. Record the split, checkpoint and compiled model hashes, ordered vocabulary and category mapping together. Changing the label file alone cannot add categories.
