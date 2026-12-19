English | [简体中文](README_cn.md)

# YOLOE PF evaluation


Evaluate local models with the same postprocessing as [the runtime](../runtime/python/README.md). ONNX runs on CPU. Board evaluation requires the matching SDK and a local BIN/HBM. The evaluator does not download models or datasets or compile models.

<a id="dataset"></a>
## Dataset and category mapping

Use a held-out COCO-format instance dataset, with `images`, `categories` and `annotations`. Each image needs integer `id`, relative `file_name`, `width` and `height`; each category needs integer `id` and `name`. Box/mask scoring needs valid instance ground truth, including bounding boxes, segmentation, area and crowd flags. Predictions-only mode accepts an image/category manifest with an empty annotations list. Dataset acquisition is described in the unified [COCO](../../../../datasets/coco/README.md) guide, prepare the validation split and annotation JSON before running.
The [COCO-80 map](mapping.coco80.json) binds one PF class per category. It uses 69 exact names and 11 explicit aliases, including suitcase → luggage, cell phone → smartphone and dining table → dinning table. This is a repository-specific comparison protocol. For paired full runs use the same map and `--score-thres 0.001` on both sides and omit `--limit`.

For S-series YOLOE-11, scoring treats nonzero Lanczos mask values as foreground and removes the one-pixel scratch extent on a zero-sized integer axis. The original boxes and scores are preserved. Other shape mismatches still fail.


PF class IDs are **not COCO category IDs**. Supply a reviewed mapping that binds the fixed [4585-class vocabulary](../test_data/classes.names), checking both source and destination names. [mapping.example.json](mapping.example.json) demonstrates person (PF 2163 → COCO 1) and chair (PF 821 → COCO 62). It covers two categories only and is **not a complete COCO-80 mapping**. Replace/extend it for your annotation categories:

```json
{
  "vocabulary_sha256": "1a6c943dd251993770e7cf6fed23a38b7ac068f4c8fbc7a0db85cbe0fe5221b3",
  "mapping": [
    {"pf_id": 2163, "pf_name": "person", "category_id": 1, "category_name": "person"},
    {"pf_id": 821, "pf_name": "chair", "category_id": 62, "category_name": "chair"}
  ]
}
```

The category mapping must cover every annotation category. PF IDs must be unique, but multiple explicitly named PF classes may map to one dataset category. Such predictions are preserved separately: no additional NMS is applied after mapping. Unmapped PF predictions are excluded from the dataset results and counted in the report. Choose dataset mappings by class meaning and verify the category names.

Images are processed by sorted numeric image ID. `--limit 0` selects all; a positive value selects the first N and labels the metrics as a subset. Duplicate JSON keys/IDs/image paths, paths outside `--image-dir`, unreadable images and annotation/image dimension differences fail. The evaluator does not skip difficult or invalid images. Use a fresh output directory on every run.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── backends.py  # Python script
├── dataset.py  # Python script
├── engine.py  # Python script
├── evaluate.py  # Python script
├── mapping.example.json  # Structured data
├── requirements-host.txt  # Source or data file
└── results.py  # Python script
```

<a id="environment"></a>
## Environment

For CPU ONNX evaluation, install the host dependencies into your intended Python 3.10+ environment:

```bash
# cwd: repository root
python3 -m pip install -r samples/vision/yoloe/evaluator/requirements-host.txt
python3 samples/vision/yoloe/evaluator/evaluate.py --help
```

This includes ONNX/ONNX Runtime, NumPy, OpenCV, SciPy, PyYAML and pycocotools; PyTorch is needed only for [checkpoint export](../conversion/README.md). The board route uses the runtime prerequisites and the image-provided `hbm_runtime`; additionally install `pycocotools` there. RLE encoding requires pycocotools even in predictions-only mode. Help works without these packages or the SDK.

The host ONNX backend uses `CPUExecutionProvider` and explicitly disables graph optimization, matching export verification. It receives float RGB NCHW input and **does not simulate an NV12 roundtrip, quantization or BPU execution**. `--target` selects the target-specific preprocessing/postprocessing protocol on the host; it is used to choose the corresponding image and output geometry. The board backend verifies the hardware target, file SHA-256 and ten output roles. When the file digest matches the catalog entry for the target and variant, evaluation uses its runtime binding rules. Integer outputs require valid SCALE metadata. Private conversions still require float32 outputs.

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

To export predictions without calculating metrics, add `--predictions-only` and use a new output directory. An annotation-format image/category manifest is still required, but it may have no ground truth. For a smoke check, add `--limit 1`; remove that limit for the intended full split. A subset or predictions-only success is not a full-dataset accuracy result.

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
| `--target`, `--variant` | required | X5 / S100 / S100P / S600 · 11s/m/l, 26n/s/m/l/x |
| `--model-path`, `--model-sha256` | required | Local model and its exact 64-digit SHA-256 |
| `--image-dir`, `--annotation`, `--category-map` | required | Images, COCO JSON and reviewed PF mapping |
| `--output-dir` | required | A new directory; existing content is never overwritten |
| `--limit` | 0 | All images, or first N by sorted numeric image ID |
| `--predictions-only` | false | Write predictions without computing metrics |
| `--score-thres` | 0.25 | Sigmoid confidence cutoff, strictly between 0 and 1 |
| `--nms-thres` | null | E11 uses 0.7 when omitted; E26 rejects an explicit NMS threshold |
| `--resize-type` | 1 | Letterbox; E11 also permits 0 (stretch); E26 requires 1 |
| `--no-morph` | false | Disables S E11's CLI-default mask morphology; other routes never enable it |
| `--max-det` | 300 | E26 Top-K cap, 1..8400; E11 requires the unchanged default value |
| `--multi-label` | false | E26 multiple classes per anchor; E11 rejects it |
| `--threads` | 2 | ONNX CPU threads; nondefault values on the board route are rejected |

Thresholds affect precision and recall. The default matches the demonstration CLI; when adjusting thresholds, record the selected values and dataset. E11 uses classwise NMS; E26 uses Top-K without NMS. X5 E11 produces full-image masks, S E11/E26 produce ROI masks; all routes reuse the same runtime decoder rather than a separate evaluator algorithm.

<a id="metrics"></a>
## Metrics and comparison

`pycocotools.COCOeval` computes bbox and segmentation AP/AR over the selected image IDs and all annotation categories. AP is a fraction, not a percentage. Reports preserve `-1` for undefined size/category cases rather than replacing it with zero. The actual IoU thresholds, recall threshold count, area labels, image/category IDs and maximum-detection settings are recorded beside each metric. COCO's default maxDets `[1,10,100]` is distinct from the E26 model's default 300-candidate cap.

An empty prediction set is evaluated as empty detections and yields zero AP when ground truth exists; it is not skipped. If selected images have no non-crowd ground truth, metric evaluation fails and asks for predictions-only mode. It cannot manufacture a score from an unlabeled image.

Masks are encoded with original-image geometry. ROI masks must exactly match the clipped, integer-truncated box bounds; full masks must match image height/width. There is no evaluator resizing that could conceal a runtime geometry error. Box and mask predictions are saved separately so COCO segmentation area comes from RLE pixels, not the enclosing box area.

Compare runs only with matching model/checkpoint identities, input images, mapping, target protocol, preprocessing, thresholds and metric settings. Host float output, quantized hardware output and differently rounded Top-K order are distinct comparisons. Per-image wall time covers preprocessing, forward, postprocessing and COCO/RLE encoding, excluding image and JSON file I/O; it is not BPU-only latency or a repeatable performance benchmark.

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

Status is `predictions-only`, `evaluated` or `failed`. `metric_scope` distinguishes all annotation images, a selected subset and no requested metric. Inspect processed/selected counts and unmapped predictions before quoting any number. Application accuracy thresholds are set by your release process.

<a id="reference-results"></a>
## Reference results

The following are Runtime-only reference measurements with the **published quantized artifacts**; a locally compiled float model is measured after its own compile:

| Published model | Board | Runtime latency / FPS | P50 / P95 |
| --- | --- | --- | --- |
| E11s | X5 | 146.16 ms / 6.84 | 144.72 / 152.73 ms |
| E11m | X5 | 177.14 ms / 5.65 | 176.17 / 182.54 ms |
| E11l | X5 | 189.97 ms / 5.26 | 187.99 / 196.30 ms |
| E26n | S100 | 4.943 ms / 200.74 | not published |
| E26s | S100 | 9.944 ms / 100.08 | not published |
| E26m | S100 | 11.765 ms / 84.55 | not published |
| E26l | S100 | 13.417 ms / 74.18 | not published |
| E26x | S100 | 22.013 ms / 45.31 | not published |

X5: RDK X5 V1.0, OS 3.4.1-rp1.0.2, libdnn 1.24.5/HBRT 3.15.55, 1000 MHz, one thread/core_id=1 (BPU core 0), fixed NV12, three rounds of 10 warmup plus 200 timed frames. The two-thread 11s test failed with an ION allocation error.

S100 reference conditions: V1P0, OS 4.0.5-Beta, UCP 3.13.6/HBRT 4.7.5, OE 3.7.0 INT8 KL, 2026-09-08, 200 frames/warmup, `thread_num=1/core_id=0`.

Predictions-only mode exports detections and masks for the selected image/category manifest. For COCO AP, supply instance ground truth and an explicit PF-to-dataset category mapping. Record checkpoint and artifact hashes for each model route separately.


## Additional reference measurements

Each table retains its published model, board and measurement conditions. Measurements from different configurations are separate reference sets.


### RDK X5 & RDK X5 Module

| Model | Size (pixels) | Number of Classes | Parameters(M)/FLOPs(B) | BPU Latency/BPU Throughput (threads) | Post-processing Time<br/>(Python) |
|---------|---------|-------|---------|---------|----------|
| YOLOE-11S-Seg | 640×640 | 4585 | 13.69 M | 142.9 ms / 7.0 FPS (1 thread  ) <br/> 149.5 ms / 13.3 FPS (2 threads) <br/> 167.4 ms / 17.8 FPS (3 threads)  | 300 ms |

<a id="boundaries"></a>
## Boundaries and checks

Board/SDK/OE evaluation, held-out dataset mAP and new performance benchmarks run in their own environments. CPU RGB evaluation excludes NV12 conversion effects. The fixed vocabulary, mapping and model bytes must stay paired; arbitrary vocabulary edits do not teach new categories.

Compute model AP with labeled validation images and record the dataset split, checkpoint, compiled model and class mapping.

<!-- BEGIN CPU S CONVERSIONS 20261104 -->

## Additional CPU PTQ S profiles (2026-11-04)

These exact trained-checkpoint exports passed the source host gate and the full-output CPU source/CPU SDK gate (three frozen images plus deterministic random input, atol=1e-4, rtol=1e-3). Each target has its own INT16 PTQ, compiler metadata, OE report and checksum in `converted_targets_20261103.json`. Compiler estimates describe conversion; board accuracy, Runtime 1/2 concurrency and C++ 1/2 streams remain not run.

Models and intermediate outputs stay on dev-server. The Mac holds code and metadata only; Archive uploads stream from server files without a local model copy.

| Target | Native variant | Manifest filename | SHA-256 | Bytes |
|---|---|---|---|---:|
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `6582c867d89472f3b5c6aed29944fb15768fcc07adb376965dd831c617a0ed30` | 167799968 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `9358de5bc440818e81cd51fbdf669e68b65dbc32060b95fabc7304e5238ad0f2` | 174226456 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-p/yoloe_26n_seg_pf_nashp_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `bd831c5607a7091c19d63ba4e8ffa0db41d9b818f3a65139550fb19010253efd` | 12553336 |
| s600 | `11s-int16-cal32-cpuptq-s-o1-20261103` | `s:yoloe11_seg:nash-p/yoloe_11s_seg_pf_nashp_640x640_nv12_float_20261103_o1_cpuptq.hbm` | `d0f400a5e1f7d9fe59cbde4b0b0b9841c16b19588d67b660bd7305dfeb5520e5` | 54169136 |

<!-- END CPU S CONVERSIONS 20261104 -->

### Fixed YOLOE-26 text prompts

Use the export manifest for the 80 COCO categories. Run the first command on the board with your model, manifest and validation paths. Copy the entire output directory to the host and run the second command on the same COCO val2017 split. Scoring verifies digests for all 5,000 images, annotations and predictions.

```bash
python3 -m samples.vision.ultralytics_yolo.evaluator.eval_yoloe_prompt --backend s100 --model model.hbm --manifest manifest.json --root coco --output capture --capture-only
python3 -m samples.vision.ultralytics_yolo.evaluator.eval_yoloe_prompt score capture --root coco
```

For end-to-end benchmarks with the generic C++ runtime, use `--task segment --score-thres 0.001 --nms-thres 0.7 --max-det 300`. Prompt-free models use their separate vocabulary mapping.
