English | [简体中文](README_cn.md)

# PaddleOCR record evaluation

`evaluate.py` compares saved predictions with annotations to calculate detection and recognition metrics.

<a id="dataset"></a>
## Dataset

Prepare one ground-truth file and one prediction file for the same images. Each file accepts a JSON object, a JSON array, or JSONL with one record per image.

- Use `image` as the identifier. The evaluator also accepts `image_id` or `id` and falls back to record order.
- Align `boxes` and `texts` by index. Polygons can use `[[x, y], ...]` or OpenCV nesting `[[[x, y], ...]]`.

Ground-truth example:

```json
{"image":"street-001.jpg","boxes":[[[20,30],[180,30],[180,70],[20,70]]],"texts":["RDK"]}
```

A Python JSON result becomes a prediction object after adding an
`image` field, or JSONL with one image per line:

```json
{"image":"street-001.jpg","target":"s100","boxes":[[[21,31],[179,31],[179,69],[21,69]]],"texts":["RDK"]}
```

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
└── evaluate.py  # Python script
```

<a id="environment"></a>
## Environment

Host Python 3 with the standard library only — no board SDK, no OpenCV,
no model files. Run the following command from the repository root.

<a id="command"></a>
## Command

```bash
python3 samples/vision/paddle_ocr/evaluator/evaluate.py \
  --ground-truth /data/labels.jsonl \
  --predictions /data/predictions.jsonl \
  --iou-threshold 0.5 \
  --output /data/paddleocr-evaluation.json
```

`--iou-threshold` defaults to `0.5`; `--output` is optional — the report
is always printed to stdout. For each image, matching walks ground-truth
boxes in input order and picks the highest-IoU unused prediction at or
above the threshold; equal-IoU candidates keep prediction-file order.

<a id="metrics"></a>
## Metrics

| Metric | Definition | Conditions |
| --- | --- | --- |
| detection precision / recall / F1 | matched vs. total counts per image set | IoU threshold as configured; polygon IoU computed on axis-aligned bounds, matching this sample's box-level outputs |
| unmatched counts | GT and predictions left without a match | per run |
| recognition `exact_rate` | exact string equality on IoU-matched regions | matched regions only |
| recognition `normalized_similarity` | 1 − Levenshtein / max(len), minimum denominator 1 | matched regions only |
| recognition status | no comparable texts, zero values | when there are no matched regions |

An empty GT record is valid and produces no implicit score.

<a id="outputs"></a>
## Outputs

A JSON report (stdout, and `--output` when given) with total
ground-truth/prediction/match counts, unmatched counts, detection
precision/recall/F1, and the `recognition` object described above.

<a id="reference-results"></a>
## Reference results

Measure detector and recognizer latency and throughput separately on the target board. Run these commands from the PP-OCRv6 [build directory](../conversion/README.md#compile).

```bash
hrt_model_exec perf --model_file model_output/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm
hrt_model_exec perf --model_file model_output/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm
```

### PP-OCRv3 reference throughput (ICDAR2019-ArT)

These measurements use ICDAR2019-ArT and describe the original published PP-OCRv3 models. SDK, firmware, thread count and clock settings were unspecified.

#### RDK X5 and RDK X5 Module

| Model | Input | Params | BPU throughput |
| ------------ | ------- | ----- | ---------- |
| PP-OCRv3_det | 640x640 | 3.8 M | 158.12 FPS |
| PP-OCRv3_rec | 48x320  | 9.6 M | 245.68 FPS |

![PP-OCRv3 X5 example](../test_data/readme_img/ppocrv3_x5.png)

#### RDK X3 and RDK X3 Module original deployment measurements

This table describes the original X3 artifacts. See the [support matrix](../README.md#support-matrix) for the current sample’s board and model requirements.

| Model | Input | Params | BPU throughput |
| ------------ | ------- | ----- | ---------- |
| PP-OCRv3_det | 640x640 | 3.8 M | 41.96 FPS |
| PP-OCRv3_rec | 48x320  | 9.6 M | 78.92 FPS |

![PP-OCRv3 X3 example](../test_data/readme_img/ppocrv3_x3.png)

<a id="boundaries"></a>
## Scope

Metrics cover the supplied records. Use the same image set, annotations and IoU threshold when comparing models or boards.
