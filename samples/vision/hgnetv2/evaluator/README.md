English | [简体中文](README_cn.md)

# HGNetV2 evaluation

<a id="dataset"></a>
## Dataset

Use `sandbar.JPEG` for a single-image check. For dataset accuracy, [prepare the ImageNet ILSVRC2012 validation split](../../../../datasets/imagenet/README.md) with 50,000 images and 1,000 classes.

Map each image to its zero-based class index using the validation annotations. `datasets/imagenet/imagenet_classes.names` maps indices to display names.

`eval.py` recursively scans JPG, JPEG and PNG files. In a UTF-8 CSV, pair each path relative to `--image-path` with its label (0–999). The header is optional. For example, for `/data/imagenet-val/n01440764/example.JPEG`, put these lines in `/data/imagenet-labels.csv`.

```text
image:file,category
n01440764/example.JPEG,0
```

Use the actual labels. The reader converts backslashes to slashes and rejects missing fields, invalid categories and conflicting labels for the same path. Images missing from the CSV count as unmatched.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
└── eval.py  # Python script
```

<a id="environment"></a>
## Environment

Set up the [Python runtime](../runtime/python/README.md#environment) on the target board. Run the commands below from the repository root on X5.

`eval.py` uses `ClassificationTask` and `RuntimeModelRunner`. You can run `--help` on a host without the board SDK.

<a id="command"></a>
## Commands

Download the model and check the top five predictions for one image.

```bash
bash samples/vision/hgnetv2/model/download.sh x5 b0
python3 samples/vision/hgnetv2/runtime/python/main.py --target x5 --variant b0 \
  --test-img samples/vision/hgnetv2/test_data/sandbar.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names --top-k 5
```

To compare repeated runs, keep the board, model file, image, resize mode, K and scheduling settings fixed. Compare IDs and scores before formatting. Expect the same IDs and scores within 1e-5. For ties at the cutoff, compare scores by class ID.

Run dataset evaluation with the same model. Runtime scales with the number of images. Set `--limit` to a small positive number for a shorter run.

```bash
python3 samples/vision/hgnetv2/evaluator/eval.py \
  --target x5 --variant b0 \
  --image-path /data/imagenet-val --val-csv /data/imagenet-labels.csv \
  --resize-type 0 --top-k 5 --limit 0 \
  --json-save-path outputs/hgnetv2-b0-evaluation.json
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--target` | auto | `auto` or `x5` for X5 evaluation |
| `--variant` | null | `b0` (default), `b1`, `b2`, `b3` or `b4` |
| `--asset-id` | null | Exact release reference for a custom model path |
| `--model-path` | null | Local model file, requires `--asset-id` |
| `--image-path` | required | Recursive image root |
| `--val-csv` | required | Relative paths and class indices |
| `--label-file` | `""` | Optional list of display names |
| `--json-save-path` | hgnetv2_cls_results.json | Report path, overwrites the named file |
| `--limit` | 0 | First N sorted images before matching, 0 for all |
| `--top-k` | 5 | K for accuracy, 1–1000 |
| `--topk` | 5 | Alias of `--top-k` |
| `--resize-type` | 0 | `0` direct resize, `1` letterbox. Single-image b0–b4 default to `1`. |
| `--priority` | 0 | Scheduling priority, 0–255 |
| `--bpu-cores` | [0] | One or more BPU core indices |

<a id="metrics"></a>
## Metrics

- `top1_acc` is the fraction of successful predictions whose first class matches the label. `topk_acc` counts matches anywhere in the top K. Both divide by `successful_inferences`.
- `top5_acc` appears only for K=5. Accuracy is `null` if no inference succeeds.
- `fps` divides successful inferences by loop time. It includes image reads, preprocessing, inference and postprocessing, excludes model loading and directory/CSV scans, and uses no warm-up.

<a id="outputs"></a>
## Outputs

The evaluator prints JSON and saves it at `--json-save-path`. The report includes the model, target, dataset paths, configuration, `elapsed_seconds` and per-image `errors`.

`status` is `complete`, `partial` or `no-results`. A run with successful inferences and no failed images exits 0, even if some files are unmatched. A failed image or no matching CSV path gives exit code 2. If no paths match, evaluation stops before writing a report.

<a id="reference-results"></a>
## Reference results

The X5 release figures below apply to `b0`, `b1`, `b2`, `b3`, `b4`.

Figures published in the X5 release (x5-v1.1.3).

Conditions: X5 CPU 8×A55@1.8GHz performance mode, BPU Bayes-e@1GHz. Float
Top-1 is pre-quantization ONNX; Quant Top-1 is deployment. Single-thread
latency is one frame/one BPU core; multi-thread latency and FPS use
concurrent submissions. The release does not specify the dataset subset, warm-up or repetition count.

For new comparisons, use the same dataset subset and
record warm-up, repetition count, board mode and concurrency settings.

| Model | Input Size | Params (M) | Float Top-1 | Quantized Top-1 | Single‑thread Latency (ms) | Multi‑thread Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HGNetv2_b0 | 224x224 | 6.0 | 77.342 | 72.17 | 1.96 | 3.29 | 902.09 |
| HGNetv2_b1 | 224x224 | 6.34 | 78.872 | 73.47 | 2.41 | 3.89 | 760.13 |
| HGNetv2_b2 | 224x224 | 11.2 | 81.578 | 75.55 | 3.52 | 7.41 | 401.16 |
| HGNetv2_b3 | 224x224 | 16.3 | 82.916 | 76.51 | 4.53 | 10.37 | 287.27 |
| HGNetv2_b4 | 224x224 | 19.8 | 83.694 | 81.93 | 5.29 | 12.32 | 241.94 |

<a id="boundaries"></a>
## Evaluation scope

For the full validation split, use `--limit 0`. Check that `total_images_scanned`, `matched_to_gt` and `successful_inferences` are all 50,000. Both `unmatched_images` and `failed_images` should be 0. Compare the loop throughput separately from the multi-threaded FPS in the table.
