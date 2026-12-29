English | [简体中文](README_cn.md)

# RepViT evaluation

<a id="dataset"></a>
## Dataset

Use `test_data/yurt.JPEG` to check a single prediction. For accuracy, prepare the [ImageNet ILSVRC2012 validation set](../../../../datasets/imagenet/README.md) with 50,000 images across 1,000 classes.

Map each annotation to its zero-based model class ID. Use `datasets/imagenet/imagenet_classes.names` to display the corresponding names.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="environment"></a>
## Environment

The example uses X5 with the board’s `hbm_runtime` and the [Python dependencies](../runtime/python/README.md#environment).

<a id="command"></a>
## Commands

Run the following commands from the repository root.

```bash
# cwd: repository root
bash samples/vision/repvit/model/download.sh x5 m0_9
python3 samples/vision/repvit/runtime/python/main.py \
  --target x5 --variant m0_9 \
  --test-img samples/vision/repvit/test_data/yurt.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

For repeatability, keep the board, model file, input, resize mode, Top-K and scheduling settings fixed. Compare class IDs and scores before rounding. For an exact tie at the Top-K boundary, compare scores by class ID.

<a id="metrics"></a>
## Metrics

| Metric | How to measure |
| --- | --- |
| Top-K agreement | Repeat the same prediction. Check for identical class IDs and softmax scores within 1e-5. |
| Top-1 accuracy | Divide correct first predictions by the number of labeled validation images. |
| Latency / FPS | Time inference in milliseconds per image and count completed frames per second. Record concurrency and board operating mode. |

<a id="outputs"></a>
## Outputs

The command prints Top-K class IDs, scores and labels. Use `--img-save-path` to save an annotated image. Record the command, model variant, input and scores for each run.

<a id="reference-results"></a>
## Reference results

### RDK X5 / X5 Module

The x5-v1.1.3 release covers `m0_9`, `m1_0`, `m1_1` (1000 classes). The same results appear in `rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`.

| Model | Size | Params (M) | Float Top-1 | Quant Top-1 | Single-thread latency (ms) | Multi-thread latency (ms) | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RepViT-m1.1 | 224x224 | 8.2 | 77.73% | 77.50% | 2.32 | 6.69 | 590.42 |
| RepViT-m1.0 | 224x224 | 6.8 | 76.75% | 76.50% | 1.97 | 5.71 | 692.29 |
| RepViT-m0.9 | 224x224 | 5.1 | 76.32% | 75.75% | 1.65 | 4.37 | 902.69 |

- X5 uses 8×A55@1.8GHz in performance mode and 1×Bayes-e@1GHz (10TOPS INT8).
- Float Top-1 measures the original ONNX graph. Quant Top-1 measures the deployed model.
- Single-thread latency covers one frame on one BPU core. Multi-thread latency uses concurrent submissions. Four-thread FPS uses four concurrent submissions at 100% BPU utilization.

### RDK X3 / X3 Module

The X3 figures come from `rdk_x3 @ 0eb344ba8bed76923a6bd696e468fd82489cf46e`. See the [support matrix](../README.md#support-matrix) for the boards available in this sample.

| Model | Size | Classes | Params (M) | Float Top-1 (%) | Quant Top-1 (%) | Single-thread latency (ms) | Multi-thread latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RepViT | 224x224 | 1000 | 5.1    | 75.25 | 75.75 | 28.34       | 41.22       | 96.47 |

- X3 uses 4×A53@1.5GHz in performance mode and 2×Bernoulli@1GHz (5TOPS INT8 equivalent).
- Single-thread latency covers one frame on one BPU core. Four-thread FPS uses four concurrent submissions at 100% utilization. The eight-thread test submits tasks to both BPU cores.

<a id="boundaries"></a>
## Dataset-level evaluation

Pass each labeled image through `--test-img` and compare the first prediction with its ground-truth ID. Keep separate results for each board, preprocessing policy and model variant. For inference timing, exclude image loading, preprocessing and visualization.
