English | [简体中文](README_cn.md)

# EfficientViT evaluation

<a id="dataset"></a>
## Dataset

Use the bundled image for a single prediction. For dataset accuracy, prepare the [ImageNet ILSVRC2012 validation set](../../../../datasets/imagenet/README.md) with 50,000 images across 1,000 classes.

Map each image to its zero-based class index using the annotations. The file `datasets/imagenet/imagenet_classes.names` maps these indices to display names.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="environment"></a>
## Environment

Prepare the [model](../model/README.md#preparation) and [Python dependencies](../runtime/python/README.md#environment) for the selected board. Run the commands from the repository root and record the board image and toolchain versions.

<a id="command"></a>
## Command

Board classification on X5 (prerequisite:
`bash samples/vision/efficientvit/model/download.sh x5`; output: exit 0
and a Top-5 containing hook-related classes):

```bash
python3 samples/vision/efficientvit/runtime/python/main.py \
  --target x5 \
  --asset-id x5:efficientvit:EfficientViT_m5_224x224_nv12.bin \
  --model-path samples/vision/efficientvit/model/EfficientViT_m5_224x224_nv12.bin \
  --test-img samples/vision/efficientvit/test_data/hook.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --top-k 5
```

For a same-board comparison between runs, keep the compared run fixed —
same image, model bytes, labels, resize type, and Top-K — and compare
class IDs and Top-K scores before label formatting; expect identical IDs
and scores within 1e-5. The output should be finite, non-zero, and stable
across repeated runs with the same input.

<a id="metrics"></a>
## Metrics

| Metric | Definition | Conditions |
| --- | --- | --- |
| Top-K agreement | identical post-softmax Top-K class IDs across repeated runs of the same artifact; scores within 1e-5 | same board, same artifact bytes, image, resize type, Top-K |
| Top-1 accuracy | fraction of argmax-correct predictions over the prepared ImageNet ILSVRC2012 validation set | same artifact, same resize type and Top-K as the single-image classification |
| latency / FPS | inference timing on the matching board | compare with the published figures under [Reference results](#reference-results), measured under the conditions stated there |

<a id="outputs"></a>
## Outputs

The board command prints Top-K class IDs, scores, and labels to stdout. Use `--img-save-path` to save an annotated image. For comparisons, record the board, model, command, input image, resize mode, and raw scores with the results.

<a id="reference-results"></a>
## Reference results

Figures published in the X5 release (x5-v1.1.3; Float Top-1 on the pre-quantization ONNX and Quant Top-1 on the deployment model). For new latency comparisons, record the thread count and concurrency settings:

| Model | Size | Classes | Params (M) | Float Top-1 | Quant Top-1 | Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EfficientViT_m5 | 224x224 | 1000 | 12.4 | 73.75% | 72.50% | 6.34 | 174.70 |

The published quantized Top-1 is 72.50% and Float Top-1 is 73.75%. Use the same dataset and preprocessing when comparing these results.

### RDK X5 performance

Data version: x5-v1.1.3. The `.bin` model uses `hbm_runtime`, CPU 8×A55@1.8GHz with full-core Performance scheduling, and BPU 1×Bayes-e@1GHz with 10TOPS INT8 compute. Single-thread latency measures one frame on one BPU core; multi-thread latency and FPS measure concurrent task submission.

| Model | Size | Params (M) | Float Top-1 | Quant Top-1 | Single-thread Latency (ms) | Multi-thread Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EfficientViT_m5 | 224x224 | 12.4 | 73.75% | 72.50% | 6.34 | 22.69 | 174.70 |

<a id="boundaries"></a>
## Dataset evaluation and timing

1. Pass each labeled validation image via `--test-img`. Divide the number of correct Top-1 predictions by the number of labeled images evaluated.
2. Keep the model file, resize mode, Top-K, board image and scheduling settings fixed across runs.
3. Time the inference stage on the selected board. Record the thread count and operating mode with latency and FPS.
