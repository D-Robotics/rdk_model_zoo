English | [简体中文](README_cn.md)

# ViT evaluation

<a id="dataset"></a>
## Dataset

Use the ten bundled CIFAR-10 images (one per class) to check the command. For accuracy, prepare the full CIFAR-10 test set with its ground-truth class IDs (0–9).

Evaluate [ViT-B/16](../runtime/python/README.md#usage) separately on the [ImageNet validation set](../../../../datasets/imagenet/README.md) using its 1,000-class mapping.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="environment"></a>
## Environment

The example uses S100 with the board’s `hbm_runtime` and the [Python dependencies](../runtime/python/README.md#environment).

<a id="command"></a>
## Commands

Run the following commands from the repository root.

```bash
# cwd: repository root
bash samples/vision/vit/model/download.sh s100 int8
python3 samples/vision/vit/runtime/python/main.py --target s100 --variant int8 \
  --test-img samples/vision/vit/test_data/airplane_0000.png \
  --label-file samples/vision/vit/test_data/cifar10_classes.names --top-k 5
```

To evaluate INT16, select `int16` in both commands and run through the same test images.

For repeatability, keep the board, model file, input, resize mode, Top-K and scheduling settings fixed. Compare class IDs and scores before rounding. For an exact tie at the Top-K boundary, compare scores by class ID.

<a id="metrics"></a>
## Metrics

| Metric | Definition | Conditions |
| --- | --- | --- |
| Top-K agreement | identical post-softmax Top-K class IDs across repeated runs of the same artifact; scores within 1e-5 | same board, same artifact bytes, image, resize type, Top-K |
| Top-1 / Top-5 accuracy | whether the ground-truth class is the rank-1 / among the K selected classes | measured over the user-prepared CIFAR-10 test set |
| latency / FPS | inference timing on the matching board | measure with the runtime entry on the matching board |

<a id="outputs"></a>
## Outputs

The command prints Top-K class IDs, scores and labels. Use `--img-save-path` to save an annotated image. Record the command, model variant, input and scores for each run.

<a id="reference-results"></a>
## Reference results

Published in the original ViT evaluator record (CIFAR-10):

| Model | Top-1 | Top-5 |
| --- | --- | --- |
| ONNX | 74.54% | 98.36% |
| HBM | 72.62% | 98.03% |

The published record states PTQ with 50 calibration images, no QAT; the
int8 and int16 results are not separated in the record.

<a id="boundaries"></a>
## Dataset-level evaluation

Pass each labeled image through `--test-img` and compare the first prediction with its ground-truth ID. Keep separate results for each board, preprocessing policy and model variant. For inference timing, exclude image loading, preprocessing and visualization.
