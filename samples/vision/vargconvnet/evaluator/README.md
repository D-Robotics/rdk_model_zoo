English | [简体中文](README_cn.md)

# VargConvNet evaluation

<a id="dataset"></a>
## Dataset

Use `test_data/box_turtle.JPEG` to check a single prediction. For accuracy, prepare the [ImageNet ILSVRC2012 validation set](../../../../datasets/imagenet/README.md) with 50,000 images across 1,000 classes.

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
bash samples/vision/vargconvnet/model/download.sh x5 vargconvnet
python3 samples/vision/vargconvnet/runtime/python/main.py \
  --target x5 --variant vargconvnet \
  --test-img samples/vision/vargconvnet/test_data/box_turtle.JPEG \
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

For a local X5 reference, count correct Top-1 predictions across the ImageNet validation set. Time repeated calls to `infer` with prepared inputs, recording the number of threads, concurrent tasks and board operating mode.

<a id="boundaries"></a>
## Dataset-level evaluation

Pass each labeled image through `--test-img` and compare the first prediction with its ground-truth ID. Keep separate results for each board, preprocessing policy and model variant. For inference timing, exclude image loading, preprocessing and visualization.
