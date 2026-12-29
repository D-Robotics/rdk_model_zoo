English | [简体中文](README_cn.md)

# FasterNet evaluation

<a id="dataset"></a>
## Dataset

Use `drake.JPEG` for a single-image check. For dataset accuracy, [prepare the ImageNet ILSVRC2012 validation split](../../../../datasets/imagenet/README.md) with 50,000 images and 1,000 classes.

Map each image to its zero-based class index using the validation annotations. `datasets/imagenet/imagenet_classes.names` maps indices to display names.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="environment"></a>
## Environment

Set up the [Python runtime](../runtime/python/README.md#environment) on the target board. Run the commands below from the repository root on X5.

<a id="command"></a>
## Commands

Download the model and check the top five predictions for one image.

```bash
bash samples/vision/fasternet/model/download.sh x5 s
python3 samples/vision/fasternet/runtime/python/main.py --target x5 --variant s \
  --test-img samples/vision/fasternet/test_data/drake.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names --top-k 5
```

To compare repeated runs, keep the board, model file, image, resize mode, K and scheduling settings fixed. Compare IDs and scores before formatting. Expect the same IDs and scores within 1e-5. For ties at the cutoff, compare scores by class ID.

See the [runtime options](../runtime/python/README.md#parameters) for other targets and variants. Repeat with `--test-img` for each validation image and keep its top-ranked class ID.

<a id="metrics"></a>
## Metrics

- **Top-1 accuracy** divides correct first predictions by the number of labeled images evaluated.
- **Latency and FPS** measure inference time and throughput. Record thread count, concurrency, warm-up, repetitions and board mode for comparison with the [reference results](#reference-results).

<a id="outputs"></a>
## Outputs

The runtime prints Top-K class IDs, scores and labels. Use `--img-save-path` to save an annotated image. Record the model, board image, resize mode and input path with each prediction.

<a id="reference-results"></a>
## Reference results

The X5 release figures below apply to `s`, `t0`, `t1`, `t2`.

Figures published in the X5 release (x5-v1.1.3; Float Top-1 on the pre-quantization ONNX, Quant
Top-1 on the deployment model, latency single-frame single-thread
single-core, FPS multi-threaded; CPU 8xA55@1.8GHz performance mode, BPU
1xBayes-e@1GHz):

| Model | Size | Params (M) | Float Top-1 | Quant Top-1 | Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- |
| FasterNet-S | 224x224 | 31.1 | 77.04% | 76.15% | 6.73 | 162.83 |
| FasterNet-T2 | 224x224 | 15.0 | 76.50% | 76.05% | 3.39 | 342.48 |
| FasterNet-T1 | 224x224 | 7.6 | 74.29% | 71.25% | 1.96 | 708.40 |
| FasterNet-T0 | 224x224 | 3.9 | 71.75% | 68.50% | 1.41 | 1135.13 |

Some parameter counts in the X5 release differ from those in the original paper.

### RDK X5 / X5 Module performance

Data version: `rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`.

X5 uses 1×Bayes-e. The eight-thread condition below applies to X3 measurements.

| Model        | Size    | Categories | Parameter | Float Top-1 | Quantized Top-1 | Single-thread latency (ms) | Multi-thread latency (ms) | FPS |
| ------------ | ------- | ---------- | --------- | ------------------------ | --------------------- | ------------------------------------ | ----------------------------------- | --------------- |
| FasterNet_S  | 224x224 | 1000 | 31.1   | 77.04 | 76.15 | 6.73        | 24.34       | 162.83  |
| FasterNet_T2 | 224x224 | 1000 | 15.0   | 76.50 | 76.05 | 3.39        | 11.56       | 342.48  |
| FasterNet_T1 | 224x224 | 1000 | 7.6    | 74.29 | 71.25 | 1.96        | 5.58        | 708.40  |
| FasterNet_T0 | 224x224 | 1000 | 3.9    | 71.75 | 68.50 | 1.41        | 3.48        | 1135.13 |

Measurement conditions

- X5: CPU 8xA55@1.8G with all cores using Performance scheduling; BPU 1xBayes-e@1G, 10TOPS INT8.
- Single-thread latency measures one frame on one BPU core.
- Four-thread FPS uses four concurrent task submissions, with BPU utilization at 100%.
- The X3 eight-thread measurement uses eight concurrent task submissions to its two BPU cores.
- Float Top-1 uses the original ONNX model. Quantized Top-1 uses the deployed model.

<a id="boundaries"></a>
## Evaluation scope

For full-split results, evaluate all 50,000 validation images. If using a subset, record its size and selection method. Match the model file and preprocessing when comparing accuracy.
