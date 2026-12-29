English | [简体中文](README_cn.md)

# MobileOne evaluation

<a id="dataset"></a>
## Dataset

Use `tiger_beetle.JPEG` for a single-image check. For dataset accuracy, [prepare the ImageNet ILSVRC2012 validation split](../../../../datasets/imagenet/README.md) with 50,000 images and 1,000 classes.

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
bash samples/vision/mobileone/model/download.sh x5 s0
python3 samples/vision/mobileone/runtime/python/main.py --target x5 --variant s0 \
  --test-img samples/vision/mobileone/test_data/tiger_beetle.JPEG \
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

The X5 release figures below apply to `s0`, `s1`, `s2`, `s3`, `s4`.

Source: X5 release (x5-v1.1.3).

Source conditions: X5 CPU 8×A55@1.8GHz performance mode, BPU Bayes-e@1GHz. Float Top-1 is pre-quantization ONNX; Quant Top-1 is deployment. Single-thread latency is one frame/one BPU core; multi-thread latency and FPS use concurrent submissions.

| Model | Size | Params (M) | Float Top-1 | Quant Top-1 | Single-thread Latency (ms) | Multi-thread Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MobileOne_S4 | 224x224 | 14.8 | 78.75% | 76.50% | 4.58 | 15.44 | 256.52 |
| MobileOne_S3 | 224x224 | 10.1 | 77.27% | 75.75% | 2.93 | 9.04 | 437.85 |
| MobileOne_S2 | 224x224 | 7.8 | 74.75% | 71.25% | 2.11 | 6.04 | 653.68 |
| MobileOne_S1 | 224x224 | 4.8 | 72.31% | 70.45% | 1.31 | 3.69 | 1066.95 |
| MobileOne_S0 | 224x224 | 2.1 | 69.25% | 67.58% | 0.80 | 1.59 | 2453.17 |

### RDK X5 / X5 Module performance

Data version: `rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`.

X5 uses 1×Bayes-e. The eight-thread condition below applies to X3 measurements.

| Model        | Size    | Categories | Parameter | Float Top-1 | Quantized Top-1 | Single-thread latency (ms) | Multi-thread latency (ms) | FPS |
| ------------ | ------- | ---------- | --------- | ------------------------ | --------------------- | ------------------------------------ | ----------------------------------- | --------------- |
| MobileOne_S4 | 224x224 | 1000       | 14.8      | 78.75                    | 76.50                 | 4.58                                 | 15.44                               | 256.52          |
| MobileOne_S3 | 224x224 | 1000       | 10.1      | 77.27                    | 75.75                 | 2.93                                 | 9.04                                | 437.85          |
| MobileOne_S2 | 224x224 | 1000       | 7.8       | 74.75                    | 71.25                 | 2.11                                 | 6.04                                | 653.68          |
| MobileOne_S1 | 224x224 | 1000       | 4.8       | 72.31                    | 70.45                 | 1.31                                 | 3.69                                | 1066.95         |
| MobileOne_S0 | 224x224 | 1000       | 2.1       | 69.25                    | 67.58                 | 0.80                                 | 1.59                                | 2453.17         |

Measurement conditions

- X5: CPU 8xA55@1.8G with all cores using Performance scheduling; BPU 1xBayes-e@1G, 10TOPS INT8.
- Single-thread latency measures one frame on one BPU core.
- Four-thread FPS uses four concurrent task submissions, with BPU utilization at 100%.
- The X3 eight-thread measurement uses eight concurrent task submissions to its two BPU cores.
- Float Top-1 uses the original ONNX model. Quantized Top-1 uses the deployed model.

### RDK X3 / X3 Module performance

Data version: `rdk_x3 @ 0eb344ba8bed76923a6bd696e468fd82489cf46e`.

This table describes X3 hardware and its toolchain. See the sample support matrix for boards accepted by the current entry.

The following table shows the performance data obtained from actual testing on RDK X3 & RDK X3 Module.

| Model        | Size    | Categories | Parameter | Float Top-1 | Quantized Top-1 | Single-thread latency (ms) | Multi-thread latency (ms) | FPS |
| ------------ | ------- | ---------- | --------- | ------------------------ | --------------------- | ------------------------------------ | ----------------------------------- | --------------- |
| MobileOne | 224x224 | 1000 | 4.8    | 72.00 | 71.00 | 4.50        | 8.70        | 455.87 |

Measurement conditions

- X3 uses a CPU with 4xA53@1.5G, full core Performance scheduling, BPU is 2xBernoulli@1G, a total of 5TOPS equivalent int8 computing power.
- Single-thread latency measures one frame on one BPU core.
- Four-thread FPS uses four concurrent task submissions, with BPU utilization at 100%.
- The X3 eight-thread measurement uses eight concurrent task submissions to its two BPU cores.
- Float Top-1 uses the original ONNX model. Quantized Top-1 uses the deployed model.

<a id="boundaries"></a>
## Evaluation scope

For full-split results, evaluate all 50,000 validation images. If using a subset, record its size and selection method. Match the model file and preprocessing when comparing accuracy.
