English | [简体中文](README_cn.md)

# EdgeNeXt evaluation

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
`bash samples/vision/edgenext/model/download.sh x5 base`; output:
exit 0 and a Top-5 containing a zebra-related class):

```bash
python3 samples/vision/edgenext/runtime/python/main.py \
  --target x5 \
  --asset-id x5:edgenext:EdgeNeXt_base_224x224_nv12.bin \
  --model-path samples/vision/edgenext/model/EdgeNeXt_base_224x224_nv12.bin \
  --test-img samples/vision/edgenext/test_data/Zebra.jpg \
  --label-file datasets/imagenet/imagenet_classes.names \
  --top-k 5
```

For a same-board comparison between runs, keep the compared run fixed — same image, model bytes, labels, resize type and Top-K — and compare class IDs and Top-K scores before label formatting; expect identical IDs and scores within 1e-5. The output should be finite, non-zero, and stable across repeated runs with the same input.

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

Figures published in the X5 release (x5-v1.1.3; Float Top-1 on the pre-quantization ONNX, Quant
Top-1 on the deployment model, latency single-frame single-thread
single-core, FPS multi-threaded; CPU 8xA55@1.8GHz performance mode, BPU
1xBayes-e@1GHz):

| Model | Size | Params (M) | Float Top-1 | Quant Top-1 | Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- |
| EdgeNeXt-base | 224x224 | 18.51 | 78.21% | 74.52% | 8.80 | 113.35 |
| EdgeNeXt-small | 224x224 | 5.59 | 76.50% | 71.75% | 4.41 | 226.15 |
| EdgeNeXt-x-small | 224x224 | 2.34 | 71.75% | 66.25% | 2.88 | 345.73 |
| EdgeNeXt-xx-small | 224x224 | 1.33 | 69.50% | 64.25% | 2.47 | 403.49 |

The published table shows a larger Float-to-Quant Top-1 difference for the smaller variants. Compare variants using the same ImageNet labels, artifact, preprocessing, board mode and scheduling settings.

### RDK X5 / X5 Module performance

Data version: `rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`.

X5 uses 1×Bayes-e. The eight-thread condition below applies to X3 measurements.

Published performance on RDK X5 and RDK X5 Module:

| Model              | Size    | Categories | Parameter | Floating point accuracy | Quantization accuracy | Latency/throughput (single-threaded) | Latency/throughput (multi-threaded) | Frame rate(FPS) |
| ----------------- | ------- | ---- | ------ | ----- | ----- | ----------- | ----------- | ------ |
| EdgeNeXt_base     | 224x224 | 1000 | 18.51  | 78.21 | 74.52 | 8.80        | 32.31       | 113.35 |
| EdgeNeXt_small    | 224x224 | 1000 | 5.59   | 76.50 | 71.75 | 4.41        | 14.93       | 226.15 |
| EdgeNeXt_x_small  | 224x224 | 1000 | 2.34   | 71.75 | 66.25 | 2.88        | 9.63        | 345.73 |
| EdgeNeXt_xx_small | 224x224 | 1000 | 1.33   | 69.50 | 64.25 | 2.47        | 7.24        | 403.49 |

### Measurement conditions

1. X5: CPU 8xA55@1.8G with all cores using Performance scheduling; BPU 1xBayes-e@1G, 10TOPS INT8.
2. Single-thread latency measures one frame on one BPU core.
3. Four-thread FPS uses four concurrent task submissions, with BPU utilization at 100%.
4. The X3 eight-thread measurement uses eight concurrent task submissions to its two BPU cores.
5. Floating-point/fixed-point accuracy: Floating-point accuracy uses the Top-1 inference accuracy Level of onnx before the model is quantized, while quantized accuracy is the accuracy Level of the actual inference of the model after quantization.

<a id="boundaries"></a>
## Dataset evaluation and timing

1. Pass each labeled validation image via `--test-img`. Divide the number of correct Top-1 predictions by the number of labeled images evaluated.
2. Keep the model file, resize mode, Top-K, board image and scheduling settings fixed across runs.
3. Time the inference stage on the selected board. Record the thread count and operating mode with latency and FPS.
