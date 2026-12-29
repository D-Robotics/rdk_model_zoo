English | [简体中文](README_cn.md)

# FastViT evaluation

<a id="dataset"></a>
## Dataset

Use `bucket.JPEG` for a single-image check. For dataset accuracy, [prepare the ImageNet ILSVRC2012 validation split](../../../../datasets/imagenet/README.md) with 50,000 images and 1,000 classes.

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
bash samples/vision/fastvit/model/download.sh x5 s12
python3 samples/vision/fastvit/runtime/python/main.py --target x5 --variant s12 \
  --test-img samples/vision/fastvit/test_data/bucket.JPEG \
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

The X5 release figures below apply to `s12`, `sa12`, `t12`, `t8`.

Figures published in the X5 release (x5-v1.1.3; Float Top-1 on the pre-quantization ONNX, Quant
Top-1 on the deployment model, latency single-frame single-thread
single-core, FPS multi-threaded; CPU 8xA55@1.8GHz performance mode, BPU
1xBayes-e@1GHz):

| Model | Size | Params (M) | Float Top-1 | Quant Top-1 | Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- |
| FastViT-SA12 | 224x224 | 10.9 | 78.25% | 74.50% | 11.56 | 93.44 |
| FastViT-S12 | 224x224 | 8.8 | 76.50% | 72.00% | 5.86 | 193.87 |
| FastViT-T12 | 224x224 | 6.8 | 74.75% | 70.43% | 4.97 | 234.78 |
| FastViT-T8 | 224x224 | 3.6 | 73.50% | 68.50% | 2.09 | 667.21 |

The published multi-thread latency values, in table row order, are 42.45/20.45/16.87/5.93 ms. Record thread count and concurrency when collecting comparable measurements.

### RDK X5 / X5 Module performance

Data version: `rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`.

X5 uses 1×Bayes-e. The eight-thread condition below applies to X3 measurements.

| Model        | Size    | Categories | Parameter | Float Top-1 | Quantized Top-1 | Single-thread latency (ms) | Multi-thread latency (ms) | FPS |
| ------------ | ------- | ---------- | --------- | ------------------------ | --------------------- | ------------------------------------ | ----------------------------------- | --------------- |
| FastViT_SA12 | 224x224 | 1000       | 10.9      | 78.25                    | 74.50                 | 11.56                                | 42.45                               | 93.44           |
| FastViT_S12  | 224x224 | 1000       | 8.8       | 76.50                    | 72.0                  | 5.86                                 | 20.45                               | 193.87          |
| FastViT_T12  | 224x224 | 1000       | 6.8       | 74.75                    | 70.43                 | 4.97                                 | 16.87                               | 234.78          |
| FastViT_T8   | 224x224 | 1000       | 3.6       | 73.50                    | 68.50                 | 2.09                                 | 5.93                                | 667.21          |

Measurement conditions

- X5: CPU 8xA55@1.8G with all cores using Performance scheduling; BPU 1xBayes-e@1G, 10TOPS INT8.
- Single-thread latency measures one frame on one BPU core.
- Four-thread FPS uses four concurrent task submissions, with BPU utilization at 100%.
- The X3 eight-thread measurement uses eight concurrent task submissions to its two BPU cores.
- Float Top-1 uses the original ONNX model. Quantized Top-1 uses the deployed model.

<a id="boundaries"></a>
## Evaluation scope

For full-split results, evaluate all 50,000 validation images. If using a subset, record its size and selection method. Match the model file and preprocessing when comparing accuracy.
