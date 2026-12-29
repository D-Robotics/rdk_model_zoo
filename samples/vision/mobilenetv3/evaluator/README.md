English | [简体中文](README_cn.md)

# MobileNetV3 evaluation

For the pinned timm checkpoint workflow, use [`evaluate.py`](evaluate.py) and the [shared host workflow](../../../../utils/tools/classification/README.md). It records the exact checkpoint, center-crop preprocessing, batch-one logits, and full-dataset evaluation inputs. The existing artifact commands below keep their own preprocessing and outputs.

Use the bundled image for a single-image classification check. For dataset accuracy, prepare the matching validation set and per-image ground-truth class indices, then compare those indices with the runtime’s Top-1 class IDs.

<a id="dataset"></a>
## Dataset

- Use the bundled image for single-image classification.
- `evaluate_board.py` uses ImageNetV2 MatchedFrequency (10,000 images).
- The per-image procedure below uses the ImageNet ILSVRC2012 validation set (50,000 images, 1,000 classes).

Compare the zero-based class index from each image's annotation with the runtime's Top-1 class ID.
`datasets/imagenet/imagenet_classes.names` maps class indices to display names. See [ImageNet preparation](../../../../datasets/imagenet/README.md).

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── evaluate.py  # FP32 ONNX evaluation (shared host workflow)
└── evaluate_board.py  # Board evaluation of a compiled artifact
```

<a id="environment"></a>
## Environment

Host checks need the repository's user-space Python dependencies
(`requirements-host.txt` at the sample root) and no board SDK. The
functional board check needs the target board with its `hbm_runtime`
image, a prepared artifact, and the label file. The dataset-level
evaluation would additionally need the OE/board toolchain stated with the
result.

<a id="command"></a>
## Command

Host checks (cwd: repository root; success: all tests OK, exit 0):

```bash
python3 -m unittest discover -s samples/vision/mobilenetv3/tests -v
```

Functional board check on S100 (prerequisite:
`bash samples/vision/mobilenetv3/model/download.sh s100 large`; success: exit 0 and the expected Top-K):

```bash
python3 samples/vision/mobilenetv3/runtime/python/main.py \
  --target s100 \
  --asset-id s:mobilenetv3:s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm \
  --model-path samples/vision/mobilenetv3/model/s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm \
  --test-img samples/vision/mobilenetv3/test_data/kit_fox.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --top-k 5
```

On S100, S100P and S600 substitute the `s:` reference and the `s100/`,
`s100p/` or `s600/` artifact path; the labels file is shared. For a same-board comparison between runs, keep the compared run fixed —
same image, model bytes, labels, resize type, and Top-K — and compare
class IDs and raw scores before label formatting; expect identical IDs
and scores within 1e-5. Comparing results across S100, S100P and S600 is
not a same-board comparison.

### ImageNetV2 board evaluation

`evaluate_board.py` loads one compiled model and evaluates every image in the
frozen ImageNetV2 MatchedFrequency manifest.

Use the matching artifact for the board (S100, S100P or S600 `.hbm`), with NV12 `bt601_video` input
and float32 logits, and select the checkpoint's preprocessing with
`--variant` (`v3-large-100` or `v3-small-100`).

The evaluator uses PIL bicubic shorter-edge resize (256 for large, 256 for small) and a center crop to the model input (224),
followed by the sample's OpenCV NV12 conversion; this is the same geometry
the runtime applies with `--resize-type 2`.

The campaign specifies the label order, preprocessing geometry, and expected count of 10,000 images. The evaluator checks the SHA-256 digest of each image and the model.

Run from the repository root. Use the [model checksum](../model/README.md#formats-checksums) for `--model-sha256` and replace the campaign, manifest, dataset, and output paths.

```bash
python3 samples/vision/mobilenetv3/evaluator/evaluate_board.py \
  --target s100 --variant v3-large-100 \
  --model samples/vision/mobilenetv3/model/s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm \
  --model-sha256 <sha256-from-model/README.md> \
  --campaign /path/to/campaign.json --manifest /path/to/manifest.json \
  --data-root /path/to/imagenetv2/images --output /path/to/new-evaluation
```

The new output directory contains full predictions, tensor metadata, three
fixed-input outputs and `evaluation.json` with Top-1/Top-5 and source hashes.
For C++ performance timing and its image boundary, see
[the benchmark instructions](../../../../utils/tools/classification/cpp/README.md).

<a id="metrics"></a>
## Metrics

| Metric | Definition | Conditions |
| --- | --- | --- |
| contract pass | runtime accepts the artifact, tensor names/shapes/dtypes match the binding, one F32 score vector returns | any prepared artifact on its matching board |
| Top-K agreement | identical post-softmax Top-K class IDs across repeated runs of the same artifact; scores within 1e-5 | same board, same artifact bytes, image, resize type, Top-K |
| Top-1 accuracy | fraction of argmax-correct predictions over the prepared ImageNet ILSVRC2012 validation set | same artifact, same resize type and Top-K as the functional check |
| latency / FPS | inference timing on the matching board | compare with the published figures under [Reference results](#reference-results), measured under the conditions stated there |

<a id="outputs"></a>
## Outputs

Host checks print the unittest result. The functional board check prints
the Top-K (class ids, scores, labels) on stdout and optionally writes an
annotated image with `--img-save-path`. For evidence, save the board
identity, model reference, runtime metadata, raw F32 score tensor, Top-K
output, image path, resize type, and command line.

<a id="reference-results"></a>
## Reference results

All numbers were measured on real boards with the published artifacts
(INT16 activations with INT8 weights, 224x224, batch 1). The models are 5.48 M parameters / 0.43 GFLOPs (Large-100) and 2.54 M parameters / 0.11 GFLOPs (Small-100);
GFLOPs counts Conv and Gemm multiply-accumulates as two operations.

**Accuracy.** Top-1 / Top-5 over the complete ImageNetV2 MatchedFrequency set
(10,000 images, 1,000 classes). This is not the ILSVRC2012 validation set, so
the values are not comparable with ImageNet-1k validation figures. "FP32" is
the ONNX export of the same checkpoint evaluated on the same crops; "Board" is
the compiled model on the matching board.

| Model | Target | FP32 Top-1 | Board Top-1 | FP32 Top-5 | Board Top-5 |
| --- | --- | --- | --- | --- | --- |
| MobileNetV3-Large-100 | S100 | 63.20% | 62.99% | 83.76% | 83.75% |
| MobileNetV3-Large-100 | S100P | 63.20% | 62.99% | 83.76% | 83.75% |
| MobileNetV3-Large-100 | S600 | 63.20% | 63.00% | 83.76% | 83.74% |
| MobileNetV3-Small-100 | S100 | 54.47% | 53.29% | 77.49% | 76.50% |
| MobileNetV3-Small-100 | S100P | 54.47% | 53.29% | 77.49% | 76.50% |
| MobileNetV3-Small-100 | S600 | 54.47% | 53.44% | 77.49% | 76.65% |

MobileNetV3 is published for S100, S100P and S600 only, with INT16 activations
and INT8 weights. Its hard-swish and squeeze-and-excitation activations differ
by up to about 100x between channels, so INT8 activations lose 18% (Large) to
nearly all (Small) of the FP32 Top-1.

The X5 toolchain cannot run MobileNetV3's
stride-2 depthwise convolutions and SE pooling in INT16, and no X5 configuration
kept the loss under 5%, so there is no X5 build. INT16 makes the model runtime
1.5-2.1x slower than an INT8 build of the same model.

**Speed.** Runtime numbers come from `hrt_model_exec perf` on BPU core 0 (the
model only: no preprocessing or postprocessing); FPS is the total completed
frames divided by the common wall time of 3 runs x 200 frames after a 20-frame
warmup. The C++ pipeline column times one frame from an in-memory BGR image to
a Top-5 list, including resize, crop, NV12 packing, input upload, inference,
and ranking (file reading and decoding excluded), for 1 and 2 independent
streams.

The shared classification benchmark in [`utils/tools/classification/cpp`](../../../../utils/tools/classification/cpp/README.md) measured the C++ pipeline FPS. This sample provides a Python runtime only.

| Model | Target | Runtime latency, 1 thread (ms) | Runtime FPS, 1 / 2 threads | C++ pipeline FPS, 1 / 2 streams | CPU / BPU (GHz) | CPU threads |
| --- | --- | --- | --- | --- | --- | --- |
| MobileNetV3-Large-100 | S100 | 1.065 | 923 / 1,243 | 302 / 383 | 1.5 / 1.0 | 6 |
| MobileNetV3-Large-100 | S100P | 0.853 | 1,148 / 1,601 | 389 / 496 | 2.0 / 1.5 | 6 |
| MobileNetV3-Large-100 | S600 | 0.709 | 1,383 / 2,688 | 567 / 1,016 | 2.1 / 1.5 | 18 |
| MobileNetV3-Small-100 | S100 | 0.670 | 1,458 / 2,428 | 320 / 379 | 1.5 / 1.0 | 6 |
| MobileNetV3-Small-100 | S100P | 0.560 | 1,731 / 2,989 | 433 / 529 | 2.0 / 1.5 | 6 |
| MobileNetV3-Small-100 | S600 | 0.497 | 1,959 / 3,806 | 650 / 1,071 | 2.1 / 1.5 | 18 |

The CPU governor was `performance` and the CPUs ran at the clock listed (all
online cores) during each measurement; the boards differ in CPU and BPU clocks,
so compare targets with care. The C++ pipeline uses a scalar, bit-exact
reimplementation of Pillow's bicubic resize, which dominates its preprocessing
time; the latency columns record this implementation's measured cost.

The X5 results below use an earlier build with different weights and preprocessing.

### RDK X5 / X5 Module performance

Data version: `rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`.

X5 uses 1×Bayes-e. The eight-thread condition below applies to X3 measurements.

Published performance on RDK X5 and RDK X5 Module:


| Model        | Size    | Categories | Parameter | Floating point precision | Quantization accuracy | Latency/throughput (single-threaded) | Latency/throughput (multi-threaded) | Frame rate(FPS) |
| ------------ | ------- | ---- | ------ | ----- | ----- | ----------- | ----------- | ------- |
| Mobilenetv3_large_100   | 224x224 | 1000 | 5.47   | 74.75 | 64.75 | 2.02        | 5.53        | 714.22 |


Description:
1. X5: CPU 8xA55@1.8G with all cores using Performance scheduling; BPU 1xBayes-e@1G, 10TOPS INT8.
2. Single-thread latency measures one frame on one BPU core.
3. Four-thread FPS uses four concurrent task submissions, with BPU utilization at 100%.
4. The X3 eight-thread measurement uses eight concurrent task submissions to its two BPU cores.
5. Floating-point/fixed-point precision: Floating-point accuracy uses the Top-1 inference accuracy Level of onnx before the model is quantized, while quantized accuracy is the accuracy Level of the actual inference of the model after quantization.

<a id="boundaries"></a>
## Dataset-level evaluation

For dataset Top-1 accuracy, pass each validation image to the runtime entry through `--test-img`, compare the returned Top-1 class ID with that image’s ground-truth model index, and divide correct predictions by the number of labeled images evaluated. Keep the artifact, resize mode, Top-K, board image and scheduling settings fixed when comparing runs. For latency or FPS, time the inference stage on the matching board and record the thread count and operating mode alongside the result.
