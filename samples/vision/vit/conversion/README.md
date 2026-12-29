English | [简体中文](README_cn.md)

# ViT conversion

<a id="source-model"></a>
## Source model

For CIFAR-10, train with [ViT_PyTorch](https://github.com/xiongqi123123/ViT_PyTorch.git) and export `vit_cifar10_batch1.onnx` for [config_vit_nv12.yaml](config_vit_nv12.yaml).

For ImageNet-1k, use TorchVision 0.23.0 [ViT-B/16 weights](https://download.pytorch.org/models/vit_b_16-c867db91.pth). The [conversion registry](converted_targets_20261105.json) records the checkpoint SHA-256 and SDK image digest.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── converted_targets_20261105.json  # ImageNet model and digests
├── LICENSE-TorchVision-0.23.0  # TorchVision license
├── recipes/  # ViT-B/16 configuration
├── public-20261105.md  # ImageNet commands
└── config_vit_nv12.yaml  # Configuration
```

<a id="toolchain-targets"></a>
## Toolchain and targets

Both recipes target S100 (`nash-e`) in an x86 Linux [OE environment](https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview). See the [toolchain manual](https://toolchain.d-robotics.cc/).

| Model | hb_compile | HMCT | HBDK |
| --- | --- | --- | --- |
| CIFAR-10 | 3.3.22 | 2.4.1 | 4.2.11 |
| ViT-B/16 | 3.5.3 | 2.6.5 | 4.7.5 |

<a id="export"></a>
## Export

### CIFAR-10

Supply the model definition, your trained checkpoint and a compatible PyTorch export script. Place the graph at `conversion/vit_cifar10_batch1.onnx`.

### ViT-B/16

From the repository root on x86 Linux, use Python 3.10, Torch 2.8.0, TorchVision 0.23.0 and ONNX Runtime 1.19.2. Supply the trained checkpoint, a directory of 200 COCO training images and a new output path.

```bash
python3 -m utils.tools.torchvision_conversion --task vit \
  --checkpoint /path/to/trained.pth --images /path/to/frozen-coco-train200 \
  --output /path/to/new/export \
  --native-commit e3374646ac035a85fce07b21379c1b06e2f9b66d
```

<a id="calibration"></a>
## Calibration

### CIFAR-10

Prepare 50 CIFAR-10 images as float32 RGB/NCHW data under `calibration_data_rgb/`. Check the loader path, value range and file encoding. The original log read raw `calibration_*.npy` buffers from another directory.

- `mean_value` = `0.4914/0.4822/0.4465`
- `scale_value` = `4.943153707865546/5.014042553191489/4.975124378109453`
- `softmax` → `qtype=int32`

### ViT-B/16

The exporter generates 200 normalized float32 NCHW `.npy` tensors under `export/calibration/`. Keep `norm_type: no_preprocess` in the [featuremap recipe](recipes/vit-public-s100-20261105.yaml) to avoid normalizing twice.

<a id="compile"></a>
## Compile

### CIFAR-10

Run from the repository root in the OE environment.

```bash
cd samples/vision/vit/conversion
hb_compile --config config_vit_nv12.yaml
```

The compiler uses latency mode, O2 and eight jobs. Check the exit code and log.

### ViT-B/16

In the CPU SDK image, start at the repository root and copy the recipe. Set `onnx_model` to `/path/to/new/export/model.onnx`, `cal_data_dir` to `/path/to/new/export/calibration` and `working_dir` to `/path/to/new/output` before compiling.

```bash
hb_config_generator -f -m /path/to/new/export/model.onnx --march nash-e
cp samples/vision/vit/conversion/recipes/vit-public-s100-20261105.yaml /path/to/new/config.yaml
# Update the three paths in config.yaml before compiling
hb_compile -c /path/to/new/config.yaml
```

Use INT16 max calibration at 0.9999, O1, one core and two compiler jobs.

<a id="validation"></a>
## Validation

- For CIFAR-10, check uint8 Y `[1,224,224,1]`, uint8 UV `[1,112,112,2]` and float32 output `[1,10]`. Compare predictions with ONNX on the same inputs, then evaluate CIFAR-10 accuracy.
- For ViT-B/16, inspect `export.json` for comparisons on three real images and a deterministic random input. Check the HBM for float32 `images [1,3,224,224]` and `logits [1,1000]`.

<a id="artifacts"></a>
## Artifacts

- CIFAR-10 produces `vit_cifar10_batch1/vit_cifar10_batch1.hbm`. Configure and build INT8 and INT16 separately, keeping each output in its own directory.
- The ViT-B/16 build writes `vit_tv_b16_imagenet1k_224_featuremap_int16_cpuptq_o1_20261105_nashe.hbm` under `working_dir`.

<a id="known-gaps"></a>
## Additional preparation

Keep the training checkpoint revision and calibration image list for each build. For published models, follow [model preparation](../model/README.md#preparation) and the [ViT-B/16 example](public-20261105.md).
