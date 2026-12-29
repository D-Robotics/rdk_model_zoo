English | [简体中文](README_cn.md)

# GoogLeNet conversion

<a id="source-model"></a>
## Source model

For inference, prepare the published X5 deployment binary
(`googlenet_224x224_nv12.bin`) through the model guide. To build a
replacement, first prepare a matching ONNX graph, checkpoint revision,
and PTQ YAML.

For the S series, obtain the official TorchVision 0.21.0 checkpoint `googlenet-1378be20.pth` from the [upstream notice](UPSTREAM_NOTICE.md). Check the source revision, SHA-256 and BSD-3-Clause license there.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── recipes/  # Target-specific YAML files
├── converted_targets_20261103.json  # S-series models and digests
├── export.py  # TorchVision export
├── UPSTREAM_NOTICE.md  # Source and weights
├── licenses/  # TorchVision license
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="toolchain-targets"></a>
## Toolchain and targets

Use OpenExplorer Docker or the OE package on x86 Linux for X5. Download the offline image from the [D-Robotics developer forum](https://forum.d-robotics.cc/t/topic/35229).

Prepare the ONNX graph and PTQ configuration for `hb_mapper checker` and `hb_mapper makertbin`. The OE package also provides `hb_perf` and `hrt_model_exec`.

### S-series recipes

Use S SDK 3.7.0 (hb_compile 3.5.3, HMCT 2.6.5, HBDK 4.7.5). Select one YAML for the target and variant. The [registry](converted_targets_20261103.json) lists the weights, ONNX graphs and digests.

| Variant | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `torchvision-021-crop224-int16-o1-20261103` | [`nash-e`](recipes/torchvision_021_crop224_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/torchvision_021_crop224_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/torchvision_021_crop224_int16_o1_20261103_s600_model.yaml) |

<a id="export"></a>
## ONNX export

Export a GoogLeNet ONNX graph with the helper's runtime contract:
RGB/NCHW input at 224×224 before NV12 packing and 1000 classification
scores as output.

### TorchVision export for S-series boards

Use Torch 2.6.0 CPU, TorchVision 0.21.0 and ONNX Runtime 1.19.2. Prepare 200 raw float32 RGB crops with the [shared calibration tool](../../../../utils/tools/classification_conversion/README.md). Run the exporter from the repository root.

```bash
# Repository root; Torch 2.6.0 CPU / TorchVision 0.21.0 / ORT 1.19.2.
python3 samples/vision/googlenet/conversion/export.py \
  --checkpoint /path/to/googlenet-1378be20.pth \
  --calibration /path/to/frozen/raw-rgb-calibration --output /path/to/new-run/export
```

- Load all weights strictly with `transform_input=True` before removing the auxiliary heads.
- Resize the shorter edge to 256 with Pillow bicubic interpolation and center-crop 224×224 using rounded offsets. Apply ImageNet normalization.
- Compare PyTorch and ONNX Runtime on three photographs and seed-0 input. Require identical Top-5 order and logits within `atol=1e-4` and `rtol=1e-3`.

<a id="calibration"></a>
## Calibration

Prepare calibration images and preprocessing values for the selected graph
and its quantization recipe before running PTQ.

### Calibration for S-series boards

From the repository root, use the same 200 photographs and the normalization values from the export. Set `--target` to the intended board. The S toolchain reads normalized float32 `.npy` tensors. Keep the NV12 mean and scale in the runtime recipe.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/new-run/export/host-smoke.json \
  --output /path/to/run/calibration/normalized
```

<a id="compile"></a>
## Compile

A replacement build requires a matching ONNX graph and PTQ configuration. For inference, use the
published artifact route in [model/README.md](../model/README.md).

### S-series compilation

Place the exported graph at `./export/model.onnx` and the calibrated tensors under `./calibration/normalized/` in the build directory. Use the YAML for your board with the [staged compilation instructions](../../../../utils/tools/classification_conversion/README.md).

Run PTQ independently for each architecture, retain its BC and full NodeInfo, then compile the HBM and collect the OE report. Check `./compiled/model/` for the file named by `output_model_file_prefix`. INT16 quantization with O1 produces a float32 output of shape `[1,1000]`.

<a id="validation"></a>
## Post-conversion validation

### X5

The runtime protocol for any rebuilt model is an input tensor of
`1x3x224x224` before NV12 packing and an ImageNet-1k classification logits
output (one F32 vector squeezing to 1000 scores). A rebuilt model can be
selected with the exact contract reference and an external `--model-path`. The
functional check with the published artifact:

```bash
# cwd: repository root on X5
bash samples/vision/googlenet/model/download.sh x5 googlenet
python3 samples/vision/googlenet/runtime/python/main.py --target x5 --variant googlenet
```

### S-series boards

Inspect the compiled HBM with `hb_model_info`. Check for uint8 Y and UV input planes and 1,000 float32 logits. Use the [Python guide](../runtime/python/README.md#usage) to check model selection.

<a id="artifacts"></a>
## Artifacts

Published artifacts and landing paths: [model preparation](../model/README.md#artifacts).

<a id="known-gaps"></a>
## Additional preparation

For inference, prepare the published X5 model with [model/download.sh](../model/README.md). To build a replacement, prepare an ONNX graph that meets the runtime contract in [Source model](#source-model), prepare matching calibration data and normalization, and configure its PTQ YAML for the X5 OE toolchain. Run the sample runtime on the resulting artifact after compiling it.
