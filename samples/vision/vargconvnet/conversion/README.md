English | [简体中文](README_cn.md)

# VargConvNet conversion

<a id="source-model"></a>
## Source model

For inference, download the [X5 binary](../model/README.md#preparation). To build your own model, start with a trained checkpoint, the matching model definition and an X5 PTQ configuration. The [VarGNet paper](https://arxiv.org/abs/1907.05653) describes the architecture.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="toolchain-targets"></a>
## Toolchain and targets

The published target is X5; compile replacement models with an X5 OE toolchain and matching PTQ configuration.

Toolchain resources:

- [OE Docker environment](https://forum.d-robotics.cc/t/topic/35229)

<a id="export"></a>
## ONNX export

The helper expects nominal RGB/NCHW 224×224 input before NV12 packing and returns 1,000 classification scores. Export a matching graph with this I/O contract.

<a id="calibration"></a>
## Calibration

Prepare calibration data from the selected model inputs and normalization recipe, then configure the matching PTQ settings.

<a id="compile"></a>
## Compile

For inference, prepare the published artifact as described in [model/README.md](../model/README.md). A replacement build needs an ONNX graph and PTQ configuration for the X5 OE toolchain.

<a id="validation"></a>
## Post-conversion validation

Verify actual metadata, 224×224 packed NV12 and one F32 output squeezing to 1000 scores. A rebuilt model can be selected with the exact contract reference and an external path.

```bash
# cwd: repository root on X5; published-artifact smoke
bash samples/vision/vargconvnet/model/download.sh x5 vargconvnet
python3 samples/vision/vargconvnet/runtime/python/main.py --target x5 --variant vargconvnet
```

<a id="artifacts"></a>
## Artifacts

Published artifacts and landing paths: [model preparation](../model/README.md#artifacts).

<a id="known-gaps"></a>
## Additional preparation

For inference, prepare the published X5 artifact through [model/README.md](../model/README.md). A replacement build requires an ONNX graph matching the helper's nominal RGB/NCHW 224×224 input and 1,000 classification scores, a matching PTQ configuration, and calibration data following that graph's normalization. Use the X5 OE toolchain and validate the compiled model through the sample runtime.
