English | [简体中文](README_cn.md)

# ResNeXt conversion

<a id="source-model"></a>
## Source model

Export `resnext50_32x4d` from timm and simplify the ONNX graph with `onnxsim`. Record package versions, weight revisions and checksums.

For the timm variants, use the model cards below and verify each `model.safetensors` against [converted.json](converted.json).

- [`resnext50_32x4d.a1h_in1k` · `cc736cb09401`](https://huggingface.co/timm/resnext50_32x4d.a1h_in1k/blob/cc736cb0940158d05966023116d90fca4c38dae3/README.md)

<a id="directory"></a>
## Directory structure

```text
conversion/
├── recipes/  # Target-specific YAML files
├── converted_targets_20261103.json  # S-series models and digests
├── converted.json  # X5 timm checkpoints
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
└── ResNeXt50_32x4d_config.yaml  # Configuration
```

<a id="toolchain-targets"></a>
## Toolchain and targets

Use the X5 OpenExplorer toolchain with march `bayes-e`.

| YAML | ONNX path (conversion cwd) | Output path |
| --- | --- | --- |
| `ResNeXt50_32x4d_config.yaml` | `./ResNeXt50_32x4d.onnx` | `ResNeXt50_32x4d_224x224_nv12/ResNeXt50_32x4d_224x224_nv12.bin` |

Toolchain resources:

- [OE Docker environment](https://forum.d-robotics.cc/t/topic/35229)

### S-series recipes

Use S SDK 3.7.0 (hb_compile 3.5.3, HMCT 2.6.5, HBDK 4.7.5). Select one YAML for the target and variant. The [registry](converted_targets_20261103.json) lists the weights, ONNX graphs and digests.

| Variant | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-50-32x4d-a1h-in1k-s-int16-o1-20261103` | [`nash-e`](recipes/timm_50_32x4d_a1h_in1k_s_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/timm_50_32x4d_a1h_in1k_s_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/timm_50_32x4d_a1h_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="export"></a>
## ONNX export

Use the ONNX export example below. Prepare `ResNeXt50_32x4d.onnx` next to its YAML, RGB NCHW 1×3×224×224 nominal input; input_shape/name are empty and read from the graph.

### ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Install timm and ONNX in the same environment.

```shell
pip install timm onnx
```

Model transformation takes resnext50_32x4d as an example:

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.resnet import resnext50_32x4d

def count_parameters(onnx_model_path):
    # Load the ONNX model
    model = onnx.load(onnx_model_path)
    # Get the initializers (weights in the model)
    initializer = model.graph.initializer

    # Calculate the total number of parameters
    total_params = 0
    for tensor in initializer:
        # Get the dimensions of each weight
        dims = tensor.dims
        # Calculate the number of parameters in this weight (product of all dimensions)
        params = 1
        for dim in dims:
            params *= dim
        total_params += params

    return total_params

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model('resnext50_32x4d', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "ResNeXt50_32x4d.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        opset_version=11,
        verbose=True,
        input_names=["data"],  # Input name
        output_names=["output"],  # Output name
    )

    # Simplify the ONNX model
    model_simp, check = simplify(onnx_file_path)

    if check:
        print("Simplified model is valid.")
        simplified_onnx_file_path = "ResNeXt50_32x4d.onnx"
        onnx.save(model_simp, simplified_onnx_file_path)
        print(f"Simplified model saved to {simplified_onnx_file_path}")
    else:
        raise ValueError("Simplified model is invalid!")

    onnx_model_path = simplified_onnx_file_path  # Replace with your ONNX model path
    total_params = count_parameters(onnx_model_path)
    print(f"Total number of parameters in the model: {total_params}")
```

### Export a pinned timm checkpoint

Use PyTorch 2.8.0, timm 1.0.20, ONNX 1.17.0, ONNX Runtime 1.19.2, onnxsim 0.4.36 and safetensors. From the repository root, prepare 200 images in a fresh run directory and export the graph.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model resnext50_32x4d.a1h_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb --output /path/to/run/model.onnx
```

The exporter checks the checkpoint and compares PyTorch and ONNX Runtime on a real image and a deterministic random input. Keep `model.export.json` with the graph for calibration.

<a id="calibration"></a>
## Calibration

### Original X5 configuration

Place representative float32 RGB/NCHW inputs under `./calibration_data_rgb_f32`. Choose the dataset and count for your application. Check the value range against the exported graph before running the default calibration.

The NV12 runtime uses mean `123.675/116.28/103.53` and scale `0.01712475/0.017507/0.01742919`.

### X5 timm

For X5 timm recipes, use raw RGB/NCHW float32 files from the export step. Mapper applies normalization once.

### Calibration for S-series boards

From the repository root, use the same 200 photographs and the normalization values from the export. Set `--target` to the intended board. The S toolchain reads normalized float32 `.npy` tensors. Keep the NV12 mean and scale in the runtime recipe.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/run/calibration/normalized
```

<a id="compile"></a>
## Compile

In the OE environment, after the ONNX graph and calibration data are
prepared:

```bash
# cwd: repository root
cd samples/vision/resnext/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./ResNeXt50_32x4d.onnx
hb_mapper makertbin --model-type onnx --config ResNeXt50_32x4d_config.yaml
```

latency/O3 is kept. Output basenames match the published filenames; treat
a rebuilt `.bin` as equivalent only after comparing graph, bytes and
accuracy against the published artifact.

### X5 timm build

From the repository root, copy the YAML for the chosen variant. Run Mapper in the X5 OE container with `/path/to/run` as the working directory. The binary appears under `compiled/`.

```bash
cp samples/vision/resnext/conversion/recipes/timm-50-32x4d-a1h-in1k_x5.yaml /path/to/run/compile.yaml
# In the X5 OE container
cd /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S-series compilation

Place the exported graph at `./export/model.onnx` and the calibrated tensors under `./calibration/normalized/` in the build directory. Use the YAML for your board with the [staged compilation instructions](../../../../utils/tools/classification_conversion/README.md).

Run PTQ independently for each architecture, retain its BC and full NodeInfo, then compile the HBM and collect the OE report. Check `./compiled/model/` for the file named by `output_model_file_prefix`. INT16 quantization with O1 produces a float32 output of shape `[1,1000]`.

<a id="validation"></a>
## Post-conversion validation

### X5

Verify actual metadata, 224×224 packed NV12 and one F32 output squeezing to 1000 scores. A rebuilt model can be selected with the exact contract reference and an external path.

```bash
# cwd: repository root on X5; published-artifact smoke
bash samples/vision/resnext/model/download.sh x5 50_32x4d
python3 samples/vision/resnext/runtime/python/main.py --target x5 --variant 50_32x4d
```

### S-series boards

Inspect the compiled HBM with `hb_model_info`. Check for uint8 Y and UV input planes and 1,000 float32 logits. Use the [Python guide](../runtime/python/README.md#usage) to check model selection.

<a id="artifacts"></a>
## Artifacts

Published artifacts and landing paths: [model preparation](../model/README.md#artifacts).

<a id="known-gaps"></a>
## Additional preparation

Prepare representative calibration images and choose a checkpoint before building. For the original X5 YAML files, place the ONNX graph beside the YAML and supply `./calibration_data_rgb_f32`. Keep each build in a separate directory.
