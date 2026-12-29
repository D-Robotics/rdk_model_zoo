English | [简体中文](README_cn.md)

# RepVGG conversion

<a id="source-model"></a>
## Source model

Use the official RepVGG flow: create the selected model with `create_RepVGG_B1g2(deploy=False)`, run `repvgg_model_convert`, then export ONNX. Record the source revision, PyTorch version and checkpoint digest.

### Pinned timm checkpoints and recipes

For a `timm-` variant, follow the [timm conversion steps](#timm-conversion). Download `model.safetensors` from the selected revision and verify its SHA-256 against [converted.json](converted.json). The other X5 variants use the base configurations in this directory.

For S-series variants, append `-s-int16-o1-20261103` to the X5 variant name and use the YAML for the target board. See [S-series model records](converted_targets_20261103.json) for ONNX, calibration, compiler and output hashes.

| X5 variant | Checkpoint revision | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-a0-rvgg-in1k` | [e292d220aa8b](https://huggingface.co/timm/repvgg_a0.rvgg_in1k/blob/e292d220aa8b811232037f8aa6d6c8c552dbd0c0/README.md) | [YAML](recipes/timm-a0-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_a0_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_a0_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_a0_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-a1-rvgg-in1k` | [a08d66137071](https://huggingface.co/timm/repvgg_a1.rvgg_in1k/blob/a08d661370717300608086640790e6a4f54ac802/README.md) | [YAML](recipes/timm-a1-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_a1_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_a1_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_a1_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-a2-rvgg-in1k` | [87d4d383cb45](https://huggingface.co/timm/repvgg_a2.rvgg_in1k/blob/87d4d383cb45031cb9fa2fc8ddca73fd6649240f/README.md) | [YAML](recipes/timm-a2-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_a2_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_a2_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_a2_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b0-rvgg-in1k` | [cad20ccf7d40](https://huggingface.co/timm/repvgg_b0.rvgg_in1k/blob/cad20ccf7d400643ebb88cc9403ec97d101e6531/README.md) | [YAML](recipes/timm-b0-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_b0_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b0_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b0_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b1g4-rvgg-in1k` | [54ad9d95acf3](https://huggingface.co/timm/repvgg_b1g4.rvgg_in1k/blob/54ad9d95acf3a556fa8c9a38a58c4ff0a352666a/README.md) | [YAML](recipes/timm-b1g4-rvgg-in1k_x5.yaml) | [YAML](recipes/timm_b1g4_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b1g4_rvgg_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b1g4_rvgg_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── converted.json  # Pinned checkpoints and X5 exports
├── converted_targets_20261103.json  # S-series build records
├── recipes/  # Board-specific timm configurations
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── RepVGG_A0_config.yaml  # Configuration
├── RepVGG_A1_config.yaml  # Configuration
├── RepVGG_A2_config.yaml  # Configuration
├── RepVGG_B0_config.yaml  # Configuration
├── RepVGG_B1g2_config.yaml  # Configuration
└── RepVGG_B1g4_config.yaml  # Configuration
```

<a id="toolchain-targets"></a>
## Toolchain and targets

The following export, calibration and compile examples use the X5 base configurations. For `timm-` models, see [X5 and S-series recipes](#timm-conversion).

6 YAML configurations target X5 march `bayes-e`. Record the OE version used for compilation.

| Config | ONNX input path | Working directory | Compiled basename |
| --- | --- | --- | --- |
| `RepVGG_A0_config.yaml` | `./RepVGG-A0.onnx` | `RepVGG-A0_224x224_nv12` | `RepVGG-A0_224x224_nv12.bin` |
| `RepVGG_A1_config.yaml` | `./RepVGG-A1.onnx` | `RepVGG-A1_224x224_nv12` | `RepVGG-A1_224x224_nv12.bin` |
| `RepVGG_A2_config.yaml` | `./RepVGG-A2.onnx` | `RepVGG-A2_224x224_nv12` | `RepVGG-A2_224x224_nv12.bin` |
| `RepVGG_B0_config.yaml` | `./RepVGG-B0.onnx` | `RepVGG-B0_224x224_nv12` | `RepVGG-B0_224x224_nv12.bin` |
| `RepVGG_B1g2_config.yaml` | `./RepVGG-B1g2.onnx` | `RepVGG-B1g2_224x224_nv12` | `RepVGG-B1g2_224x224_nv12.bin` |
| `RepVGG_B1g4_config.yaml` | `./RepVGG-B1g4.onnx` | `RepVGG-B1g4_224x224_nv12` | `RepVGG-B1g4_224x224_nv12.bin` |

[Download the OE Docker image](https://forum.d-robotics.cc/t/topic/35229)

<a id="export"></a>
## ONNX export

Use the official RepVGG flow: create the selected model with `create_RepVGG_B1g2(deploy=False)`, run `repvgg_model_convert`, then export ONNX. Record the source revision, PyTorch version and checkpoint digest.

Export the matching graph to the table path with nominal RGB/NCHW 1×3×224×224 input and ImageNet-1k output. YAML `input_shape` and `input_name` are empty, so inspect the graph for its actual dimensions and names.

### ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Export uses the official RepVGG implementation. Install the example dependencies:

```shell
pip install timm onnx
```

From the Model Zoo repository root, clone the RepVGG source:

```shell
git clone https://github.com/DingXiaoH/RepVGG.git
```

Obtain `RepVGG-B1g2-train.pth` from the pretrained-model links in the [official RepVGG repository](https://github.com/DingXiaoH/RepVGG) and place it in the cloned `RepVGG/` directory, or set `model_path` below to its absolute path. Save this code as `RepVGG/export_onnx.py`.

This example exports RepVGG-B1g2. For another variant, select its matching constructor and checkpoint:

```Python
from repvgg import *
import torch
import onnx
import torch.onnx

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
    model_path = "RepVGG-B1g2-train.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_RepVGG_B1g2(deploy=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model = repvgg_model_convert(model)

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "RepVGG-B1g2.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        opset_version=11,
        verbose=True,
        input_names=["data"],  # input name
        output_names=["output"],  # output name
    )

    param_count = count_parameters(onnx_file_path)
    print(f'Total number of parameters: {param_count}')
```

Run from the Model Zoo repository root, then copy the exported ONNX into the conversion directory:

```bash
cd RepVGG
python3 export_onnx.py
cp RepVGG-B1g2.onnx ../samples/vision/repvgg/conversion/
cd ..
```

<a id="calibration"></a>
## Calibration

All YAMLs require `./calibration_data_rgb_f32` (float32, calibration default), RGB/NCHW training input and NV12 runtime input. Mean 123.675/116.28/103.53; scale 0.01712475/0.017507/0.01742919. Select representative images and generate RGB float32 calibration data using the graph and YAML normalization settings.

<a id="compile"></a>
## Compile

The A0 commands below require `RepVGG-A0.onnx`. For the B1g2 example above, use `./RepVGG-B1g2.onnx` with checker and `RepVGG_B1g2_config.yaml` with makertbin.

In the OE environment, after the ONNX graph and calibration data
prerequisites are supplied:

```bash
# cwd: repository root, then conversion directory
cd samples/vision/repvgg/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./RepVGG-A0.onnx
hb_mapper makertbin --model-type onnx --config RepVGG_A0_config.yaml
```

Expected output for this config: `RepVGG-A0_224x224_nv12/RepVGG-A0_224x224_nv12.bin`. All configs use latency/O3. Each variant has a distinct directory/prefix, using `RepVGG-A0` etc. Compiled basenames use a hyphen while the published filenames use an underscore. Every YAML also removes Quantize/Dequantize/Transpose/Cast/Reshape nodes and enables dump_calibration_data. Verify graph semantics after these transformations; compare the transformed graph outputs with the floating model.

<a id="timm-conversion"></a>
### Convert a pinned timm model

Use a new working directory for each model. From the repository root, replace the example paths with your image directory, checkpoint and working directory. The [shared conversion guide](../../../../utils/tools/classification_conversion/README.md) lists the export dependencies and SDK settings.

**Export and X5 compilation.** Prepare 200 images with Pillow bicubic resizing to a 256-pixel short edge and a centered 224×224 crop. X5 uses raw RGB float32 NCHW bytes. The mapper applies the checkpoint normalization once.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model repvgg_a0.rvgg_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/repvgg/conversion/recipes/timm-a0-rvgg-in1k_x5.yaml /path/to/run/compile.yaml
# In the X5 OE container
cd /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

The exporter compares the PyTorch and ONNX outputs on a random input and a calibration image. Keep `model.onnx` and `model.export.json` together. X5 writes the `.bin` under `compiled/`.

**S100 / S100P / S600.** Reuse the exported graph and normalization from the same checkpoint. Run the next commands from the repository root. The S SDK reads normalized ONNX inputs as `.npy` files. The NV12 runtime still uses the mean and scale in the recipe.

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/repvgg/conversion/recipes/timm_a0_rvgg_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/s-run/calibration/normalized
```

Use S SDK 3.7.0 (hb_compile 3.5.3, HMCT 2.6.5, HBDK 4.7.5). For S100P or S600, switch both the YAML and `--target`. Build each target separately using its own PTQ, BC, full NodeInfo and OE reports.

Use the [staged compilation commands](../../../../utils/tools/classification_conversion/README.md) with the working directory mounted at `/work`. Copy `compile.yaml` to `ptq.yaml` and set its `working_dir` to `/work/ptq-output`. Set `working_dir` in `compile.yaml` to `/work/compiled`. Replace `MODEL` with the YAML output prefix.

The S-series recipes use INT16 activations and O1 optimization. Inspect the compiled `.hbm` with `hb_model_info` and check for separate NV12 planes and a float32 output of shape `[1,1000]`.

<a id="validation"></a>
## Post-conversion validation

Before inference, verify the packed NV12 geometry 224×224 and an F32
score output squeezing to (1000,). Example for the first variant:

```bash
# cwd: repository root on X5
python3 samples/vision/repvgg/runtime/python/main.py --target x5 \
  --asset-id x5:repvgg:RepVGG_A0_224x224_nv12.bin \
  --model-path samples/vision/repvgg/conversion/RepVGG-A0_224x224_nv12/RepVGG-A0_224x224_nv12.bin \
  --test-img samples/vision/repvgg/test_data/gooze.JPEG
```

Select the artifact's matching target and qualified reference. Compare the compiled model's outputs and dataset accuracy with the float model before using it.

<a id="artifacts"></a>
## Artifacts

Compiled paths are listed above. Published files and per-variant targets are listed in [model preparation](../model/README.md#artifacts); downloads land in the sample model directory. Store each compiled model with its variant name and compilation configuration.

See the [model file table](../model/README.md#artifacts) for the deployment filename of each `timm-` variant and target.

<a id="known-gaps"></a>
## Additional preparation

- Load the matching RepVGG training checkpoint, create the selected model with `deploy=False`, and run `repvgg_model_convert` before ONNX export.
- Export the graph at the path in the selected YAML with RGB/NCHW 1×3×224×224 input and ImageNet-1k output; inspect input names and shapes before compilation.
- Prepare `./calibration_data_rgb_f32` as float32 RGB data using mean `123.675/116.28/103.53` and scale `0.01712475/0.017507/0.01742919`.
- Each YAML writes a variant-specific directory; use the manifest filename when saving the deployment artifact.
