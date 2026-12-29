English | [简体中文](README_cn.md)

# MobileOne conversion

<a id="source-model"></a>
## Source model

Use the upstream apple/ml-mobileone flow: load the matching unfused checkpoint (for example `mobileone_s0_unfused.pth.tar`), apply `reparameterize_model(model)`, then export and simplify ONNX. Record the selected upstream revision, package versions and checkpoint digest for each build.

### Pinned timm checkpoints and recipes

For a `timm-` variant, follow the [timm conversion steps](#timm-conversion). Download `model.safetensors` from the selected revision and verify its SHA-256 against [converted.json](converted.json). The other X5 variants use the base configurations in this directory.

For S-series variants, append `-s-int16-o1-20261103` to the X5 variant name and use the YAML for the target board. See [S-series model records](converted_targets_20261103.json) for ONNX, calibration, compiler and output hashes.

| X5 variant | Checkpoint revision | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-s0-apple-in1k` | [2f1da1a4433b](https://huggingface.co/timm/mobileone_s0.apple_in1k/blob/2f1da1a4433b0636bace873cab611c9ee90d40de/README.md) | [YAML](recipes/timm-s0-apple-in1k_x5.yaml) | [YAML](recipes/timm_s0_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s0_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s0_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s1-apple-in1k` | [c4a13fe645a4](https://huggingface.co/timm/mobileone_s1.apple_in1k/blob/c4a13fe645a42cbb683439dfb1934c815155f2a0/README.md) | [YAML](recipes/timm-s1-apple-in1k_x5.yaml) | [YAML](recipes/timm_s1_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s1_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s1_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s2-apple-in1k` | [0cd6548c3117](https://huggingface.co/timm/mobileone_s2.apple_in1k/blob/0cd6548c311753d2dd525d414c22fce35738264c/README.md) | [YAML](recipes/timm-s2-apple-in1k_x5.yaml) | [YAML](recipes/timm_s2_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s2_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s2_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s3-apple-in1k` | [29a687f5d735](https://huggingface.co/timm/mobileone_s3.apple_in1k/blob/29a687f5d735adb9ee23667dce14b60e8eaa6e88/README.md) | [YAML](recipes/timm-s3-apple-in1k_x5.yaml) | [YAML](recipes/timm_s3_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s3_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s3_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s4-apple-in1k` | [f4dfe4c260ea](https://huggingface.co/timm/mobileone_s4.apple_in1k/blob/f4dfe4c260ea8d7d07ac6c06042fe254efdd329a/README.md) | [YAML](recipes/timm-s4-apple-in1k_x5.yaml) | [YAML](recipes/timm_s4_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s4_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s4_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── converted.json  # Pinned checkpoints and X5 exports
├── converted_targets_20261103.json  # S-series build records
├── recipes/  # Board-specific timm configurations
├── MobileOne_S0_config.yaml  # Configuration
├── MobileOne_S1_config.yaml  # Configuration
├── MobileOne_S2_config.yaml  # Configuration
├── MobileOne_S3_config.yaml  # Configuration
├── MobileOne_S4_config.yaml  # Configuration
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="toolchain-targets"></a>
## Toolchain and targets

The following export, calibration and compile examples use the X5 base configurations. For `timm-` models, see [X5 and S-series recipes](#timm-conversion).

5 YAML configurations target X5 march `bayes-e`. Record the OE version used for compilation.

| Config | ONNX input path | Working directory | Compiled basename |
| --- | --- | --- | --- |
| `MobileOne_S0_config.yaml` | `./mobileone_s0.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |
| `MobileOne_S1_config.yaml` | `./mobileone_s1.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |
| `MobileOne_S2_config.yaml` | `./mobileone_s2.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |
| `MobileOne_S3_config.yaml` | `./mobileone_s3.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |
| `MobileOne_S4_config.yaml` | `./mobileone_s4.onnx` | `MobileOne_224x224_nv12_int8` | `MobileOne_224x224_nv12.bin` |

[Download the OE Docker image](https://forum.d-robotics.cc/t/topic/35229)

<a id="export"></a>
## ONNX export

Use the upstream apple/ml-mobileone flow: load the matching unfused checkpoint (for example `mobileone_s0_unfused.pth.tar`), apply `reparameterize_model(model)`, then export and simplify ONNX. Record the selected upstream revision, package versions and checkpoint digest for each build.

Export the matching graph to the table path with nominal RGB/NCHW 1×3×224×224 input and ImageNet-1k output. YAML `input_shape` and `input_name` are empty, so inspect the graph for its actual dimensions and names.

### ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Install the export dependencies in your PyTorch environment.

```shell
pip install timm onnx
```

Download the upstream model code.

```shell
git clone https://github.com/apple/ml-mobileone.git
```

Model transformation takes mobileone_s0 as an example, and the other four models are the same:

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify

from mobileone import *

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
    model_path = "mobileone_s0_unfused.pth.tar"
    model = mobileone(variant='s0')
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    model = reparameterize_model(model)

    # print(model)

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "mobileone_s0.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        opset_version=11,
        verbose=True,
        input_names=["data"],  # input name
        output_names=["output"],  # output name
        keep_initializers_as_inputs=True
    )

    # Simplify the ONNX model
    model_simp, check = simplify(onnx_file_path)

    if check:
        print("Simplified model is valid.")
        simplified_onnx_file_path = "mobileone_s0.onnx"
        onnx.save(model_simp, simplified_onnx_file_path)
        print(f"Simplified model saved to {simplified_onnx_file_path}")
    else:
        print("Simplified model is invalid!")

    onnx_model_path = simplified_onnx_file_path  # Replace with your ONNX model path
    total_params = count_parameters(onnx_model_path)
    print(f"Total number of parameters in the model: {total_params}")
```

<a id="calibration"></a>
## Calibration

All YAMLs require `./calibration_data_rgb_f32` (float32, calibration default), RGB/NCHW training input and NV12 runtime input. Mean 123.675/116.28/103.53; scale 0.01712475/0.017507/0.01742919. Select representative images and generate RGB float32 calibration data using the graph and YAML normalization settings.

<a id="compile"></a>
## Compile

In the OE environment, after the ONNX graph and calibration data
prerequisites are supplied:

```bash
# cwd: repository root, then conversion directory
cd samples/vision/mobileone/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./mobileone_s0.onnx
hb_mapper makertbin --model-type onnx --config MobileOne_S0_config.yaml
```

Expected output for this config: `MobileOne_224x224_nv12_int8/MobileOne_224x224_nv12.bin`. All configs use latency/O3. All variants share `MobileOne_224x224_nv12_int8` and the `MobileOne_224x224_nv12` prefix; isolate builds and preserve variant identity. YAML requests 32 compiler jobs: size the build host accordingly. No node-removal override or debug_mode is set.

<a id="timm-conversion"></a>
### Convert a pinned timm model

Use a new working directory for each model. From the repository root, replace the example paths with your image directory, checkpoint and working directory. The [shared conversion guide](../../../../utils/tools/classification_conversion/README.md) lists the export dependencies and SDK settings.

**Export and X5 compilation.** Prepare 200 images with Pillow bicubic resizing to a 256-pixel short edge and a centered 224×224 crop. X5 uses raw RGB float32 NCHW bytes. The mapper applies the checkpoint normalization once.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model mobileone_s0.apple_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/mobileone/conversion/recipes/timm-s0-apple-in1k_x5.yaml /path/to/run/compile.yaml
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
cp samples/vision/mobileone/conversion/recipes/timm_s0_apple_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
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
python3 samples/vision/mobileone/runtime/python/main.py --target x5 \
  --asset-id x5:mobileone:MobileOne_S0_224x224_nv12.bin \
  --model-path samples/vision/mobileone/conversion/MobileOne_224x224_nv12_int8/MobileOne_224x224_nv12.bin \
  --test-img samples/vision/mobileone/test_data/tiger_beetle.JPEG
```

Select the artifact's matching target and qualified reference. Compare the compiled model's outputs and dataset accuracy with the float model before using it.

<a id="artifacts"></a>
## Artifacts

Compiled paths are listed above. Published files and per-variant targets are listed in [model preparation](../model/README.md#artifacts); downloads land in the sample model directory. Store each compiled model with its variant name and compilation configuration.

See the [model file table](../model/README.md#artifacts) for the deployment filename of each `timm-` variant and target.

<a id="known-gaps"></a>
## Additional preparation

- For a MobileOne rebuild, load the matching unfused checkpoint (for example `mobileone_s0_unfused.pth.tar`), apply `reparameterize_model(model)`, and export/simplify an RGB/NCHW 1×3×224×224 graph at the path in the selected YAML.
- Prepare float32 RGB calibration data at `./calibration_data_rgb_f32` using the YAML mean `123.675/116.28/103.53`, scale `0.01712475/0.017507/0.01742919`, and `default` calibration.
- Use the X5 `bayes-e` configurations and record the actual framework and OE versions when building.
