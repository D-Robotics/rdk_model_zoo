English | [简体中文](README_cn.md)

# RepViT conversion

<a id="source-model"></a>
## Source model

Use `timm.models.create_model` for repvit_m0_9/m1_0/m1_1, export with PyTorch and simplify with onnxsim. Record the timm/PyTorch versions, source revision and checkpoint digest.

For the timm variants, use the model cards below and verify each `model.safetensors` against [converted.json](converted.json).

- [`repvit_m0_9.dist_450e_in1k` · `c073717dd84b`](https://huggingface.co/timm/repvit_m0_9.dist_450e_in1k/blob/c073717dd84b5af671dd51b187b99ac55b2af4f0/README.md)
- [`repvit_m1_0.dist_450e_in1k` · `0e20f9f1bfa9`](https://huggingface.co/timm/repvit_m1_0.dist_450e_in1k/blob/0e20f9f1bfa9772e63b813835bab2d6f0d168f89/README.md)
- [`repvit_m1_1.dist_450e_in1k` · `ff441038a429`](https://huggingface.co/timm/repvit_m1_1.dist_450e_in1k/blob/ff441038a42982fff1c8c75be7c794f9ba76db72/README.md)

<a id="directory"></a>
## Directory structure

```text
conversion/
├── recipes/  # Target-specific YAML files
├── converted_targets_20261103.json  # S-series models and digests
├── converted.json  # X5 timm checkpoints
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── RepViT_m0_9_config.yaml  # Configuration
├── RepViT_m1_0_config.yaml  # Configuration
└── RepViT_m1_1_config.yaml  # Configuration
```

<a id="toolchain-targets"></a>
## Toolchain and targets

3 YAML configurations target X5 march `bayes-e`. Record the OE version used for compilation.

| Config | ONNX input path | Working directory | Compiled basename |
| --- | --- | --- | --- |
| `RepViT_m0_9_config.yaml` | `./repvit_m0_9.onnx` | `RepViT_224x224_nv12` | `RepViT_224x224_nv12.bin` |
| `RepViT_m1_0_config.yaml` | `./repvit_m1_0.onnx` | `RepViT_224x224_nv12` | `RepViT_224x224_nv12.bin` |
| `RepViT_m1_1_config.yaml` | `./repvit_m1_1.onnx` | `RepViT_224x224_nv12` | `RepViT_224x224_nv12.bin` |

Toolchain resources:

- [OE Docker environment](https://forum.d-robotics.cc/t/topic/35229)

### S-series recipes

Use S SDK 3.7.0 (hb_compile 3.5.3, HMCT 2.6.5, HBDK 4.7.5). Select one YAML for the target and variant. The [registry](converted_targets_20261103.json) lists the weights, ONNX graphs and digests.

| Variant | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | [`nash-e`](recipes/timm_m0_9_dist_450e_in1k_s_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/timm_m0_9_dist_450e_in1k_s_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/timm_m0_9_dist_450e_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | [`nash-e`](recipes/timm_m1_0_dist_450e_in1k_s_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/timm_m1_0_dist_450e_in1k_s_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/timm_m1_0_dist_450e_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | [`nash-e`](recipes/timm_m1_1_dist_450e_in1k_s_int16_o1_20261103_s100_model.yaml) | [`nash-m`](recipes/timm_m1_1_dist_450e_in1k_s_int16_o1_20261103_s100p_model.yaml) | [`nash-p`](recipes/timm_m1_1_dist_450e_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="export"></a>
## ONNX export

Export the matching graph to the table path with nominal RGB/NCHW 1×3×224×224 input and ImageNet-1k output. YAML `input_shape` and `input_name` are empty, so inspect the graph for its actual dimensions and names.

### ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Install timm and ONNX in the same environment.

```shell
pip install timm onnx
```

Model transformation takes repvit_m0_9 as an example, and the other two models are the same:

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.repvit import repvit_m0_9, repvit_m1_0, repvit_m1_1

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
    model = create_model('repvit_m0_9', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "repvit_m0_9.onnx"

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
        simplified_onnx_file_path = "repvit_m0_9.onnx"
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
python3 utils/tools/classification_conversion/export.py --model repvit_m0_9.dist_450e_in1k \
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

In the OE environment, after the ONNX graph and calibration data
prerequisites are supplied:

```bash
# cwd: repository root, then conversion directory
cd samples/vision/repvit/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./repvit_m0_9.onnx
hb_mapper makertbin --model-type onnx --config RepViT_m0_9_config.yaml
```

Expected output for this config: `RepViT_224x224_nv12/RepViT_224x224_nv12.bin`. These X5 configs use latency/O3. All three original variants share the same working directory and output basename, without a variant suffix; isolate builds to avoid overwriting. YAML removes Quantize/Dequantize/Transpose/Cast/Reshape nodes. Validate the transformed graph rather than assuming these removals preserve semantics for an arbitrary new export.

### X5 timm build

From the repository root, copy the YAML for the chosen variant. Run Mapper in the X5 OE container with `/path/to/run` as the working directory. The binary appears under `compiled/`.

```bash
cp samples/vision/repvit/conversion/recipes/timm-m0-9-dist-450e-in1k_x5.yaml /path/to/run/compile.yaml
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

Before inference, verify the packed NV12 geometry 224×224 and an F32
score output squeezing to (1000,). Example for the first variant:

```bash
# cwd: repository root on X5
python3 samples/vision/repvit/runtime/python/main.py --target x5 \
  --asset-id x5:repvit:RepViT_m0_9_224x224_nv12.bin \
  --model-path samples/vision/repvit/conversion/RepViT_224x224_nv12/RepViT_224x224_nv12.bin \
  --test-img samples/vision/repvit/test_data/yurt.JPEG
```

Select the artifact's matching target and qualified reference. Compare the compiled model's outputs and dataset accuracy with the float model before using it.

### S-series boards

Inspect the compiled HBM with `hb_model_info`. Check for uint8 Y and UV input planes and 1,000 float32 logits. Use the [Python guide](../runtime/python/README.md#usage) to check model selection.

<a id="artifacts"></a>
## Artifacts

Compiled paths are listed above. Published files and per-variant targets are listed in [model preparation](../model/README.md#artifacts); downloads land in the sample model directory. Store each compiled model with its variant name and compilation configuration.

<a id="known-gaps"></a>
## Additional preparation

Prepare representative calibration images and choose a checkpoint before building. For the original X5 YAML files, place the ONNX graph beside the YAML and supply `./calibration_data_rgb_f32`. Keep each build in a separate directory.
