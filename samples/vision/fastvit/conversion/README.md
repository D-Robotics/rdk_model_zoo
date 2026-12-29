English | [简体中文](README_cn.md)

# FastViT conversion

The X5 base variants use four reference PTQ
YAMLs (`FastViT_{S12,SA12,T12,T8}_config.yaml`). Prepare variant-matched ONNX graphs and calibration data at the paths specified by each YAML, then use the OE compile steps below.

The YAML `onnx_model` fields point to the common model-zoo path outside this sample tree, and all four configs share `output_model_file_prefix: 'FastViT_224x224_nv12'`. Prepare each graph at its configured path and name the compiled output for the selected variant.

<a id="source-model"></a>
## Source model

FastViT S12/SA12/T12/T8 (paper [FastViT: A Fast Hybrid Vision Transformer
using Structural
Reparameterization](https://arxiv.org/abs/2303.14189)). The YAMLs consume ONNX graphs from the shared `01_common` model zoo; place the selected FastViT variant at the configured path or update `onnx_model`.

### Pinned timm checkpoints and recipes

For a `timm-` variant, follow the [timm conversion steps](#timm-conversion). Download `model.safetensors` from the selected revision and verify its SHA-256 against [converted.json](converted.json). The other X5 variants use the base configurations in this directory.

For S-series variants, append `-s-int16-o1-20261103` to the X5 variant name and use the YAML for the target board. See [S-series model records](converted_targets_20261103.json) for ONNX, calibration, compiler and output hashes.

| X5 variant | Checkpoint revision | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-t8-apple-in1k` | [cbc6c66a2490](https://huggingface.co/timm/fastvit_t8.apple_in1k/blob/cbc6c66a249060c66b8236284c7c3998e900e944/README.md) | [YAML](recipes/timm-t8-apple-in1k_x5.yaml) | [YAML](recipes/timm_t8_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t8_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t8_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-t12-apple-in1k` | [7630f7ea7919](https://huggingface.co/timm/fastvit_t12.apple_in1k/blob/7630f7ea7919657fcfcf7f84808793b8c3b39e1d/README.md) | [YAML](recipes/timm-t12-apple-in1k_x5.yaml) | [YAML](recipes/timm_t12_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t12_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t12_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s12-apple-in1k` | [662e9e267777](https://huggingface.co/timm/fastvit_s12.apple_in1k/blob/662e9e2677774a03870672a03974c6a3cfe575ac/README.md) | [YAML](recipes/timm-s12-apple-in1k_x5.yaml) | [YAML](recipes/timm_s12_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s12_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s12_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-sa12-apple-in1k` | [4f87441b01b5](https://huggingface.co/timm/fastvit_sa12.apple_in1k/blob/4f87441b01b509bc759497692b7d342c2999923b/README.md) | [YAML](recipes/timm-sa12-apple-in1k_x5.yaml) | [YAML](recipes/timm_sa12_apple_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_sa12_apple_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_sa12_apple_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── converted.json  # Pinned checkpoints and X5 exports
├── converted_targets_20261103.json  # S-series build records
├── recipes/  # Board-specific timm configurations
├── FastViT_S12_config.yaml  # Configuration
├── FastViT_SA12_config.yaml  # Configuration
├── FastViT_T12_config.yaml  # Configuration
├── FastViT_T8_config.yaml  # Configuration
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="toolchain-targets"></a>
## Toolchain and targets

The following export, calibration and compile examples use the X5 base configurations. For `timm-` models, see [X5 and S-series recipes](#timm-conversion).

Run model conversion on an x86 Linux host inside the RDK X5 OpenExplorer
Docker (march `bayes-e`). Prepare the toolchain with `hb_mapper`, `hb_perf`, and `hrt_model_exec`; offline Docker images are available from the D-Robotics developer forum ([topic 35229](https://forum.d-robotics.cc/t/topic/35229)).

<a id="export"></a>
## Export

Use `timm` to export ONNX for the selected FastViT variant:

1. Create the target FastViT model with `timm.models.create_model`, such
   as `fastvit_t8`, `fastvit_t12`, `fastvit_s12`, or `fastvit_sa12`.
2. Export the model with `torch.onnx.export`.
3. Simplify the ONNX model with `onnxsim.simplify`.
4. Compile the simplified ONNX model in the OE environment (see Compile).

The configs expect their ONNX inputs at
`../../../01_common/model_zoo/mapper/classification/FastViT/fastvit_<variant>.onnx`
— a path outside this sample that this repository does not carry.
Regenerating an input requires either restoring that layout or adjusting
`onnx_model`.

### ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Install the export dependencies in your PyTorch environment.

```shell
pip install timm onnx
```

Model transformation takes fastvit_t8 as an example, and the other three models are the same:

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.fastvit import fastvit_s12, fastvit_sa12, fastvit_t8, fastvit_t12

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
    model = create_model('fastvit_t8', pretrained=True)
    model.eval()

    # print the model structure

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "fastvit_t8.onnx"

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
        simplified_onnx_file_path = "fastvit_t8.onnx"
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

All four YAMLs use `./calibration_data_rgb_f32` (float32 RGB `.npy`) and use
`calibration_type: 'default'`. Equivalent data must follow the YAML
numerics (mean `123.675 116.28 103.53`, scale `0.01712475 0.017507
0.01742919`, 224x224).

<a id="compile"></a>
## Compile

In the OE environment, with both inputs prepared (S12 shown; the other
variants substitute their own config):

```bash
# cwd: this conversion directory
# input: the external 01_common ONNX (see additional preparation) + ./calibration_data_rgb_f32
# output: working_dir 'FastViT_224x224_nv12_mix', emitted
#         FastViT_224x224_nv12.bin — rename required, see additional preparation
hb_mapper checker --config FastViT_S12_config.yaml
hb_mapper makertbin --config FastViT_S12_config.yaml
```

All four YAMLs set `compile_mode: 'latency'` / `optimize_level: 'O3'` and
place reparametrized-attention/MLP nodes on the BPU with int16 I/O via
`node_info` (5/6/4/10 placements for S12/SA12/T12/T8). None carries
`debug_mode` or `set_all_nodes_int16`.

<a id="timm-conversion"></a>
### Convert a pinned timm model

Use a new working directory for each model. From the repository root, replace the example paths with your image directory, checkpoint and working directory. The [shared conversion guide](../../../../utils/tools/classification_conversion/README.md) lists the export dependencies and SDK settings.

**Export and X5 compilation.** Prepare 200 images with Pillow bicubic resizing to a 256-pixel short edge and a centered 224×224 crop. X5 uses raw RGB float32 NCHW bytes. The mapper applies the checkpoint normalization once.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model fastvit_t8.apple_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/fastvit/conversion/recipes/timm-t8-apple-in1k_x5.yaml /path/to/run/compile.yaml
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
cp samples/vision/fastvit/conversion/recipes/timm_t8_apple_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/s-run/calibration/normalized
```

Use S SDK 3.7.0 (hb_compile 3.5.3, HMCT 2.6.5, HBDK 4.7.5). For S100P or S600, switch both the YAML and `--target`. Build each target separately using its own PTQ, BC, full NodeInfo and OE reports.

Use the [staged compilation commands](../../../../utils/tools/classification_conversion/README.md) with the working directory mounted at `/work`. Copy `compile.yaml` to `ptq.yaml` and set its `working_dir` to `/work/ptq-output`. Set `working_dir` in `compile.yaml` to `/work/compiled`. Replace `MODEL` with the YAML output prefix.

The S-series recipes use INT16 activations and O1 optimization. Inspect the compiled `.hbm` with `hb_model_info` and check for separate NV12 planes and a float32 output of shape `[1,1000]`.

<a id="validation"></a>
## Validation

Inspect the X5 model with `hb_perf` and `hrt_model_exec` in OE. Check the `1x3x224x224` input before NV12 packing and the 1,000 ImageNet logits. Run the [Python CLI](../runtime/python/README.md) from the repository root on X5.

```bash
python3 samples/vision/fastvit/runtime/python/main.py --target x5 \
  --asset-id x5:fastvit:FastViT_S12_224x224_nv12.bin \
  --model-path samples/vision/fastvit/conversion/FastViT_224x224_nv12_mix/FastViT_224x224_nv12.bin
```

<a id="artifacts"></a>
## Recipe files

Use these SHA-256 digests to verify the four X5 base configurations.

| File | SHA-256 |
| --- | --- |
| `FastViT_S12_config.yaml` | `50c5b40ab3d801ad72eae45a6927dcce4074cf48af90d62d0b974236d46eb8d2` |
| `FastViT_SA12_config.yaml` | `612f9e668d2a30549c33d72595bc84846d05c2404960b31276f174b8c6ddc8fe` |
| `FastViT_T12_config.yaml` | `17b23a8dc23423e499d68d0f9ec3cacf5b2184148fdaa710f20a125c7509a5e2` |
| `FastViT_T8_config.yaml` | `79ab7b5478b3978af871feb81c90e70b87838fa65d5d922cc8d14becbf7d6a0f` |

See the [model file table](../model/README.md#artifacts) for the deployment filename of each `timm-` variant and target.

<a id="known-gaps"></a>
## Additional preparation

- The YAML ONNX inputs reference `../../../01_common/model_zoo/mapper/classification/FastViT/...`.
- Prepare the corresponding ONNX graph for the selected S12/SA12/T12/T8 variant at that path, or update `onnx_model` to the local graph.
- Prepare RGB float32 calibration data at `./calibration_data_rgb_f32` using the YAML normalization.
- All four YAMLs share `output_model_file_prefix: 'FastViT_224x224_nv12'`; build each variant in an isolated working directory and use its manifest filename for deployment.
- Run the matching checker/compiler commands above.
