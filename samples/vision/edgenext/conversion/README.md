English | [简体中文](README_cn.md)

# EdgeNeXt conversion

This directory provides conversion assets: four reference PTQ
YAMLs (`EdgeNeXt_{base,small,x_small,xx_small}_config.yaml`). Prepare variant-matched ONNX graphs and calibration data at the paths specified by each YAML, then use the OE compile steps below.

For each variant, use the matching YAML, which names its ONNX input and
variant-specific output prefix.

<a id="source-model"></a>
## Source model

EdgeNeXt base/small/x-small/xx-small (paper [EdgeNeXt: Efficiently
Amalgamated CNN-Transformer Architecture for Mobile Vision
Applications](https://arxiv.org/abs/2206.10589), reference implementation
[mmaaz60/EdgeNeXt](https://github.com/mmaaz60/EdgeNeXt)). The YAMLs expect `./edgenext_{base,small,x_small,xx_small}.onnx`; export the selected model variant to the corresponding path.

### Pinned timm weights

Download `model.safetensors` from the linked revision. Match the checkpoint and YAML to the model name in [converted.json](converted.json).

| timm model | Revision | X5 recipe |
| --- | --- | --- |
| `edgenext_xx_small.in1k` | [`e10d04b6e70f`](https://huggingface.co/timm/edgenext_xx_small.in1k/blob/e10d04b6e70f33cfb54ebd4bce2ede078f4c9ba2/README.md) | [timm-xx-small-in1k](recipes/timm-xx-small-in1k_x5.yaml) |
| `edgenext_x_small.in1k` | [`8525b3ecc3c7`](https://huggingface.co/timm/edgenext_x_small.in1k/blob/8525b3ecc3c7a25c07406163de827d8814f5f1ef/README.md) | [timm-x-small-in1k](recipes/timm-x-small-in1k_x5.yaml) |
| `edgenext_small.usi_in1k` | [`81bd8f2ee563`](https://huggingface.co/timm/edgenext_small.usi_in1k/blob/81bd8f2ee56330bdf6a7a2e47e1b2b82eb34f978/README.md) | [timm-small-usi-in1k](recipes/timm-small-usi-in1k_x5.yaml) |
| `edgenext_base.usi_in1k` | [`ce0946556d0e`](https://huggingface.co/timm/edgenext_base.usi_in1k/blob/ce0946556d0ed93eaa61c686955e3118814573bb/README.md) | [timm-base-usi-in1k](recipes/timm-base-usi-in1k_x5.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── recipes/                      # Target-specific timm YAML files
├── converted.json                # X5 weights and export settings
├── converted_targets_20261103.json  # S-series models and checksums
├── EdgeNeXt_base_config.yaml  # Configuration
├── EdgeNeXt_small_config.yaml  # Configuration
├── EdgeNeXt_x_small_config.yaml  # Configuration
├── EdgeNeXt_xx_small_config.yaml  # Configuration
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="toolchain-targets"></a>
## Toolchain and targets

Run model conversion on an x86 Linux host inside the RDK X5 OpenExplorer
Docker (march `bayes-e`). Prepare the toolchain with `hb_mapper`, `hb_perf`, and `hrt_model_exec`; offline Docker images are available from the D-Robotics developer forum ([topic 35229](https://forum.d-robotics.cc/t/topic/35229)).

For the S-series timm recipes, use SDK 3.7.0 with hb_compile 3.5.3, HMCT 2.6.5 and HBDK 4.7.5. Select `nash-e` for S100, `nash-m` for S100P or `nash-p` for S600.

<a id="export"></a>
## Export

Export ONNX models for the selected upstream EdgeNeXt variant with `timm`:

1. Create the target EdgeNeXt model with `timm.models.create_model`, such
   as `edgenext_base`, `edgenext_small`, `edgenext_x_small`, or
   `edgenext_xx_small`.
2. Export the model with `torch.onnx.export`.
3. Simplify the ONNX model with `onnxsim.simplify`.
4. Compile the simplified ONNX model in the OE environment (see Compile).

The resulting files must be named `edgenext_<variant>.onnx` and placed in
this directory (or the YAMLs' `onnx_model` adjusted).

### ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Install timm and ONNX in the export environment.

```shell
pip install timm onnx
```

This example exports `edgenext_xx_small`. Use the same steps for the other three variants.

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.edgenext import edgenext_small, edgenext_base, edgenext_x_small, edgenext_xx_small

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
    model = create_model('edgenext_xx_small', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "edgenext_xx_small.onnx"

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
        simplified_onnx_file_path = "edgenext_xx_small.onnx"
        onnx.save(model_simp, simplified_onnx_file_path)
        print(f"Simplified model saved to {simplified_onnx_file_path}")
    else:
        print("Simplified model is invalid!")

    onnx_model_path = simplified_onnx_file_path  # Replace with your ONNX model path
    total_params = count_parameters(onnx_model_path)
    print(f"Total number of parameters in the model: {total_params}")
```

### Export a pinned timm checkpoint

Use a new working directory for each checkpoint. From the repository root, prepare 200 JPEG or PNG images and run the [shared exporter](../../../../utils/tools/classification_conversion/README.md). Replace the example paths with your own.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model edgenext_xx_small.in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

The exporter checks reparameterization and compares PyTorch and ONNX Runtime CPU logits on a fixed random input and one calibration image. Keep `model.export.json` alongside `model.onnx` for calibration.

<a id="calibration"></a>
## Calibration

All four YAMLs use `./calibration_data_rgb_f32` (float32 RGB `.npy`) and use
`calibration_type: 'max'` with `max_percentile: 0.999`. Prepare float32 RGB `.npy` data at 224x224 using the YAML values: mean
`123.675 116.28 103.53` and scale `0.01712475 0.017507 0.01742919`.

### Calibration for pinned weights

- X5 uses the raw RGB/NCHW float32 `.rgb` files from the export step. Mapper applies the checkpoint normalization.
- S-series PTQ uses normalized `.npy` tensors in the ONNX input range. Keep the NV12 mean and scale in the runtime recipe. Use the export record from the same checkpoint.

From the repository root, prepare S100 inputs in a separate directory. Change `--target` for S100P or S600.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/s-run/calibration/normalized
```

<a id="compile"></a>
## Compile

In the OE environment, with both inputs prepared (base shown; the other
variants substitute their own config):

```bash
# cwd: this conversion directory
# input: ./edgenext_base.onnx + ./calibration_data_rgb_f32
# output: working_dir 'EdgeNeXt_base_224x224_nv12', emitted
#         EdgeNeXt_base_224x224_nv12.bin — equals the manifest name, no rename
hb_mapper checker --config EdgeNeXt_base_config.yaml
hb_mapper makertbin --config EdgeNeXt_base_config.yaml
```

All four YAMLs set `compile_mode: 'latency'` / `optimize_level: 'O3'` and
place their cross-covariance-attention (`xca`) Softmax nodes on the BPU
with int16 I/O via `node_info` — 3 placements per config (stages 1/2/3);
the xx-small model adds 13 further placements (16 total). None carries
`debug_mode` or `set_all_nodes_int16`.

### X5 timm recipes

Copy the YAML from the repository root. Run Mapper inside the X5 OE container in `/path/to/run`.

```bash
cp samples/vision/edgenext/conversion/recipes/timm-xx-small-in1k_x5.yaml /path/to/run/compile.yaml
# In the X5 OE container, cwd /path/to/run:
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S-series INT16 compilation

Choose the YAML for your board and variant. Generate separate PTQ, BC, NodeInfo and OE outputs for each target. The recipes use INT16 activations and O1 optimization, with float32 output logits.

| S-series variant | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-base-usi-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_base_usi_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_base_usi_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_base_usi_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-small-usi-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_small_usi_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_small_usi_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_small_usi_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-x-small-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_x_small_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_x_small_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_x_small_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-xx-small-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_xx_small_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_xx_small_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_xx_small_in1k_s_int16_o1_20261103_s600_model.yaml) |

To compile `timm-xx-small-in1k-s-int16-o1-20261103` for S100, copy the files from the repository root, then run `hb_compile` in the S SDK container. Mount the work directory at the same path.

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/edgenext/conversion/recipes/timm_xx_small_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# In the S SDK container
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/edgenext_xx_small_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## Validate the compiled model

Check the X5 BIN with `hb_perf` and `hrt_model_exec`, or inspect the HBM with `hb_model_info`. For the pinned models, check for 224×224 NV12 input and 1,000 float32 logits. Use the OE report and NodeInfo to diagnose conversion.

On the matching board, run the [Python sample](../runtime/python/README.md#usage) from the repository root. Replace the model path with the compiled file for `base` and check the Top-5 labels and scores.

```bash
python3 samples/vision/edgenext/runtime/python/main.py --target x5 \
  --asset-id x5:edgenext:EdgeNeXt_base_224x224_nv12.bin \
  --model-path /path/to/EdgeNeXt_base_224x224_nv12.bin
```

<a id="artifacts"></a>
## Conversion files

The pinned recipes write X5 files to `compiled/*.bin` and S-series files to `compiled/model/*.hbm`. See the [model list](../model/README.md#artifacts) for deployment paths and [S-series metadata](converted_targets_20261103.json) for recipe hashes, calibration counts and checksums.

<a id="known-gaps"></a>
## Additional preparation

- For the selected variant, prepare the ONNX file named by its YAML (`edgenext_<variant>.onnx`) with the expected RGB/NCHW 224x224 input.
- Prepare `./calibration_data_rgb_f32` as float32 RGB `.npy` data using the YAML mean `123.675 116.28 103.53` and scale `0.01712475 0.017507 0.01742919`.
- The output prefix carries the variant name, so the emitted `.bin` uses the published filename.
- Run the checker and compiler commands above with that variant's YAML.
