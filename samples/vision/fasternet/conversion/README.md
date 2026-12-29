English | [简体中文](README_cn.md)

# FasterNet conversion

The X5 base variants use four reference PTQ
YAMLs (`FasterNet_{S,T0,T1,T2}_config.yaml`). Prepare variant-matched ONNX graphs and calibration data at the paths specified by each YAML, then use the OE compile steps below.

All four configs share the output prefix `FasterNet_224x224_nv12`. The `working_dir` values are S `model_output`, T0 `FasterNet_224x224_nv12_mix`, and T1/T2 `FasterNet_224x224_nv12`; build variants in separate directories.

<a id="source-model"></a>
## Source model

FasterNet S/T0/T1/T2 (paper [Run, Don't Walk: Chasing Higher FLOPS for
Faster Neural Networks](https://arxiv.org/abs/2303.03667)). The YAMLs expect `./fasternet_{s,t0,t1,t2}.onnx`; export the selected variant to the matching path.

### Pinned timm checkpoints and recipes

For a `timm-` variant, follow the [timm conversion steps](#timm-conversion). Download `model.safetensors` from the selected revision and verify its SHA-256 against [converted.json](converted.json). The other X5 variants use the base configurations in this directory.

For S-series variants, append `-s-int16-o1-20261103` to the X5 variant name and use the YAML for the target board. See [S-series model records](converted_targets_20261103.json) for ONNX, calibration, compiler and output hashes.

| X5 variant | Checkpoint revision | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-t0-in1k` | [a8c465730c78](https://huggingface.co/timm/fasternet_t0.in1k/blob/a8c465730c7896ba51d860a6e384fad94e7cfb44/README.md) | [YAML](recipes/timm-t0-in1k_x5.yaml) | [YAML](recipes/timm_t0_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t0_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t0_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-t1-in1k` | [2c27a878042e](https://huggingface.co/timm/fasternet_t1.in1k/blob/2c27a878042ecd9de0c2f045fbf8169704f9aae6/README.md) | [YAML](recipes/timm-t1-in1k_x5.yaml) | [YAML](recipes/timm_t1_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t1_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t1_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-t2-in1k` | [945917af8387](https://huggingface.co/timm/fasternet_t2.in1k/blob/945917af83878941c27f52a011f4340824fc4f41/README.md) | [YAML](recipes/timm-t2-in1k_x5.yaml) | [YAML](recipes/timm_t2_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_t2_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_t2_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s-in1k` | [8c427163d414](https://huggingface.co/timm/fasternet_s.in1k/blob/8c427163d414879c948337c43795c7fd60aec2c4/README.md) | [YAML](recipes/timm-s-in1k_x5.yaml) | [YAML](recipes/timm_s_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── converted.json  # Pinned checkpoints and X5 exports
├── converted_targets_20261103.json  # S-series build records
├── recipes/  # Board-specific timm configurations
├── FasterNet_S_config.yaml  # Configuration
├── FasterNet_T0_config.yaml  # Configuration
├── FasterNet_T1_config.yaml  # Configuration
├── FasterNet_T2_config.yaml  # Configuration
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

Use the official FasterNet source code to export ONNX models:

1. Obtain the official FasterNet source code and pretrained weights from
   the reference repository.
2. Create the target FasterNet model, such as `fasternet_t0`,
   `fasternet_t1`, `fasternet_t2`, or `fasternet_s`.
3. Export the model with `torch.onnx.export` using a `1x3x224x224` dummy
   input.
4. Simplify the ONNX model with `onnxsim.simplify`.
5. Compile the simplified ONNX model in the OE environment (see Compile).

The resulting files must be named `fasternet_<variant>.onnx` (lowercase,
as the YAMLs expect) and placed in this directory (or the YAMLs'
`onnx_model` adjusted).

### ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Install the export dependencies in your PyTorch environment.

```shell
pip install timm onnx
```

Download the upstream model code.

```shell
git clone https://github.com/JierunChen/FasterNet.git
```

Model transformation takes fasternet_t2 as an example, and the other three models are the same:

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify

from models.fasternet import *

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
    model_path = "fasternet_t2-epoch.289-val_acc1.78.8860.pth"
    model = fasternet_t2()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # print(model)

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "fasternet_t2.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        opset_version=11,
        verbose=True,
        input_names=["data"],  # input name
        output_names=["output"],  # output name
    )

    # Simplify the ONNX model
    model_simp, check = simplify(onnx_file_path)

    if check:
        print("Simplified model is valid.")
        simplified_onnx_file_path = "fasternet_t2.onnx"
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

In the OE environment, with both inputs prepared (S shown; the other
variants substitute their own config):

```bash
# cwd: this conversion directory
# input: ./fasternet_s.onnx + ./calibration_data_rgb_f32
# output: working_dir 'model_output' (S) / 'FasterNet_224x224_nv12_mix' (T0)
#         / 'FasterNet_224x224_nv12' (T1/T2), emitted
#         FasterNet_224x224_nv12.bin — rename required, see additional preparation
hb_mapper checker --config FasterNet_S_config.yaml
hb_mapper makertbin --config FasterNet_S_config.yaml
```

All four YAMLs set `compile_mode: 'latency'` / `optimize_level: 'O3'`.
Only the T0 config places nodes on the BPU with int16 I/O via `node_info`
(2 partial-conv-related placements); S/T1/T2 carry no placements. None
carries `debug_mode` or `set_all_nodes_int16`.

<a id="timm-conversion"></a>
### Convert a pinned timm model

Use a new working directory for each model. From the repository root, replace the example paths with your image directory, checkpoint and working directory. The [shared conversion guide](../../../../utils/tools/classification_conversion/README.md) lists the export dependencies and SDK settings.

**Export and X5 compilation.** Prepare 200 images with Pillow bicubic resizing to a 256-pixel short edge and a centered 224×224 crop. X5 uses raw RGB float32 NCHW bytes. The mapper applies the checkpoint normalization once.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model fasternet_t0.in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/fasternet/conversion/recipes/timm-t0-in1k_x5.yaml /path/to/run/compile.yaml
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
cp samples/vision/fasternet/conversion/recipes/timm_t0_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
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
python3 samples/vision/fasternet/runtime/python/main.py --target x5 \
  --asset-id x5:fasternet:FasterNet_S_224x224_nv12.bin \
  --model-path samples/vision/fasternet/conversion/model_output/FasterNet_224x224_nv12.bin
```

<a id="artifacts"></a>
## Recipe files

Use these SHA-256 digests to verify the four X5 base configurations.

| File | SHA-256 |
| --- | --- |
| `FasterNet_S_config.yaml` | `f0455d5ec5b1c2b4d63f5c153b14060a1b3c17d9b02f3fbfab848239a040e867` |
| `FasterNet_T0_config.yaml` | `c62dd1daedf245e826dcea215ac7adec4dddc5b654b3092c6c44be67d93b371a` |
| `FasterNet_T1_config.yaml` | `e4a123c23edeb38e6835215ea814a1997082bcc0889ea96dfd93fe8b703a0f7a` |
| `FasterNet_T2_config.yaml` | `ad65f79a6e74191d17da60b727416f9c824e8597cfa4fc4d0112597aae1dd944` |

See the [model file table](../model/README.md#artifacts) for the deployment filename of each `timm-` variant and target.

<a id="known-gaps"></a>
## Additional preparation

- Prepare the ONNX graph for the selected `fasternet_<variant>.onnx` and RGB float32 calibration data under `./calibration_data_rgb_f32`, using the YAML's 224x224 input and normalization values.
- All four YAMLs share `output_model_file_prefix: 'FasterNet_224x224_nv12'`, while their `working_dir` values are `model_output` (S), `FasterNet_224x224_nv12_mix` (T0), and `FasterNet_224x224_nv12` (T1/T2).
- Build variants in separate directories and save each output with its manifest filename.
- Run the OE commands above with the matching YAML.
