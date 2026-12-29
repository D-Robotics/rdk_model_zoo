English | [简体中文](README_cn.md)

# YOLOE PF conversion

<a id="source-model"></a>
## Source Model

Export a local PF checkpoint to ONNX, then prepare calibration data and an OpenExplorer (OE) configuration. Use prompt-free weights with 4585 ordered classes, strides 8/16/32, 32 mask coefficients and a prototype tensor.

The six `11{s,m,l}` and `v8{s,m,l}` models cover 24 combinations on X5, S100, S100P and S600.

> **Quarantine** applies to new `26{n,s,m,l,x}` conversions with `ultralytics==8.4.127`. The `one2one_cv3` branch and `lrpc.vocab` disagree in all 20 combinations. Use the original catalog models until the mapping is corrected and checkpoint/ONNX, COCO and board checks pass.

For X5 E11, S E11 and S E26, the float recipe omits `remove_node_type` and `remove_node_name`. Keep the resulting files separate from published S models with quantized outputs.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── recipes/                       # Board-specific compiler YAML
├── tests/                         # Export and head comparison tests
├── converted.json                 # S100 26n recipe and hashes
├── converted_targets_20261103.json # CPU PTQ configurations by target
├── calibration.py                 # Image sampling and tensor conversion
├── configuration.py               # OE configuration
├── contract.py                    # Target and graph checks
├── export.py                      # Checkpoint to ONNX
├── export_heads.py                # Dense head export and comparison
├── prepare.py                     # Calibration and compiler entry
├── UPSTREAM_NOTICE.md             # Weight digests and terms
├── licenses/                      # Upstream license
├── requirements-export.txt        # Export dependencies
└── requirements-host.txt          # Preparation dependencies
```

<a id="toolchain-targets"></a>
## Toolchain & Targets

| `--target` | `--variant` | March | Compiler | Calibration |
| --- | --- | --- | --- | --- |
| x5 | 11s, 11m, 11l | bayes-e | `hb_mapper makertbin` | raw RGB float32, 0..255 |
| s100 | 11s/m/l | nash-e | `hb_compile` | NPY RGB float32, 0..1 |
| s100 | 26n, 26s, 26m, 26l, 26x | nash-e | `hb_compile` | NPY RGB float32, 0..1 |
| s100p | 26n, 26s, 26m, 26l, 26x | nash-m | `hb_compile` | NPY RGB float32, 0..1 |
| x5 | v8s/m/l, 11s/m/l, 26n/s/m/l/x (`--local-graph`) | bayes-e | `hb_mapper makertbin` | raw RGB float32, 0..255 |
| s100 | v8s/m/l, 11s/m/l, 26n/s/m/l/x (`--local-graph`) | nash-e | `hb_compile` | NPY RGB float32, 0..1 |
| s100p | v8s/m/l, 11s/m/l, 26n/s/m/l/x (`--local-graph`) | nash-m | `hb_compile` | NPY RGB float32, 0..1 |
| s600 | v8s/m/l, 11s/m/l, 26n/s/m/l/x (`--local-graph`) | nash-p | `hb_compile` | NPY RGB float32, 0..1 |

ONNX takes static RGB float32 `[1,3,640,640]`. The board takes NV12. Use `--local-graph` to prepare local models outside the catalog.

- **X5** — Use `--opset 11` and the 11s YAML. Check both attention overrides when compiling 11l.
- **S** — Use `--opset 17`. E26 uses the OE 3.7.0 CPU container. The quantized E11 recipe requires D-Robotics OpenExplorer >= 3.0.31 and Ultralytics >= 8.3.0.
- **Float export** — Use the pinned dependencies in `requirements-export.txt`.

General OE resources: [OE environment documentation](https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview) and [toolchain download](https://toolchain.d-robotics.cc/).

Use Python 3.10+ in a separate environment for host preparation:

```bash
# cwd: repository root
python3 -m pip install -r samples/vision/yoloe/conversion/requirements-host.txt
python3 samples/vision/yoloe/conversion/prepare.py --help
```

The host packages cover graph inspection, image preparation and YAML. Install OE, PyTorch, Ultralytics and ONNX Runtime separately as needed. Preserve the compiler dependencies in the target OE environment.

<a id="export"></a>
## Export

[export.py](export.py) loads an existing local PF checkpoint, verifies its head family, size and ordered vocabulary, and writes a fresh export directory.

1. Clone [YOLOE](https://github.com/um-assn/yoloe.git). Inside the clone, run `pip install -r requirements.txt && pip install ultralytics`.
2. Download the PF checkpoint with `wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt`. Replace `11s` with `11m` or `11l` as needed.
3. For quantized S E11, the [Model Zoo exporter](https://github.com/D-Robotics/rdk_model_zoo/blob/main/demos/Seg/YOLOE-11-Seg-Prompt-Free/YOLOE-11-Seg-Prompt-Free_YUV420SP/cauchy_yoloe11segPF_export.py) replaces equivalent modules without retraining.

Install the separate export dependencies first (Ultralytics is pinned to the E26 recipe version):

```bash
# cwd: repository root; use a separate CPU export environment
python3 -m pip install -r samples/vision/yoloe/conversion/requirements-export.txt
python3 samples/vision/yoloe/conversion/export.py --help
python3 samples/vision/yoloe/conversion/export.py \
  --opset 11 --weights-sha256 292bdf157a9ec7315f34b567cb93467c5043cd1889a1cc18abbfdeb88d7a948d \
  --weights /work/checkpoints/yoloe-11s-seg-pf.pt --variant 11s \
  --output-dir /work/export11s --test-image samples/vision/yoloe/test_data/office_desk.jpg
python3 samples/vision/yoloe/conversion/export.py \
  --opset 17 --weights-sha256 292bdf157a9ec7315f34b567cb93467c5043cd1889a1cc18abbfdeb88d7a948d \
  --weights /work/checkpoints/yoloe-11s-seg-pf.pt --variant 11s \
  --output-dir /work/export11s-s --test-image samples/vision/yoloe/test_data/office_desk.jpg
```

### Choosing export inputs

- Supply `--weights`, `--variant` and a new `--output-dir`. The exporter reads local weights without downloading or compiling. Failures leave no partial export and return a nonzero code (2 for handled validation errors).
- All 11 variants (v8s/m/l, 11s/m/l and 26n/s/m/l/x) have pinned hashes. See [UPSTREAM_NOTICE.md](UPSTREAM_NOTICE.md) for the observed 11s digest and 11s/X5 and 26n/S100 input versions. Override with `--weights-sha256` for trusted custom weights.
- `--threads` must be positive and defaults to 2. Supply `--test-image` or use the default seed-0 CPU random tensor.
- Repeat `--validation-image <image>` for additional real inputs. Add `--validate-random` to include seed-0 random input alongside the test image.

| Family | Branches | Box prediction | Default opset |
| --- | --- | --- | --- |
| v8 / E11 | cv2/cv3/cv5 | DFL16 | 11 |
| E26 | one2one | Direct LTRB | 17 |

Re-export S v8/E11 with `--opset 17`. Linear vocabulary weights run as equivalent dense 1×1 convolutions, retaining the original parameters and existing convolutions. The exporter preserves backbone routing and `model.<index>` names for X5 attention settings.

### Checking the dense outputs

The same ONNX graph emits ten NHWC tensors for all anchors without proposal filtering. Hardware march is chosen during preparation and compilation.

1. Compare raw anchors, decoded pre-Top-K tensors and prototypes with the original static PF head (rtol/atol 1e-4).
2. Check ONNX and compare all ten ONNX Runtime CPU outputs with PyTorch (rtol/atol 2e-3). `ORT_DISABLE_ALL` disables CPU fusion.
3. For E26, compare values by exact `(anchor, class)` identity. Added or missing pairs fail. Rounding can change rank, recorded as `order_identical=false` and `reordered_rows`.

Outputs are `yoloe_<variant>_seg_pf.onnx`, `yoloe_<variant>_seg_pf.names` and `export.json`. The JSON records all cases, checkpoint/input/ONNX/vocabulary hashes, dependency versions and maximum absolute errors per output. Check that every input passes the numerical comparison before compiling.

A reference float-export comparison with the eight checkpoints (E11s/m/l and E26n/s/m/l/x) on the bundled `office_desk.jpg` observed 2/4/2 reordered Top-K rows for E26 m/l/x respectively, with identical selected `(anchor, class)` sets in this one-image CPU comparison. Use the evaluator for dataset accuracy and compiled BIN/HBM inference measurements.

`prepare.py` runs ONNX checker, rejects external tensor files and dynamic shapes, and requires the vocabulary file to match [classes.names](../test_data/classes.names) byte for byte. It matches outputs by unique shape, not physical output order:

| Role | E11 NHWC shape | E26 NHWC shape |
| --- | --- | --- |
| classification, stride `s` | `[1,640/s,640/s,4585]` | same |
| boxes, stride `s` | `[1,640/s,640/s,64]` | `[1,640/s,640/s,4]` |
| mask coefficients, stride `s` | `[1,640/s,640/s,32]` | same |
| prototypes | `[1,160,160,32]` | same |

The three strides `s` (8, 16, 32) give ten float32 outputs in total. `variant_declared` records the size supplied by the caller. Keep exporter metadata with the preparation directory and check class semantics with the evaluator.

<a id="calibration"></a>
## Calibration

Use `--cal-images` for representative JPG/JPEG/PNG/BMP files. The script sorts relative paths recursively and samples evenly up to `--sample-count` (default 100). Fewer than 20 images trigger a warning, and an unreadable selection stops preparation.

Add `--validation-images /work/val2017` to reject SHA-256 overlap with calibration images.

Geometry is shared with runtime: E11 uses letterbox with truncated resized dimensions and padding 127; E26 uses rounded resized dimensions and padding 114. Both convert BGR to RGB and NCHW. The output formats differ by toolchain:

- **X5:** `.bin` contains raw float32 values in 0..255, without a file header. `preprocess_on=False`, `norm_type=data_scale` and `scale_value=1/255` tell Mapper how normalization is incorporated. See [X5 calibration rules](https://developer.d-robotics.cc/oe_x5_doc/cn/oe_mapper/source/ptq/ptq_usage/prepare_calibration_data.html).
- **S:** `.npy` contains float32 values in 0..1, matching the original float model. The runtime NV12 path still needs `scale_value=1/255`; calibration NPY input and runtime image input are different stages, so this is not double normalization. See [S calibration rules](https://developer.d-robotics.cc/oe_s_doc/en/guide/ptq/ptq_usage/prepare_data).

```bash
# cwd: repository root; all /work paths are user-supplied inputs or new outputs
python3 samples/vision/yoloe/conversion/prepare.py \
  --onnx /work/export11s-s/yoloe_11s_seg_pf.onnx \
  --names /work/export11s-s/yoloe_11s_seg_pf.names \
  --target s100 --variant 11s --cal-images /work/calibration-images \
  --sample-count 100 --output-dir /work/yoloe11s-s100-config
```

Without `--compile`, the script prepares calibration data and configuration files only. Use opset 11 files from `/work/export11s` and `--target x5` for X5.

Choose a new output directory for every invocation, including compilation. Preparation failures remove partial files. Compiler failures preserve the log and status.

<a id="compile"></a>
## Compile

Add `--compile` in the matching OE environment. `--compiler` optionally selects an explicit executable path; it is not a shell command string. For example:

```bash
# cwd: repository root inside the S OE environment
python3 samples/vision/yoloe/conversion/prepare.py \
  --onnx /work/export11s-s/yoloe_11s_seg_pf.onnx \
  --names /work/export11s-s/yoloe_11s_seg_pf.names \
  --target s100 --variant 11s --cal-images /work/calibration-images \
  --output-dir /work/yoloe11s-s100-build --compile
```

Run preparation inside the compiler container so absolute ONNX, vocabulary and calibration paths in YAML are accessible. The compiler runs from the preparation directory.

- S — `hb_compile -c <absolute config.compiled.yaml>`
- X5 — `hb_mapper makertbin --model-type onnx --config <absolute config.compiled.yaml>`

In `conversion.json`, `compiler.cwd` and `compiler.argv` are relative to the report directory. `compiler.config_sha256` identifies the original `config.compiled.yaml` snapshot with staging paths. For reuse, use `config.yaml` and the top-level `config_sha256`.

The S OE 3.7.0 CPU container validated for the E26 recipe:

```bash
REPO_DIR=/path/to/rdk_model_zoo
docker run --rm -it --shm-size=2g \
  -v "$REPO_DIR":/workspace \
  -w /workspace \
  --entrypoint /bin/bash \
  registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0
```

| Policy | X5 v8 / E11 / E26 | S v8 / E11 | S E26 |
| --- | --- | --- | --- |
| Calibration | default | default, Softmax int8 | KL, all-node int8 |
| Compile | latency, O3, core 1, jobs 4 | latency, O2, core 1, jobs 4 | latency, O2, core 1, jobs 4 |
| Padding | pyramid input | input no-padding, output padding permitted | input no-padding, output padding permitted |
| Output-removal requests | none | none | none |

### X5 attention overrides

Apply INT16 only to existing ONNX nodes. A missing node produces `source attention node absent:...`.

- All E11 sizes require `/model.10/m/m.0/attn/Softmax`.
- 11l also requires `/model.10/m/m.1/attn/Softmax`.

### S E11 compiler settings

The upstream quantized recipe is `config_ultralytics_YOLOE_Seg_YUV420SP_NV12.yaml`.

| Option | Quantized recipe |
| --- | --- |
| Input | NV12, `scale_value 0.003921568627451` |
| Calibration | Default, softmax-int8 `quant_config` |
| Compiler | latency/O2, `jobs: 15`, `advice: 1` |
| Padding | None on inputs or outputs |

The `remove_node_name` list uses v8 paths (`/model.23/...`). YOLOE-11 uses `/model.22/...`, so these names miss its head nodes.

The float recipe uses four jobs, permits output padding and omits advice and output removal. Review the [S model modification rules](https://developer.d-robotics.cc/oe_s_doc/guide/model_deployment_guidance/model_deployment_principle_process/model_modify) for boundary operators, then check the actual compiled output types.

<a id="x5-int16"></a>
### Local X5 INT16 classification heads

For local YOLOE-11/v8 PF s, m and l models, add `--target x5 --local-graph --x5-int16-cls --compile`. Use `--validation-images` for a disjoint validation set. Compile at O1 with two jobs.

| Variants | Calibration images | Calibration |
| --- | ---: | --- |
| 11s, 11m | 64 | max, percentile 0.99999 |
| 11l, v8s, v8l | 32 | automatic |
| v8m | 32 | max, percentile 0.99999 |

`hb_model_modifier` removes only the dequantizers for `cls_8`, `cls_16` and `cls_32`. Use the SHA-256 of the resulting `*_cls_int16.bin` with `--local-float-sha256` in Python or `--local-float --model-sha256` in C++.

The runtime uses full-range NV12 and restores logits on the CPU using actual strides. Check for three symmetric scalar SCALE INT16 classification heads and seven FP32 heads in board metadata. Measure dual-stream memory and accuracy on the full validation set separately.

<a id="validation"></a>
## Validation

| Exit | Meaning |
| --- | --- |
| 0 | Preparation completed or compiler exited 0 with a nonempty file |
| 1 | Compiler failed or output is missing |
| 2 | Invalid input or missing dependency/compiler |

After compilation, inspect the output dtypes in the target board’s runtime metadata. Run the model on that board and use the [evaluator](../evaluator/README.md) to measure dataset accuracy.

For the published X5 E11 artifacts, validate with the `hb_perf` visualization plus the `hrt_model_exec model_info` inspection (run on a matching X5 image after preparing the BIN):

```bash
hb_perf samples/vision/yoloe/model/x5/yoloe_11s_seg_pf_bayese_640x640_nv12.bin
hrt_model_exec model_info --model_file samples/vision/yoloe/model/x5/yoloe_11s_seg_pf_bayese_640x640_nv12.bin
```

Check the target, NV12 input and ten NHWC float32 outputs for the local float recipe. Compare all outputs with the float model on representative images. Use the artifact digest from `conversion.json` when selecting the local file.

```bash
# cwd: repository root on the matching board; replace the path and digest
python3 samples/vision/yoloe/runtime/python/main.py \
  --target s100 --variant 11s --model-path /work/model.hbm \
  --local-float-sha256 REPLACE_WITH_64_HEX_SHA256
```

<a id="artifacts"></a>
## Artifacts

- Preparation saves `source/model.onnx`, `source/classes.names`, `calibration/`, `calibration.json`, `config.yaml` and `conversion.json`. SHA-256 records cover images, tensors, ONNX, vocabulary and YAML.
- Compilation adds combined stdout/stderr in `compile.log` and records argv/cwd, UTC timestamps and return code. On success `conversion.json` includes path, digest and byte count.

Expected output is `compiler_output/yoloe_<variant>_seg_pf_<march-without-hyphen>_640x640_nv12_float.bin` (X5) or `.hbm` (S). Keep these local conversions separate from the [published artifacts](../model/README.md); use the generated model path and checksum when running it.

<a id="known-gaps"></a>
## Preparation requirements

- Compare optimized engines and additional inputs separately from the unoptimized CPU export. Verify X5 11m/11l compilation with the actual graph.
- Check checkpoint size and labels at export. Use the [C++ guide](../runtime/cpp/README.md) for SDK builds and the [evaluator](../evaluator/README.md) for dataset mapping and scoring.

Record the local checkpoint SHA-256, exported ONNX SHA-256 and resulting HBM SHA-256 with each conversion. Keep original quantized-output and float-output routes as distinct artifact records.

## S100 reproduction profile

Use the S100/nash-e O1 recipe with paths relative to the working directory. `converted.json` includes the digest of the effective YAML with absolute paths.

- `model`: [26n_native_cal32_20261103_o1_s100_model.yaml](recipes/26n_native_cal32_20261103_o1_s100_model.yaml)

This historical 26n recipe uses 8.4.127 and is subject to the [conversion restriction](#source-model). Retain all ten output checks and the vocabulary check.

`prepare.py --target s100 --variant 26n --sample-count 32` uses a separate frozen 32-image directory and a distinct O1 filename. The 200-image KL configuration exceeded 40 GiB.

For recipe reproduction, run each component from the working directory of the OE 3.7.0 container.

```bash
HBTL_THREAD_NUM=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 NVIDIA_TF32_OVERRIDE=0 hb_compile -c /path/to/recipe.yaml
```

## S model profiles

Each target uses its own PTQ, BC, full NodeInfo and final OE. Internal INT16 settings do not determine the public ABI; these profiles bind the observed float32 outputs. Recipes and hashes are in [converted_targets_20261103.json](converted_targets_20261103.json).

- `s100 / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s100_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s100_model.yaml)
- `s100p / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s100p_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s100p_model.yaml)
- `s600 / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s600_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s600_model.yaml)

### S CPU PTQ profiles

Compare all CPU source and SDK outputs on three fixed images plus deterministic random input (`atol=1e-4`, `rtol=1e-3`). Keep the checkpoint and inputs fixed. The compiler estimate and first calibration image's NodeInfo describe quantization.

See [model files and hashes](../model/README.md#cpu-ptq) for these INT16 PTQ models and [the S600 11s recipe](recipes/11s_int16_cal32_cpuptq_s_o1_20261103_s600_model.yaml).

### Local PF graph conversion

Use `--local-graph` to prepare YOLOE-v8 s/m/l, YOLOE-11 s/m/l or YOLOE-26 n/s/m/l/x for X5, S100, S100P or S600. This checks the graph and fixed 4,585-class vocabulary, leaves `source_asset_id` null and creates no download entry. Run from the repository root with verified local exports.

```bash
python3 -m samples.vision.yoloe.conversion.prepare --local-graph --target x5 --variant 11s --onnx /work/export11s/yoloe_11s_seg_pf.onnx --names /work/export11s/yoloe_11s_seg_pf.names --cal-images train --sample-count 32 --output-dir pf-x5
```

Use X5 opset 11 with raw RGB float32 (0 to 255), or S100/S100P/S600 opset 17 with NPY (0 to 1). E26 uses padding 114 on both paths. Add `--compile` in the matching OE environment and verify the result on the board.
