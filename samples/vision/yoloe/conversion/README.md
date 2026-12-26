English | [简体中文](README_cn.md)

# YOLOE PF conversion

Use `--opset 11` for X5 and `--opset 17` for S. All 11 PF variants have pinned digests. Override the expected digest with `--weights-sha256` for a trusted custom checkpoint. The examples use `UPSTREAM_NOTICE.md` including the observed 11s digest. Add `--validation-images /work/val2017` during preparation to reject SHA-256 overlap with calibration images.

The six validated PF variants `11{s,m,l}` and `v8{s,m,l}` cover 24 combinations across X5, S100, S100P and S600. Previously published catalog assets retain their original versions and validation scope.

> **Quarantine warning** — Do not use new conversions of the five `26{n,s,m,l,x}` variants. A mismatch between `one2one_cv3` and `lrpc.vocab` in `ultralytics==8.4.127` affects all 20 combinations. Release requires a corrected upstream branch and vocabulary mapping, renewed checkpoint-to-ONNX numerical comparisons, COCO accuracy checks and board validation.

<a id="source-model"></a>
## Source Model

This directory prepares calibration data and a target-specific OE configuration from a **local, already exported** YOLOE PF ONNX model. It does not download checkpoints. Version 11 exposes DFL16 heads; version 26 exposes direct LTRB heads. Both use the fixed 4585-class vocabulary, three strides (8/16/32), 32 mask coefficients and a prototype tensor. Text/visual-prompt models are incompatible.

Recipes for the three routes — X5 E11, S E11 and S E26 — are provided below. The preparation retains floating output nodes by omitting `remove_node_type`/`remove_node_name` requests. The published S artifacts have quantized outputs and stay separate from a newly converted float model.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── recipes/
├── tests/
├── converted.json
├── converted_targets_20261103.json
├── calibration.py  # Python script
├── configuration.py  # Python script
├── contract.py  # Python script
├── export.py  # Python script
├── export_heads.py  # Python script
├── prepare.py  # Python script
├── UPSTREAM_NOTICE.md  # Pinned public weights and per-candidate license
├── licenses/  # Original upstream license
├── requirements-export.txt  # Source or data file
└── requirements-host.txt  # Source or data file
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

All inputs are static `[1,3,640,640]` RGB float32 in the ONNX graph. Runtime input is NV12. Rows marked `--local-graph` prepare local float outputs independently of the catalog. The X5 recipe provides an 11s YAML and documents a second attention override required for 11l; applying those policies to real models needs compiler validation. Toolchain versions by route: the S E26 recipe uses the validated OE 3.7.0 CPU container; the S E11 quantized recipe requires D-Robotics OpenExplorer >= 3.0.31 and Ultralytics >= 8.3.0; the float export route pins its dependencies in `requirements-export.txt`.

General OE resources: [OE environment documentation](https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview) and [toolchain download](https://toolchain.d-robotics.cc/).

Use Python 3.10+ in a separate environment for host preparation:

```bash
# cwd: repository root
python3 -m pip install -r samples/vision/yoloe/conversion/requirements-host.txt
python3 samples/vision/yoloe/conversion/prepare.py --help
```

These dependencies cover graph inspection, image preparation and YAML only. They do not install OE, PyTorch, Ultralytics or ONNX Runtime. To compile, use the matching X5/S OE environment and install the preparation dependencies there if needed. Do not replace that environment's compiler dependencies indiscriminately.

<a id="export"></a>
## Export

The [export.py](export.py) loads an existing local PF checkpoint, verifies its head family, size and ordered vocabulary, and writes a fresh export directory.

To obtain weights: clone the upstream YOLOE repository (<https://github.com/um-assn/yoloe.git>) with `pip install -r requirements.txt && pip install ultralytics`, and download the PF weights from the Ultralytics assets release, e.g. `wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt` (replace `11s` with `11m`/`11l` for the other E11 sizes). The S E11 quantized route additionally uses the Model Zoo exporter <https://github.com/D-Robotics/rdk_model_zoo/blob/main/demos/Seg/YOLOE-11-Seg-Prompt-Free/YOLOE-11-Seg-Prompt-Free_YUV420SP/cauchy_yoloe11segPF_export.py>, which performs the equivalent module replacements without retraining.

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

`--weights`, `--variant` and `--output-dir` are required. The 11 variants are v8s/m/l, 11s/m/l and 26n/s/m/l/x. `--threads` defaults to 2 and must be positive. If `--test-image` is omitted, validation uses a CPU random tensor with seed 0; an image is recommended for a meaningful model comparison. No checkpoint download or compiler runs implicitly. Existing output directories are rejected. An export failure exits nonzero (2 for handled input/validation errors) without publishing partial files.

For a release candidate, repeat `--validation-image <image>` to add real images and use
`--validate-random` to include the native seed-0 random tensor alongside `--test-image`.
All cases use the same exported ONNX graph and retain the original raw-anchor, decoded,
prototype and E26 selected-identity gates. `export.json` records each planned case;
`status=float_checked` requires every case to pass. The single-image/default behavior
remains available. Public input versions for the historical 11s/X5 and 26n/S100 exports
are recorded in [UPSTREAM_NOTICE.md](UPSTREAM_NOTICE.md).

v8 and E11 use cv2/cv3/cv5 branches and DFL16. E26 uses one2one branches and direct LTRB. Without an explicit opset, v8/E11 default to 11 and E26 to 17. For S boards, re-export v8/E11 with `--opset 17`. Linear vocabulary weights are applied as equivalent dense 1x1 convolutions without replacing checkpoint parameters; existing vocabulary convolutions are retained. Raw heads return all anchors and ten NHWC tensors, with no proposal filtering. Backbone layer routing and `model.<index>` node names are preserved for X5 attention configuration.

For both families, the exporter compares all raw anchors, decoded pre-Top-K tensors and prototypes with the original static PF head (rtol/atol 1e-4), checks the ONNX graph, then compares all ten ONNX Runtime CPU outputs with PyTorch (rtol/atol 2e-3). The comparison uses `ORT_DISABLE_ALL` to evaluate the exported graph with CPU fusion disabled. It writes `yoloe_<variant>_seg_pf.onnx`, `yoloe_<variant>_seg_pf.names` and `export.json`; the record includes checkpoint/input/ONNX/vocabulary hashes, dependency versions, per-output maximum absolute errors and `status=float_checked`. The export is platform-independent — no hardware march is embedded; the march is selected by the later target-specific preparation and compile steps.

For E26 it additionally requires the exact same selected `(anchor, class)` set as upstream, then compares selected values by that identity. Order changes caused by floating rounding are recorded as `order_identical=false` and a `reordered_rows` count. Any added/dropped anchor or class fails, even when scores are close. The exported interface contains dense tensors. Evaluate final Top-K rankings with the runtime and dataset evaluator.

A reference float-export comparison with the eight checkpoints (E11s/m/l and E26n/s/m/l/x) on the bundled `office_desk.jpg` observed 2/4/2 reordered Top-K rows for E26 m/l/x respectively, with identical selected `(anchor, class)` sets in this one-image CPU comparison. Use the evaluator for dataset accuracy and compiled BIN/HBM inference measurements.

`prepare.py` runs ONNX checker, rejects external tensor files and dynamic shapes, and requires the vocabulary file to match [classes.names](../test_data/classes.names) byte for byte. It matches outputs by unique shape, not physical output order:

| Role | E11 NHWC shape | E26 NHWC shape |
| --- | --- | --- |
| classification, stride `s` | `[1,640/s,640/s,4585]` | same |
| boxes, stride `s` | `[1,640/s,640/s,64]` | `[1,640/s,640/s,4]` |
| mask coefficients, stride `s` | `[1,640/s,640/s,32]` | same |
| prototypes | `[1,160,160,32]` | same |

Here `s` is 8, 16 or 32, for ten float32 outputs total. Matching dimensions certify the tensor interface; checkpoint size, architecture, class semantics and accuracy are certified by the exporter checks and the evaluator. `variant_declared` in the report marks the variant as caller-declared at this stage. Exporter metadata is stored alongside the preparation directory.

<a id="calibration"></a>
## Calibration

Supply representative JPG/JPEG/PNG/BMP images with `--cal-images`. The script recursively sorts relative paths, uses evenly spaced indices and selects up to `--sample-count` (default 100). Fewer than 20 images produce a warning; unreadable selected images fail. Synthetic/unit-test images are not an accuracy calibration set.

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

This command performs preparation only and reports `status=config_only`; no compiler runs. For X5, use the opset 11 files from `/work/export11s` and select `--target x5`. Other supported sizes follow the table. Every invocation needs a new output directory, including a later compile invocation. A failed preparation leaves no partial directory. Compiler failures retain their log and status.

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

The generated command is `hb_compile -c <absolute config.compiled.yaml>` on S, or `hb_mapper makertbin --model-type onnx --config <absolute config.compiled.yaml>` on X5, with the preparation directory as cwd. The YAML references the ONNX, vocabulary and calibration inputs by absolute path; run the preparation inside the compiler's filesystem/container so every referenced input is accessible there.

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

The X5 int16 attention override is added only for actual ONNX nodes: `/model.10/m/m.0/attn/Softmax` for all E11 sizes and additionally `/model.10/m/m.1/attn/Softmax` for 11l. Each missing expected node is named in a `source attention node absent:...` warning. Use the override only with the matching graph node. The upstream S E11 quantized recipe `config_ultralytics_YOLOE_Seg_YUV420SP_NV12.yaml` uses NV12 runtime input with `scale_value 0.003921568627451`, default calibration with a softmax-int8 `quant_config`, latency/O2, `jobs: 15`, `advice: 1`, and input/output no-padding; its active `remove_node_name` list uses the v8 head numbering (`/model.23/...`) while YOLOE-11 heads live under `/model.22/...`, so those removal names do not match an 11-series graph. The float route uses four jobs, permits output padding and omits both advice and output removal. [S model modification rules](https://developer.d-robotics.cc/oe_s_doc/guide/model_deployment_guidance/model_deployment_principle_process/model_modify) explain how those options remove boundary operators. Omission expresses float-output intent; final compiler metadata must still verify it.

<a id="validation"></a>
## Validation

Exit codes: 0 for preparation or an exit-zero compiler producing a nonempty artifact, 1 for a captured compiler failure/missing artifact, 2 for invalid inputs or unavailable dependencies/compiler. A successful compile reports **`compiled_unverified`**, with `observed_output_dtype=null`, `board` and `dataset_accuracy` unset. Check output types with the runtime metadata before inference.

For the published X5 E11 artifacts, validate with the `hb_perf` visualization plus the `hrt_model_exec model_info` inspection (run on a matching X5 image after preparing the BIN):

```bash
hb_perf samples/vision/yoloe/model/x5/yoloe_11s_seg_pf_bayese_640x640_nv12.bin
hrt_model_exec model_info --model_file samples/vision/yoloe/model/x5/yoloe_11s_seg_pf_bayese_640x640_nv12.bin
```

Inspect the compiled model metadata and compare all ten outputs against the float model on representative inputs. The runtime additionally checks target, NV12 input and ten NHWC float32 output roles. Integer output, wrong dimensions or an incompatible target fail; no manual dequantization is inserted into postprocessing. Use the artifact digest from `conversion.json` to identify an explicitly selected local file:

```bash
# cwd: repository root on the matching board; replace the path and digest
python3 samples/vision/yoloe/runtime/python/main.py \
  --target s100 --variant 11s --model-path /work/model.hbm \
  --local-float-sha256 REPLACE_WITH_64_HEX_SHA256
```

<a id="artifacts"></a>
## Artifacts

Each preparation directory contains `source/model.onnx`, `source/classes.names`, `calibration/`, `calibration.json`, `config.yaml` and `conversion.json`. Records bind original images, generated tensors, ONNX, vocabulary and YAML with SHA-256. Compilation adds the complete combined stdout/stderr `compile.log`, exact argv/cwd/UTC timestamps/return code and, on success, the artifact path/hash/size in `conversion.json`.

Expected output is `compiler_output/yoloe_<variant>_seg_pf_<march-without-hyphen>_640x640_nv12_float.bin` (X5) or `.hbm` (S). Keep these local conversions separate from the [published artifacts](../model/README.md); use the generated model path and checksum when running it.

<a id="known-gaps"></a>
## Preparation requirements

Float S HBMs come from the local route above; no float S HBM is published, and the published quantized S artifacts are distinct inputs. Export comparisons run on unoptimized ONNX Runtime CPU; validate optimized-engine behavior, broader inputs and X5 11m/11l compilation with your own runs. Graph/interface validation does not detect an incorrectly labelled checkpoint size or changed label semantics; the exporter checks and evaluator cover those. SDK build and board execution for the [C++ runtime](../runtime/cpp/README.md) follow its guide. The [evaluator](../evaluator/README.md) provides explicit dataset mapping and scoring.

Record the local checkpoint SHA-256, exported ONNX SHA-256 and resulting HBM SHA-256 with each conversion. Keep original quantized-output and float-output routes as distinct artifact records.

## S100 reproduction profile (2026-11-03)

This independent variant targets S100/nash-e with O1. Existing recipes remain available. Portable recipes use paths relative to the working directory; the effective execution YAML has its own digest in `converted.json`.

- `model`: [26n_native_cal32_20261103_o1_s100_model.yaml](recipes/26n_native_cal32_20261103_o1_s100_model.yaml)

> **Historical 26n recipe (quarantined).** The original 8.4.127 export retained all ten output and vocabulary checks. Native `prepare.py --target s100 --variant 26n --sample-count 32` consumes the separately frozen 32-image directory. The 200-image KL attempt hit its 40 GiB memory cap; the new calibration subset is a separate attempt with an explicit O1 filename.

From the working directory in the matching OE 3.7.0 container, run `HBTL_THREAD_NUM=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 NVIDIA_TF32_OVERRIDE=0 hb_compile -c /path/to/recipe.yaml` for each component. Board checks remain `not-run`.

<!-- converted-all-20261103 -->

## Converted S profiles (2026-11-03)

Each target uses its own PTQ, BC, full NodeInfo and final OE. Internal INT16 settings do not determine the public ABI; these profiles bind the observed float32 outputs. Recipes and hashes are in [converted_targets_20261103.json](converted_targets_20261103.json).

- `s100 / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s100_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s100_model.yaml)
- `s100p / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s100p_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s100p_model.yaml)
- `s600 / 26n-native-cal32-cpuptq-20261103-o1 / model`: [26n_native_cal32_cpuptq_20261103_o1_s600_model.yaml](recipes/26n_native_cal32_cpuptq_20261103_o1_s600_model.yaml)

The original float tolerances, real inputs and checkpoint identity are retained. Compiler estimates and first-calibration-input NodeInfo diagnostics are separate from dataset accuracy and board performance.

<!-- BEGIN CPU S CONVERSIONS 20261104 -->

## Additional CPU PTQ S profiles (2026-11-04)

These exact trained-checkpoint exports passed the source host gate and the full-output CPU source/CPU SDK gate (three frozen images plus deterministic random input, atol=1e-4, rtol=1e-3). Each target has its own INT16 PTQ, compiler metadata, OE report and checksum in `converted_targets_20261103.json`. Compiler estimates describe conversion; board accuracy, Runtime 1/2 concurrency and C++ 1/2 streams remain not run.

Models and intermediate outputs stay on dev-server. The Mac holds code and metadata only; Archive uploads stream from server files without a local model copy.

| Target | Native variant | Manifest filename | SHA-256 | Bytes |
|---|---|---|---|---:|
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `6582c867d89472f3b5c6aed29944fb15768fcc07adb376965dd831c617a0ed30` | 167799968 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `9358de5bc440818e81cd51fbdf669e68b65dbc32060b95fabc7304e5238ad0f2` | 174226456 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-p/yoloe_26n_seg_pf_nashp_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `bd831c5607a7091c19d63ba4e8ffa0db41d9b818f3a65139550fb19010253efd` | 12553336 |
| s600 | `11s-int16-cal32-cpuptq-s-o1-20261103` | `s:yoloe11_seg:nash-p/yoloe_11s_seg_pf_nashp_640x640_nv12_float_20261103_o1_cpuptq.hbm` | `d0f400a5e1f7d9fe59cbde4b0b0b9841c16b19588d67b660bd7305dfeb5520e5` | 54169136 |

<!-- END CPU S CONVERSIONS 20261104 -->

### Local PF graph conversion

Use `--local-graph` to prepare YOLOE-v8 s/m/l, YOLOE-11 s/m/l or YOLOE-26 n/s/m/l/x for X5, S100, S100P or S600. This checks the graph and fixed 4,585-class vocabulary, leaves `source_asset_id` null and creates no download entry. Run from the repository root with verified local exports.

```bash
python3 -m samples.vision.yoloe.conversion.prepare --local-graph --target x5 --variant 11s --onnx /work/export11s/yoloe_11s_seg_pf.onnx --names /work/export11s/yoloe_11s_seg_pf.names --cal-images train --sample-count 32 --output-dir pf-x5
```

X5 uses opset 11 and raw RGB float32 calibration data in the 0 to 255 range. S100, S100P and S600 use opset 17 for E26, E11 and v8 with NPY values in the 0 to 1 range. Both use padding value 114 for E26. Pass `--compile` in the corresponding OE environment and verify the resulting artifact on the board separately.

### Local X5 INT16 classification heads

For local YOLOE-11/v8 PF s, m and l conversions, add
`--target x5 --local-graph --x5-int16-cls --compile` to the preparation command
and supply a disjoint validation set via `--validation-images`. Use 32 calibration images for 11l, v8s, v8m and v8l and 64 for 11s and 11m
to match the tested sample counts. With O1 and two compiler jobs, the recipe
uses automatic calibration for 11l, v8s and v8l and max calibration
(percentile 0.99999) for the other variants.
After compilation, `hb_model_modifier` removes only the dequantizers for
`cls_8`, `cls_16` and `cls_32`. Use the resulting `*_cls_int16.bin` and its own
SHA-256 digest.

Pass the digest via `--local-float-sha256` in Python or
`--local-float --model-sha256` in C++. This mixed path requires three symmetric
scalar SCALE INT16 classification heads and seven FP32 heads. It uses full-range
NV12 and restores floating logits on the CPU, respecting the physical tensor
strides. Verify the board metadata, dual-stream memory and full validation accuracy
separately. This option does not register a release artifact.
