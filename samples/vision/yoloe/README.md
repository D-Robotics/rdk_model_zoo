English | [简体中文](README_cn.md)

# YOLOE PF instance segmentation

The six validated PF variants `11{s,m,l}` and `v8{s,m,l}` cover 24 combinations across X5, S100, S100P and S600. Previously published catalog assets retain their original versions and validation scope.

> **Quarantine warning** — Do not use new conversions of the five `26{n,s,m,l,x}` variants. A mismatch between `one2one_cv3` and `lrpc.vocab` in `ultralytics==8.4.127` affects all 20 combinations. Release requires a corrected upstream branch and vocabulary mapping, renewed checkpoint-to-ONNX numerical comparisons, COCO accuracy checks and board validation.

<a id="overview"></a>
## Overview

YOLOE provides prompt-free (PF) instance segmentation over a fixed, ordered 4585-class vocabulary. Version 11 (E11) uses DFL16 box regression — the 64 box channels decode into a 16-bin distribution per LTRB side at strides 8/16/32 — followed by classwise NMS. Version 26 (E26) uses no DFL (reg_max=1): its box head directly emits one LTRB distance per side, and candidate selection keeps global Top-K scores without NMS. These exports do not accept arbitrary text or visual prompts.

Both versions compose instance masks the same way: each kept candidate carries 32 mask coefficients that are linearly combined with the model's 32-channel 160×160 prototype features, and the combined map is thresholded at the sigmoid midpoint.

The sample lives at `samples/vision/yoloe`.

Source attribution:

- Paper: [YOLOE: Real-Time Seeing Anything](https://arxiv.org/pdf/2503.07465v1); official repo: [um-assn/yoloe](https://github.com/um-assn/yoloe) (X5 source)
- Base detector lineage: [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) (S11 source)

<a id="directory"></a>
## Directory structure

```text
yoloe/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation commands and metrics
├── model/  # Model files and download scripts
├── runtime/  # Python and native inference implementations
├── tests/
├── test_data/  # Example inputs
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

Checkpoint export, conversion preparation and evaluation workflows are documented below. Float export checks cover graph structure; compiler and board runs follow the [conversion guide](conversion/README.md).

<a id="support-matrix"></a>
## Support Matrix

| Variant | x5 | s100 | s100p | s600 | Python | C++ |
| --- | --- | --- | --- | --- | --- | --- |
| v8s/m/l | local | local | local | local | float | float |
| 11s-native-20261102 | converted, board untested | — | — | — | float heads | float heads |
| 11s/m/l | catalog + local | catalog + local | local | local | catalog and local* | local float only† |
| 26n/s/m/l/x (new conversions quarantined) | local | catalog + local | catalog + local | local | catalog and local* | S catalog or local float† |

* Python supports the published S11 mixed float32/int32/int16 outputs and S26 int32/int8 outputs. Integer heads require valid runtime SCALE metadata; postprocess dequantizes them before running the same logit/sigmoid decode as the float heads. Optional local float models require an explicit SHA-256. S100 11m and 11l are published artifacts and have no latency row in this repository. Use explicit local paths for new S600 profiles.

† The [C++ runtime](runtime/cpp/README.md) accepts S100/S100P catalog YOLOE-26 INT32/INT8 symmetric SCALE outputs. Local conversions require unquantized FLOAT32 NHWC outputs and an explicit SHA-256. Use Python for published X5 and S11 artifacts.

Checkpoint export and calibration/configuration preparation are provided under [conversion](conversion/README.md). The board results below were measured with the published artifacts; a locally converted float model is measured after its own compile.

For native prerequisites, exact model selection, build/run commands and saved results, see the [C++ workflow](runtime/cpp/README.md). The quick start below uses Python.

<a id="prerequisites"></a>
## Prerequisites

Python 3.10+, NumPy, OpenCV, SciPy and PyYAML. Real inference requires the matching board image’s `hbm_runtime`. Help, listing, dry-run and synthetic tensor tests work on a host.

Use an X5 image providing `hbm_runtime`; the sample does not pin a minimum X5 image version. S26 source records RDK OS 4.0.5-Beta, UCP 3.13.6, HBRT 4.7.5 and OE 3.7.0. Float32 class heads use about 154 MB per image, plus intermediates and masks; size the board memory budget from a real run on the target.

<a id="quickstart"></a>
## Quick Start

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

Run on X5. Preparation saves the original artifact under `model/x5/` and checks its publisher SHA-256. Inference uses the bundled `office_desk.jpg`, exits 0, prints JSON counts/scores/classes and writes `test_data/result.jpg`. Inference never downloads. `runtime/python/run.sh` forwards the same arguments.

Host inspection:

```bash
# cwd: repository root
python3 samples/vision/yoloe/runtime/python/main.py --list-models
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 11s --dry-run
```

A dry-run resolves the selection and prints a JSON preview without loading a model or contacting a board. Published X5 and S selections use their native runtime tensor contracts.

<a id="expected-results"></a>
## Expected Results

Results contain original-image xyxy float32 boxes, sigmoid float32 probabilities and int64 PF class IDs. X5 E11/v8 retains full-image bool masks `[N,H,W]`; S returns per-detection ROI masks distinguished by `mask_layout`: S11 uint8 (crop to letterbox content, then return binary 0/1 after Lanczos4 and optional opening) and S26 bool. Empty boxes have shape `[0,4]`, scores/IDs `[0]`.

X5 E11/v8 returns full-image masks in Python and C++ (`mask_layout=full`). Crop sigmoid probabilities at floating box boundaries on the 160×160 grid, resize bilinearly to 640×640, remove padding, resize bilinearly to source size and apply `> 0.5`. S E11/v8 and native E26 retain ROI masks. X5 64-channel DFL models keep ten FLOAT32 outputs totaling 153.12 MiB per stream. Only single-stream results are available. Two output sets alone need about 306.24 MiB of the 320 MiB CMA/ION pool, leaving about 13.76 MiB for model and runtime buffers. Dual-stream execution is unsupported in this configuration.

The table below records Runtime-only performance (preprocessing/postprocessing excluded); end-to-end performance additionally includes every host-side stage:

| Model | Target | Runtime latency / FPS |
| --- | --- | --- |
| YOLOE-11s PF | X5 | 146.16 ms / 6.84 |
| YOLOE-11m PF | X5 | 177.14 ms / 5.65 |
| YOLOE-11l PF | X5 | 189.97 ms / 5.26 |
| YOLOE-26n PF | S100 | 4.943 ms / 200.74 |
| YOLOE-26s PF | S100 | 9.944 ms / 100.08 |
| YOLOE-26m PF | S100 | 11.765 ms / 84.55 |
| YOLOE-26l PF | S100 | 13.417 ms / 74.18 |
| YOLOE-26x PF | S100 | 22.013 ms / 45.31 |

X5 values are source single-thread libdnn Runtime records. S100 values are from 2026-09-08, 200 frames, warmup, thread_num=1/core_id=0, excluding preprocessing/postprocessing. No S100P Runtime measurement is published. See the [evaluation guide](evaluator/README.md) for complete conditions and accuracy limits.

Example result figures over the bundled `office_desk.jpg`:

![YOLOE-11s PF result figure](test_data/source_s11_result_figure.jpg)

Example result of the S100 quantized YOLOE-11s PF model over `office_desk.jpg`.

![YOLOE-26n PF result figure](test_data/source_s26_result_figure.jpg)

Example result of the S100 quantized YOLOE-26n PF model over `office_desk.jpg`.

Running the sample writes `test_data/result.jpg`; accuracy metrics come from the [evaluator](evaluator/README.md).

<a id="entry-points"></a>
## Entry Points

- [Model](model/README.md) — Publication identity, preparation and checksums.
- [Conversion](conversion/README.md) — Checkpoint export, float-output checks, target-specific calibration, compiler commands and artifact records; includes the original X5 E11, S E11 and S E26 recipes — the S source recipes produce quantized outputs, while this preparation entry retains float-output nodes and compiled precision is read from the artifact metadata.
- [Evaluation](evaluator/README.md) — Explicit PF mapping, CPU/board backends, COCO metrics, model provenance and reference benchmarks.
- [Python](runtime/python/README.md) — Options, protocols, library API and troubleshooting.
- [C++ runtime](runtime/cpp/README.md) — Reusable three-stage C++ library with owned NV12 inputs, float binding and E11/E26 decoding/masks; includes the SDK adapter, board/model/vocabulary preflight, publication selection, CLI and result records; SDK compilation and board runs follow the C++ workflow guide.
- [Test data](test_data/README.md) — Example image, class vocabulary and result figures.

<a id="license"></a>
## License

Sample code retains source Apache-2.0 notices and the repository [LICENSE](../../../LICENSE). Model weights and upstream YOLOE/Ultralytics software retain their respective licenses; the repository code license does not automatically license the weights. Version references are in the source overviews above.

<!-- converted-all-20261103 -->

## Converted S profiles (2026-11-03)

Independent converted profiles and explicit commands are listed in [model preparation](model/README.md). Board accuracy and performance are not measured yet.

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

### Mixed-precision X5 downloads

Run from the repository root. Select `11s-int16`, `11m-int16`, `11l-int16`,
`v8s-int16`, `v8m-int16` or `v8l-int16`. Defaults are unchanged. Three classification
outputs use INT16 and seven other outputs use FP32. The 11l dual-stream test left
only 40 KiB in the 320 MiB dedicated heap. Check available memory before adding cameras.

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```
