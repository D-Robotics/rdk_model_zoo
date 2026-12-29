English | [简体中文](README_cn.md)

# YOLOE model artifacts

Download catalog models with `download.sh`. For local v8s/m/l, 11s/m/l and 26n/s/m/l/x PF models, use [conversion](../conversion/README.md) with `--local-graph`.

<a id="artifacts"></a>
## Artifacts

Choose one of the 16 original releases by target and variant. Python reads the mixed float and SCALE outputs of the S models directly.

| Asset ID | Target | Variant | Output route |
| --- | --- | --- | --- |
| `x5:yoloe:yoloe_11s_seg_pf_bayese_640x640_nv12.bin` | x5 | 11s | floating |
| `x5:yoloe:yoloe_11m_seg_pf_bayese_640x640_nv12.bin` | x5 | 11m | floating |
| `x5:yoloe:yoloe_11l_seg_pf_bayese_640x640_nv12.bin` | x5 | 11l | floating |
| `s:yoloe11_seg:yoloe_11s_seg_pf_nashe_640x640_nv12.hbm` | s100 | 11s | native SCALE outputs (Python) |
| `s:yoloe11_seg:yoloe_11m_seg_pf_nashe_640x640_nv12.hbm` | s100 | 11m | native SCALE outputs (Python) |
| `s:yoloe11_seg:yoloe_11l_seg_pf_nashe_640x640_nv12.hbm` | s100 | 11l | native SCALE outputs (Python) |
| `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26n | native SCALE outputs (Python / C++) |
| `s:yoloe26_seg:nash-e/yoloe_26s_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26s | native SCALE outputs (Python / C++) |
| `s:yoloe26_seg:nash-e/yoloe_26m_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26m | native SCALE outputs (Python / C++) |
| `s:yoloe26_seg:nash-e/yoloe_26l_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26l | native SCALE outputs (Python / C++) |
| `s:yoloe26_seg:nash-e/yoloe_26x_seg_pf_nashe_640x640_nv12.hbm` | s100 | 26x | native SCALE outputs (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26n | native SCALE outputs (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26s_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26s | native SCALE outputs (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26m_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26m | native SCALE outputs (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26l_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26l | native SCALE outputs (Python / C++) |
| `s:yoloe26_seg:nash-m/yoloe_26x_seg_pf_nashm_640x640_nv12.hbm` | s100p | 26x | native SCALE outputs (Python / C++) |

<a id="directory"></a>
## Directory structure

```text
model/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── converted_assets.json  # Filenames and hashes for converted models
├── download.py  # Prepare model files
├── download.sh  # Model preparation command
└── vocabulary.py  # Ordered label checksum
```

<a id="preparation"></a>
## Preparation

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
```

Download or checksum failure exits nonzero; an existing mismatched file is not overwritten. For an offline copy of the original artifact, supply exact `--asset-id` and `--model-path`. The Python entry accepts the original S artifacts and dequantizes their integer heads using runtime SCALE metadata.

```bash
# cwd: repository root; original quantized publication only
bash samples/vision/yoloe/model/download.sh --target s100p --variant 26n
```

<a id="accompanying-files"></a>
## Accompanying Files

- Keep [classes.names](../test_data/classes.names) in its original order. The CLI checks the digest of all 4585 labels against the model vocabulary.
- Replace [office_desk.jpg](../test_data/office_desk.jpg) with your own input image.

<a id="local-paths"></a>
## Local Paths

- When you omit the model path (default `--model-path=null`), the runtime uses `model/<target>/<manifest filename>`. S26 keeps `nash-e/` or `nash-m/`. The downloader appends the manifest filename to `--output-dir` when supplied.
- X5 and S100 default to `11s`, S100P to `26n`. Specify the variant on S600. An exact `--asset-id` selects the variant when omitted.
- For a local float HBM, provide `--model-path` and `--local-float-sha256`. When available, `source_asset_id` identifies the source protocol.

Follow the [conversion guide](../conversion/README.md) for ONNX checks, calibration and compilation. For `_float` files marked `compiled_unverified`, check all ten NHWC float32 outputs and run the model on the matching board.

## X5 model file sizes

| Model | Download | Size (MB) |
| --- | --- | ---: |
| YOLOE-11s-Seg-PF | [yoloe_11s_seg_pf_bayese_640x640_nv12.bin](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yoloe/yoloe_11s_seg_pf_bayese_640x640_nv12.bin) | 13.17 |
| YOLOE-11m-Seg-PF | [yoloe_11m_seg_pf_bayese_640x640_nv12.bin](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yoloe/yoloe_11m_seg_pf_bayese_640x640_nv12.bin) | 26.73 |
| YOLOE-11l-Seg-PF | [yoloe_11l_seg_pf_bayese_640x640_nv12.bin](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_x5/yoloe/yoloe_11l_seg_pf_bayese_640x640_nv12.bin) | 32.83 |

<a id="formats-checksums"></a>
## Formats & Checksums

X5 uses BIN and S uses HBM. Known digests come from active manifests. S11 publisher SHA-256 remains unknown; no sibling digest is substituted.

| Asset ID | SHA-256 | Authority |
| --- | --- | --- |
| `x5:yoloe:yoloe_11s_seg_pf_bayese_640x640_nv12.bin` | `8b997e9148a1797a3196f6230c1db2029b85ebdd69bd39ad609577723af3f8fa` | `docs/release/x5/models.yaml` |
| `x5:yoloe:yoloe_11m_seg_pf_bayese_640x640_nv12.bin` | `ec5607ba89bb981b8155db18a9cd2af9c006ade2474de5de7a0bb34185aa9e31` | `docs/release/x5/models.yaml` |
| `x5:yoloe:yoloe_11l_seg_pf_bayese_640x640_nv12.bin` | `a5ab9d7912bd6d44187c1075a621bbdef36ff3717d16d3246b09f347828a9ed2` | `docs/release/x5/models.yaml` |
| `s:yoloe11_seg:yoloe_11s_seg_pf_nashe_640x640_nv12.hbm` | `null (unknown)` | `docs/release/s/models.yaml` |
| `s:yoloe11_seg:yoloe_11m_seg_pf_nashe_640x640_nv12.hbm` | `null (unknown)` | `docs/release/s/models.yaml` |
| `s:yoloe11_seg:yoloe_11l_seg_pf_nashe_640x640_nv12.hbm` | `null (unknown)` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12.hbm` | `bf4a03cb75fcfe67cdf6549ef0dec9541b5ae009cdef05e7879a4af9c75a5439` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26s_seg_pf_nashe_640x640_nv12.hbm` | `a27c313dc922b778d3537187c7b55a82f87b826edc66abdef027e15770243ee6` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26m_seg_pf_nashe_640x640_nv12.hbm` | `d257d502a5245de823cdb76cc734974a1568e68bff02bece232895db29aceeef` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26l_seg_pf_nashe_640x640_nv12.hbm` | `695cd10aba09873bb9cd4f838113882945e979c745514185c7ab6f5cb17690c4` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-e/yoloe_26x_seg_pf_nashe_640x640_nv12.hbm` | `119a6b069b32282915948e161f548b7b22136b765b70101c33d22680ac6fef24` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12.hbm` | `58922c669bcccec7a00c11719db6c3b9c4eaa4e0388b58bd120fda914fe9d048` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26s_seg_pf_nashm_640x640_nv12.hbm` | `73f838c5d52a73451b8af50002c020d571d8fd75beeb29c54e0a6c956e0c45a5` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26m_seg_pf_nashm_640x640_nv12.hbm` | `8621baa458a94d3d1946665609633f1ecdd930efeeebe91d975f822ffd273af4` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26l_seg_pf_nashm_640x640_nv12.hbm` | `314df1d0d60c839f9ff4248ab0d4ff2adc3cc8e514a8e9cf9acca62527696738` | `docs/release/s/models.yaml` |
| `s:yoloe26_seg:nash-m/yoloe_26x_seg_pf_nashm_640x640_nv12.hbm` | `2abf9d30dd487f2d5eb53444b7272a71d7be18265a39bd463cfd5b0cd6c14539` | `docs/release/s/models.yaml` |

<a id="converted-x5-11s-2026-11-02"></a>
## Converted X5 11s (2026-11-02)

Select `--target x5 --variant 11s-native-20261102` in the downloader or Python/C++ launcher. The default is `11s`.

| Property | Value |
| --- | --- |
| Asset ID | `x5:yoloe:yoloe_11s_seg_pf_bayese_640x640_nv12_float_20261102.bin` |
| Size | 12,841,075 bytes |
| SHA-256 | `352e8b8e4b445a8223c2a76a7fdad5594b3317a6ea04e47cd70bdc2066fdc7df` |
| License | [AGPL-3.0 and weight sources](../conversion/UPSTREAM_NOTICE.md) |
| Calibration | OE X5 1.2.8, 200 COCO images |
| Export comparison | Three real images and seed-0 random input |
| ONNX input | FLOAT32 NCHW `[1,3,640,640]` |
| BIN descriptor | INT8 NHWC `[1,640,640,3]` |
| Outputs | Ten NHWC FLOAT32 heads, 4585 ordered classes |

Use linear letterbox with truncated dimensions and padding 127. Apply RGB /255 once. The SDK transform uses packed full-range NV12 with float32 coefficients, top-left chroma sampling and uint8 truncation.

OE reports cosine similarities of 0.798033–0.981209 across ten outputs, with an unspecified sample count. Use the [evaluator](../evaluator/README.md) for dataset accuracy.

## Converted S100 profile (2026-11-03)

`26n-native-cal32-20261103-o1` · S100 / nash-e · OE 3.7.0 (hb_compile 3.5.3, HMCT 2.6.5, HBDK 4.7.5) · O1.

This float32 HBM uses 32 independent COCO training images for calibration. The following commands identify the historical build. Observe the [YOLOE-26 conversion restriction](../conversion/README.md#source-model) before deployment.

| Role | Exact asset ID | SHA-256 | Bytes |
| --- | --- | --- | ---: |
| model | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1.hbm` | `00340e52995a559be99fce15909babc7cad09e66785f8a596ab71f67bdeb61c4` | 167770984 |

```bash
bash samples/vision/yoloe/model/download.sh --target s100 --variant 26n-native-cal32-20261103-o1
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 26n-native-cal32-20261103-o1 --test-img /path/to/image.jpg
```

See [converted.json](../conversion/converted.json) for source, checkpoint, ONNX, effective configuration, native recipe and OE digests.

## S model profiles (2026-11-03)

[converted_targets_20261103.json](../conversion/converted_targets_20261103.json) lists the weights, graphs, recipes, calibration counts and digests for each board.

| Target | Native variant | Components | Calibration photographs |
| --- | --- | --- | ---: |
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | model | 32 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | model | 32 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | model | 32 |

```bash
python3 samples/vision/yoloe/model/download.py --target s100 --asset-id s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 26n-native-cal32-cpuptq-20261103-o1 --asset-id s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm --model-path /path/to/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm --test-img samples/vision/yoloe/test_data/office_desk.jpg
```

Replace the example paths with your own files. Check predictions on the target before measuring COCO accuracy, Runtime concurrency or C++ throughput with 1 and 2 streams.

<a id="cpu-ptq"></a>
## S CPU PTQ models (2026-11-04)

Use the target-specific INT16 PTQ configuration, compiler metadata and OE report in `converted_targets_20261103.json`. The table includes the three 26n profiles above and the S600 11s model.

| Target | Native variant | Manifest filename | SHA-256 | Bytes |
|---|---|---|---|---:|
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `6582c867d89472f3b5c6aed29944fb15768fcc07adb376965dd831c617a0ed30` | 167799968 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `9358de5bc440818e81cd51fbdf669e68b65dbc32060b95fabc7304e5238ad0f2` | 174226456 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-p/yoloe_26n_seg_pf_nashp_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `bd831c5607a7091c19d63ba4e8ffa0db41d9b818f3a65139550fb19010253efd` | 12553336 |
| s600 | `11s-int16-cal32-cpuptq-s-o1-20261103` | `s:yoloe11_seg:nash-p/yoloe_11s_seg_pf_nashp_640x640_nv12_float_20261103_o1_cpuptq.hbm` | `d0f400a5e1f7d9fe59cbde4b0b0b9841c16b19588d67b660bd7305dfeb5520e5` | 54169136 |

## Mixed-precision X5 downloads

Run from the repository root. Choose `11s-int16`, `11m-int16`, `11l-int16`, `v8s-int16`, `v8m-int16` or `v8l-int16` for three INT16 classification heads and seven FP32 outputs.

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```

| Variant | Asset ID | SHA-256 |
|---|---|---|
| `11s-int16` | `x5:yoloe:yoloe_11s_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `cbb5534008c0670f317d068c562dcd6ec38dc8bff1da7bdfdc16aa692f905dcf` |
| `11m-int16` | `x5:yoloe:yoloe_11m_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `3dde4e9a245bffc7569c10b0457e402305ee371b51bc73dc6c7135f7365de479` |
| `11l-int16` | `x5:yoloe:yoloe_11l_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `dd64f9f66fcd406569a244d1172e86ca0e0e04a4170ad1d1161d662db70339f7` |
| `v8s-int16` | `x5:yoloe:yoloe_v8s_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `02ea489b436e27f4356e6c332b5522ba96d2c969b0dd25243e0b36f29cefa517` |
| `v8m-int16` | `x5:yoloe:yoloe_v8m_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `91a2a7ffa44bf860276907797b7e663c48e2cdb07009eaafe2ddc392250bccb2` |
| `v8l-int16` | `x5:yoloe:yoloe_v8l_seg_pf_bayese_640x640_nv12_cls_int16.bin` | `53e2c35a96993d0faa2237242be0b88a153e6b8797f098d216b5837e185cabb4` |
