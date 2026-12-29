English | [简体中文](README_cn.md)

# OSNet person re-identification

<a id="overview"></a>
## Model and sources

Person re-identification (ReID) matches a person crop against a gallery from other cameras. A tracker can also use these appearance features to reconnect tracks after an occlusion.

OSNet combines patterns at multiple scales with channel gates. The x1.0 network trained on Market1501 produces one 512-dimensional vector per crop. Compare normalized vectors by their dot product to rank candidates.

[deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) · [ICCV](https://arxiv.org/abs/1905.00953) · [Official weights](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO.html)

<a id="directory"></a>
## Directory

```text
osnet/
├── model/          # Artifact preparation and identities
├── runtime/        # Python extraction and C++ verification
├── conversion/     # Export, calibration and compile configs
├── evaluator/      # Market1501 metrics and original evidence
├── test_data/      # Privately prepared fixed inputs
├── tests/          # Host behavior tests
└── third_party/    # Pinned upstream source and MIT license
```

<a id="support-matrix"></a>
## Support matrix

| Target | Variant | Runtime | Model source |
| --- | --- | --- | --- |
| x5 | spatial-rgb-late8 (default) | Python / C++ | Archive BIN |
| x5 | spatial-rgb-int16, spatial-rgb | Python / C++ | Private X5 bundle |
| s100 | s100-f32-int16 | Python / C++ | Archive HBM (nash-e) |
| s100p | s100p-f32-int16 | Python / C++ | Archive HBM (nash-m) |
| s600 | s600-f32-int16 | Python / C++ | Archive HBM (nash-p) |

<a id="prerequisites"></a>
## Prerequisites

- X5 with libdnn 1.24.5 and HBRT 3.15.55.0. Allow about 40 MB for the optional X5 TAR, BINs and fixtures.
- S100/S100P with OS 4.0.5-Beta or S600 with OS 5.1.0. Use UCP/DNN 3.13.6 and HBRT 4.7.5.
- Python ≥3.10, NumPy, Pillow ≥9.1 (S100 also supports 9.0.1) and board-provided `hbm_runtime`.
- C++17, CMake ≥3.16 and the board SDK for native benchmarks.

<a id="quickstart"></a>
## Quick start

From the repository root on X5, replace the image path with a person crop you have permission to use. The download verifies SHA-256 and contains only the model.

```bash
python3 samples/vision/osnet/model/download.py --target x5 --download
python3 samples/vision/osnet/runtime/python/main.py --target x5 \
  --variant spatial-rgb-late8 --test-img /absolute/path/person_crop.jpg --output feature.npy
```

For S-series, use the matching target and variant. Here is the S100 example.

```bash
python3 samples/vision/osnet/model/download.py --target s100 --download
python3 samples/vision/osnet/runtime/python/main.py --target s100 \
  --variant s100-f32-int16 --test-img /absolute/path/person_crop.jpg --output feature.npy
```

<a id="expected-results"></a>
## Expected results

Exit code 0 writes a float32 `(512,)` vector to `feature.npy`. The default L2 norm is near 1. Pass `--raw` for the original embedding.

```bash
python3 -c 'import numpy as np; f=np.load("feature.npy"); print(f.shape, f.dtype, np.linalg.norm(f))'
```

See [Market1501 accuracy and board benchmarks](evaluator/README.md#reference-results).

<a id="entry-points"></a>
## Entry points

- [Models](model/README.md) — download and check model files
- [Python](runtime/python/README.md) — extract an embedding and integrate the API
- [C++](runtime/cpp/README.md) — build and benchmark the native runtime
- [Conversion](conversion/README.md) — export, calibrate and compile
- [Evaluation](evaluator/README.md) — measure retrieval accuracy and latency

<a id="license"></a>
## License

Sample code uses [Apache-2.0](../../../LICENSE). Retain the [MIT notice](third_party/LICENSE.deep-person-reid) for upstream OSNet code. The [checkpoint](https://github.com/KaiyangZhou/deep-person-reid/issues/520) and converted models are for research only.

Market1501 prohibits redistribution and commercial use. Supply your own authorized images or private fixtures. See [license terms](third_party/LICENSE_REVIEW.md).
