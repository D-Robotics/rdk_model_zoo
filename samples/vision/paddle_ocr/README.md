English | [简体中文](README_cn.md)

# PaddleOCR two-stage text detection and recognition

<a id="overview"></a>
## Overview

[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) reads text on signs, receipts and documents. A DB detector locates text regions. The pipeline rectifies each crop and decodes the recognizer’s output with CTC.

- PP-OCRv3 uses a fixed English alphabet.
- PP-OCRv6 uses the bundled UTF-8 dictionary for text including Chinese.

![PaddleOCR detection and recognition](test_data/readme_img/paddleocr.png)

<a id="directory"></a>
## Directory structure

```text
paddle_ocr/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation commands and metrics
├── model/  # Model files and download scripts
├── runtime/  # Python and native inference implementations
├── test_data/  # Example inputs
├── tests/  # Host regression tests
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
└── __init__.py  # Python script
```

<a id="support-matrix"></a>
## Support matrix

| Board | Python default | Python alternative | C++ model |
| --- | --- | --- | --- |
| X5 | PP-OCRv3 | — | — |
| S100 | PP-OCRv6 | PP-OCRv3 | PP-OCRv6 |
| S100P | PP-OCRv3 | — | — |
| S600 | PP-OCRv3 | — | PP-OCRv6 (BSP) |

For PP-OCRv3 on S100, select both asset IDs from the same `--list-models` entry. The S600 C++ pair comes from the board image or BSP model package.

<a id="prerequisites"></a>
## Prerequisites

- A board image that ships the `hbm_runtime` package matching the target
  (X5 image for the `.bin` pair, RDK S image for the `.hbm` pair).
- Python 3.10 or newer with NumPy, OpenCV-Python, and PyYAML; `pyclipper`
  is additionally required whenever the detector returns at least one box
  (help, list, and dry-run modes need none of the board SDK packages).
- Prepared model artifacts (see [model preparation](#entry-points)); the
  inference path never downloads.
- All commands below run from the repository root of a full checkout.

<a id="quickstart"></a>
## Quickstart

From the repository root, download the X5 PP-OCRv3 pair and run the bundled test image. The download script prints both paths and SHA-256 digests.

```bash
bash samples/vision/paddle_ocr/model/download.sh --target x5 \
  --det-asset-id x5:paddleocr:en_PP-OCRv3_det_640x640_nv12.bin \
  --rec-asset-id x5:paddleocr:en_PP-OCRv3_rec_48x320_rgb.bin
bash samples/vision/paddle_ocr/runtime/python/run.sh --target x5 --output-format json
```

See [model preparation](model/README.md#preparation) for other boards. On a host, run `bash samples/vision/paddle_ocr/runtime/python/run.sh --list-models` to inspect all five pairs.

<a id="expected-results"></a>
## Expected results

Text output prints each recognized string with its ordered polygon box.
JSON output contains `target`, `image_shape`, `detector_asset`,
`recognizer_asset`, and aligned `boxes`/`texts`, for example:

```json
{
  "target": "x5",
  "boxes": [[[20, 30], [180, 30], [180, 70], [20, 70]]],
  "texts": ["RDK"]
}
```

A successful run exits with code 0. Each box contains four vertices in source-image pixels. Texts follow detector order. Both lists are empty when no text is detected.

S100 reference results:

![Python OCR example](test_data/readme_img/python_demo.jpg)
![C++ OCR example](test_data/readme_img/cpp_demo.jpg)

See [reference results](evaluator/README.md#reference-results) for X5 PP-OCRv3 detector and recognizer throughput on ICDAR2019-ArT.

<a id="entry-points"></a>
## Entry points

- [Model preparation](model/README.md) covers downloads, paths and checksums.
- [Python runtime](runtime/python/README.md) covers CLI options and stage APIs.
- [C++ runtime](runtime/cpp/README.md) covers S100 and S600 builds and execution.
- [Conversion](conversion/README.md) provides `hb_mapper` and `hb_compile` recipes.
- [Evaluation](evaluator/README.md) explains record formats and metrics.

<a id="license"></a>
## License

Sample code follows the repository [Apache-2.0 license](../../../LICENSE). The model artifacts are
published through the platform release manifests; the PP-OCRv3 and
PP-OCRv6 model weights are PaddlePaddle upstream releases and their use is
governed by the corresponding upstream license. The S100 dictionary and the
C++ demo font are carried from the source deliveries unchanged.
