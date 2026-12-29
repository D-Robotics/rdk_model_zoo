English | [简体中文](README_cn.md)

# PaddleOCR Python runtime

<a id="overview"></a>
## Python inference

Detect text regions and recognize their content with a two-stage PaddleOCR pipeline.

<a id="directory"></a>
## Directory structure

```text
python/
├── backend.py        # Tensor validation and lazy SDK runners
├── cli.py            # Arguments, model selection and result output
├── contracts.py      # Model pairs, tensor specifications and vocabularies
├── main.py           # Construct OCRPipeline and call predict
├── ocr.py            # Detection, cropping, recognition and CTC decoding
├── preprocess_v3.py  # Shared S-series PP-OCRv3 BGR preprocessing
└── run.sh            # Forward arguments to main.py
```

<a id="environment"></a>
## Environment

- Use the board image’s `hbm_runtime` package for X5 `.bin` or S-series `.hbm` models.
- Use Python 3.10 or later. Host previews require PyYAML. Board inference also needs NumPy, OpenCV and pyclipper for contour expansion.
- Follow [model preparation](../../model/README.md#preparation) to obtain both models. Run commands from the repository root.

Install any missing Python dependencies in the board environment.

```bash
python3 -m pip install numpy opencv-python PyYAML pyclipper
```

<a id="usage"></a>
## Usage

Inspection modes (no SDK, no models needed; success: exit 0):

```bash
python3 samples/vision/paddle_ocr/runtime/python/main.py --help
python3 samples/vision/paddle_ocr/runtime/python/main.py --list-models --target auto
python3 samples/vision/paddle_ocr/runtime/python/main.py --dry-run --target x5
```

After [preparing the default pair](../../model/README.md#preparation) in the sample directory, run `bash samples/vision/paddle_ocr/runtime/python/run.sh` on the board to select the target and fixture automatically.

For X5 models downloaded to `/tmp/rdk-models`, print and save a JSON result with this command.

```bash
python3 samples/vision/paddle_ocr/runtime/python/main.py \
  --target x5 \
  --det-asset-id x5:paddleocr:en_PP-OCRv3_det_640x640_nv12.bin \
  --rec-asset-id x5:paddleocr:en_PP-OCRv3_rec_48x320_rgb.bin \
  --det-model-path /tmp/rdk-models/en_PP-OCRv3_det_640x640_nv12.bin \
  --rec-model-path /tmp/rdk-models/en_PP-OCRv3_rec_48x320_rgb.bin \
  --test-img samples/vision/paddle_ocr/test_data/x5/paddleocr_test.jpg \
  --output-format json \
  --json-output /tmp/paddleocr-x5.json
```

Complete S100 inference (swap target, references, paths, and fixture
together, as one pair):

```bash
python3 samples/vision/paddle_ocr/runtime/python/main.py \
  --target s100 \
  --det-asset-id s:paddle_ocr:s100/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm \
  --rec-asset-id s:paddle_ocr:s100/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm \
  --det-model-path /opt/hobot/model/s100/basic/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm \
  --rec-model-path /opt/hobot/model/s100/basic/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm \
  --test-img samples/vision/paddle_ocr/test_data/s100/gt_2322.jpg \
  --output-format json
```

For custom paths, provide both model IDs and both paths. The runtime checks board identity and model metadata. It uses float32 scores directly even when SDK metadata contains quantization descriptors.

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | choice | auto | execution target: `auto`, `x5`, `s100`, `s100p`, `s600`; real execution requires an exact detected target |
| `--det-asset-id` | string | null | qualified detector reference `group:sample:filename` from `--list-models` |
| `--rec-asset-id` | string | null | qualified recognizer reference for the same pair |
| `--det-model-path` | string | null | local detector model, defaulting to the manifest path under `model/` |
| `--rec-model-path` | string | null | existing local recognizer artifact; required together with the detector path |
| `--vocabulary-path` | string | null | optional S100 dictionary replacement; accepted only on the recorded digest |
| `--test-img` | string | null | BGR input image; when omitted, the fixture of the resolved pair is used |
| `--output-format` | choice | text | `text` or `json` result rendering |
| `--json-output` | string | null | also write the JSON inference result to this path |
| `--priority` | int | 0 | runtime scheduling priority (0-255) |
| `--bpu-cores` | int list | [0] | runtime BPU core indexes |
| `--model-dir` | string | null | destination directory for the explicit `--prepare` operation |
| `--list-models` | flag | false | list manifest-backed pairs without SDK, OpenCV, or pyclipper |
| `--dry-run` | flag | false | resolve a pair and print its static contract without model loading |
| `--prepare` | flag | false | explicitly fetch the selected manifest assets into local paths |

`--list-models`, `--dry-run` and `--prepare` are mutually exclusive.

<a id="results"></a>
## Results

Text mode prints each recognized string with its quadrilateral. JSON contains `target`, `image_shape`, `detector_asset`, `recognizer_asset` and aligned `boxes` and `texts` in detector order. `--json-output` writes the same object to a file.

Box coordinates use source-image pixels. Empty detections skip recognition and return empty lists. See [sample output](../../README.md#expected-results).

<a id="integration-example"></a>
## Integration example

Prepare the S100 PP-OCRv6 pair with the model guide and run this example from the repository root on S100.

```python
import cv2

from samples.vision.paddle_ocr.runtime.python.cli import resolve_pair
from samples.vision.paddle_ocr.runtime.python.ocr import OCRPipeline

pair = resolve_pair("s100")
pipeline = OCRPipeline.from_models(pair, priority=0, bpu_cores=[0])
image = cv2.imread("samples/vision/paddle_ocr/test_data/s100/gt_2322.jpg")
result = pipeline.predict(image)
print(result.texts)
```

`OCRPipeline.from_models` creates reusable stages. Each stage loads its model, validates metadata and applies scheduling on first use.

<a id="stage-io"></a>
## Stage I/O

To inspect intermediate results, replace the last two lines starting at `result =` in the example above.

```python
detector = pipeline.detector
recognizer = pipeline.recognizer
prepared = detector.preprocess(image)
scores = detector.infer(prepared)
regions = detector.postprocess(scores, prepared.image)
for crop in regions.crops:
    inputs = recognizer.preprocess(crop)
    outputs = recognizer.infer(inputs)
    print(recognizer.postprocess(outputs))
```

| Method | Input | Output |
| --- | --- | --- |
| `detector.preprocess` | BGR uint8 image | Original image and 640×640 detector tensors in the formats below |
| `detector.infer` | `DetectionInput` | F32 score map `[1,1,640,640]` |
| `detector.postprocess` | Score map and corresponding source image | Contours thresholded at `0.5`, source-pixel boxes and rectified crops |
| `recognizer.preprocess` | One BGR crop | F32 NCHW `[1,3,48,320]` |
| `recognizer.infer` | Recognition input tensors | `[1,40,97,1]` on X5, `[1,40,97]` for S-series v3, `[1,40,18710]` for v6 |
| `recognizer.postprocess` | F32 sequence scores | A string decoded by greedy CTC |

- X5 uses packed NV12 `[1,960,640,1]`. S100 v6 uses separate Y `[1,640,640,1]` and UV `[1,320,320,2]` planes. Both recognizers use RGB `[0,1]`.
- S-series v3 uses normalized BGR. The detector expects F32 `[1,3,640,640]`. Recognition scales crops to height 48, normalizes to `[-1,1]` and pads on the right with zeros.

Both stages also offer `predict` to compose their three steps. The detector borrows the source image until cropping finishes. Keep it unchanged until then. Returned boxes and crops own their storage.

<a id="troubleshooting"></a>
## Troubleshooting

- **Model mismatch**. Check paired IDs with `--list-models` and inspect paths and tensor specifications with `--dry-run`.
- **Missing model**. Run [download.sh](../../model/download.sh) for the selected pair.
- **Missing pyclipper**. Run `python3 -m pip install pyclipper` in the board Python environment.
- **Garbled text**. PP-OCRv3 uses a fixed English alphabet. PP-OCRv6 uses the bundled dictionary. Recognition errors include the crop index.
