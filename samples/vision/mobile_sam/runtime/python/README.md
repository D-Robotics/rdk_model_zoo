English | [简体中文](README_cn.md)

# MobileSAM Python Runtime

<a id="overview"></a>
## Python inference

Run the MobileSAM encoder and box-prompted decoder to generate an image segmentation mask.

<a id="directory"></a>
## Directory structure

```text
python/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── cli.py  # Arguments, model selection and result output
├── main.py  # CLI entry: construct model and call predict
├── pipeline.py  # Model initialization and inference stages
└── run.sh  # Run the sample
```

Start with [main.py](main.py): it constructs `MobileSAMPipeline.from_models` and calls `predict`. [pipeline.py](pipeline.py) contains model initialization and inference stages; [cli.py](cli.py) handles arguments, model selection and result output. Model initialization loads the runtime, so applications can reuse one instance for repeated predictions.

<a id="environment"></a>
## Environment

Use Python 3.10+, NumPy, OpenCV and PyYAML in the target RDK image’s `hbm_runtime` environment. Prepare both encoder and decoder model files before inference. See the conversion guide for the target OE toolchain.

The board's SDK must already be installed by its matching system image; do not install `hbm_runtime` from an unrelated host environment. Check the required Python imports from the repository root:

```bash
# cwd: repository root on the selected board
python3 -c "import numpy, cv2, yaml, hbm_runtime; print('runtime dependencies available')"
```

Install Python dependencies in the board SDK environment (`python3 -m pip install numpy opencv-python PyYAML`). Reserve memory for both encoder and decoder to remain loaded simultaneously.

<a id="usage"></a>
## Usage

From the repository root, prepare the default pair for the detected board and run:

```bash
# cwd: repository root; prerequisite: default pair and matching board runtime
python3 samples/vision/mobile_sam/runtime/python/main.py
# expect: exit code 0, JSON on stdout, overlay and binary mask at the requested paths
```

For a fully explicit pair, box and output locations, use the following S100 command:

```bash
python3 samples/vision/mobile_sam/runtime/python/main.py \
  --target s100 \
  --encoder-asset-id s:mobile_sam:nash-e/mobile_sam_image_encoder_norm_512x512_nashe.hbm \
  --decoder-asset-id s:mobile_sam:nash-e/mobile_sam_decoder_512_nashe.hbm \
  --encoder-model-path samples/vision/mobile_sam/model/nash-e/mobile_sam_image_encoder_norm_512x512_nashe.hbm \
  --decoder-model-path samples/vision/mobile_sam/model/nash-e/mobile_sam_decoder_512_nashe.hbm \
  --test-img samples/vision/mobile_sam/test_data/dogs.jpg \
  --img-save-path /absolute/mobile-overlay.jpg \
  --mask-save-path /absolute/mobile-mask.png \
  --box 185,120,380,445 --priority 0 --bpu-cores 0
```

`run.sh` delegates to this CLI and never downloads. The box is expressed in the resized `512x512` image coordinates. A custom model path requires the exact corresponding manifest asset ID.

<a id="parameters"></a>
## Parameters

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `--target` | choice | `auto` | `x5`, `s100`, `s100p`, or `s600` target |
| `--variant` | str | `published` | Use published for the original model, or select an exact converted variant. |
| `--encoder-asset-id` | string | `null` | Exact encoder manifest reference |
| `--decoder-asset-id` | string | `null` | Exact decoder manifest reference |
| `--encoder-model-path` | path | `null` | External encoder path; requires encoder ID |
| `--decoder-model-path` | path | `null` | External decoder path; requires decoder ID |
| `--test-img` | path | samples/vision/mobile_sam/test_data/dogs.jpg | BGR input image |
| `--img-save-path` | path | samples/vision/mobile_sam/test_data/mobile_sam_full_mask_result.jpg | Overlay output |
| `--mask-save-path` | path | samples/vision/mobile_sam/test_data/mobile_sam_binary_mask_result.png | Binary mask output |
| `--box` | `x1,y1,x2,y2` | `[185.0, 120.0, 380.0, 445.0]` | Ordered box in 512-image coordinates |
| `--priority` | integer | `0` | Runtime scheduling priority |
| `--bpu-cores` | integers | `null` | S-series cores; omitted means `[0]`; X5 rejects this option |
| `--list-models` | flag | false | List manifest assets without SDK |
| `--dry-run` | flag | false | Resolve pair and tensor contract without SDK |

<a id="results"></a>
## Results

The CLI prints target, encoder/decoder asset IDs, input path, output mask path, selected mask index and IoU as JSON. It writes an overlay and a `512x512` binary mask. The result mask and low-resolution masks are owned copies of the pipeline result.

<a id="integration-example"></a>
## Integration Example

The complete example below assumes the S100 pair is prepared and runs on a board with `hbm_runtime`:

```python
from pathlib import Path
import cv2

root = Path.cwd()
from samples.vision.mobile_sam.runtime.python.cli import resolve_selection
from samples.vision.mobile_sam.runtime.python.pipeline import MobileSAMPipeline

selection = resolve_selection("s100")
pipeline = MobileSAMPipeline.from_models(selection)
pipeline.set_scheduling_params(priority=0, bpu_cores=[0])
image = cv2.imread(str(root / "samples/vision/mobile_sam/test_data/dogs.jpg"), cv2.IMREAD_COLOR)
if image is None:
    raise FileNotFoundError("test_data/dogs.jpg")
result = pipeline.predict(image, box=(185, 120, 380, 445))
assert result["mask"].shape == (512, 512)
```

<a id="stage-io"></a>
## Stage I/O

In [pipeline.py](pipeline.py), `predict(image, box=...)` calls `encode_image` and then `decode_masks`. If a step fails, `StageError` identifies the failing stage and the pipeline stops.

**`MobileSAMEncoder`**

1. `preprocess` validates the BGR HWC image, converts it to RGB and resizes it to 512x512. It uses float32 to normalize RGB channels with ImageNet means and standard deviations. The result includes a contiguous NCHW tensor and immutable image shape information.
2. `infer` runs the encoder and checks the native embedding against the model metadata.
3. `postprocess` copies the embedding to a float32 array.

**`MobileSAMDecoder`**

1. `preprocess` copies the embedding and records the inputs for this call. Supply the box in the resized 512x512 image’s coordinates. Model metadata sets its shape to `[1,4]` on S and `[1,4]` or `[1,4,1,1]` on X5.
2. `infer` returns `low_res_masks` and `iou_predictions` in their native dtypes.
3. `postprocess` copies both outputs to float32, selects the highest predicted IoU and resizes that candidate’s logits to `512x512` with bilinear interpolation. Pixels with logits `> 0` form the mask.

The runtime reads tensor names and output dimensions from the model metadata.

| Bound output | X5 | S100 / S100P / S600 |
| --- | --- | --- |
| Encoder embedding | `[1,256,32,32]` | `[1,256,32,32]` |
| Decoder masks | `[1,3,128,128]` | `[1,3,H,W]`; positive H/W read from actual metadata |
| Decoder IoU | `[1,3,1,1]` | `[1,3]` or `[1,3,1,1]`, as observed |

Native outputs must match the model metadata exactly. Supported dtypes are `float16`, `float32`, `int8`, `uint8`, `int16` and `int32`. Both stages cast outputs to float32 without dequantization.

- `mask` is a separate boolean array of shape `[512,512]`. The PNG stores false as 0 and true as 255.
- `iou` is the predicted quality score (float). Measuring dataset accuracy requires ground-truth masks.
- `mask_index` is the selected candidate’s index (integer 0–2).
- `low_res_masks` is a float32 copy of all three candidates’ logits with shape `[1,3,H,W]`.

Use a separate model instance for each concurrent worker.

<a id="troubleshooting"></a>
## Troubleshooting

- Missing model: run the explicit model preparation command and check both paths.
- Custom path rejected: provide the exact matching stage asset ID.
- X5 core error: omit `--bpu-cores`; X5 has no selectable BPU core in this interface.
- Invalid box: pass four finite ordered coordinates within `[0,512]`.
- Shape mismatch: inspect `--dry-run` and runtime metadata; do not infer dimensions from a filename.
- Board identity or SDK error: verify the selected target and matching `hbm_runtime` image.

CLI option declarations (including the box parser), the model-free `--list-models`/`--dry-run` modes, image reading and the overlay/mask writes live in [cli.py](cli.py); `main.py` parses, resolves, constructs the pipeline and calls `predict`.
