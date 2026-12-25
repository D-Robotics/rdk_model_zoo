English | [简体中文](README_cn.md)

# YOLO26 ReID · Python

<a id="overview"></a>
## Python inference

Run NV12 inference on one BGR person crop and return a 512-dimensional float64 L2-normalized embedding. The crop is stretched directly to 448×448 (`--resize-type 0` only; any other value is rejected). All 10 variants across `x5`, `s100`, `s100p` and `s600` are supported.

<a id="directory"></a>
## Directory structure

`run.sh` invokes `main.py`. `cli.py` selects the artifact and parses options; `reid.py` implements `Yolo26ReID` and its stages.

<a id="environment"></a>
## Environment

Use Python 3.10+, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and `hbm_runtime`. `--help`, `--list-models` and `--dry-run` run on a host without board SDKs; actual inference requires the board runtime.

<a id="usage"></a>
## Usage

Run from this directory. The default input image resolves to the sample's `test_data/person.jpg`.

```bash
bash run.sh --help
bash run.sh --target x5 --dry-run
bash ../../model/download.sh --target x5
bash run.sh --target x5 --variant n --output result
bash run.sh --target x5 --variant n --test-img ../../test_data/person.jpg --no-save
```

Success means exit code 0, the resolved target and artifact path printed first, then a JSON array of 512 floats, and, when saving is enabled, a new `result/embedding.json`. Use `--output DIR` for a new directory; an existing path raises `FileExistsError` unless `--no-save` is given. `--no-save` prints the same output to stdout without creating the directory or file.

<a id="parameters"></a>
## Parameters

| Option | Default | Meaning |
|---|---|---|
| `--target` | `auto` | RDK board identity: auto, x5, s100, s100p or s600 |
| `--variant` | `n` | Model variant: n, s, m, l, x or n-market, s-market, m-market, l-market, x-market |
| `--model-path` | `null` | Local artifact override |
| `--test-img` | `samples/vision/yolo26_reid/test_data/person.jpg` | Input BGR person crop |
| `--output` | `result` | New directory receiving `embedding.json` |
| `--list-models` | `false` | Print release URLs, hashes, sizes and paths and exit |
| `--dry-run` | `false` | Resolve and print the target and path without loading the SDK |
| `--no-save` | `false` | Disable directory and file output |
| `--resize-type` | `0` | Resize mode; only 0 (448×448 direct stretch) is accepted |

`--target auto|x5|s100|s100p|s600` · `--variant n|s|m|l|x|n-market|s-market|m-market|l-market|x-market` · `--model-path PATH` · `--test-img PATH` · `--output DIR` · `--list-models` · `--dry-run` · `--no-save` · `--resize-type 0`

Defaults are `auto`, `n` and `test_data/person.jpg`. Use an explicit target for host inspection. `--list-models` prints 40 lines for `auto` or 10 lines for an explicit target, each showing the OSS URL, SHA-256, byte count and local path. `--resize-type` accepts only `0`; passing another value is rejected by the parser (exit 2), and `Yolo26ReID` raises `ValueError` for any nonzero value. `--model-path` must still match the selected target's NV12 input protocol and produce one 512-dimensional output.

<a id="results"></a>
## Results

Standard output contains two lines: `<target> <artifact-path>`, then one JSON array of 512 finite floats. The array is an L2-normalized float64 unit vector and is written to `embedding.json` when saving. `DIR/embedding.json` contains the same JSON array followed by a newline. The file is a JSON array, not an object with class scores; there are no boxes, thresholds or confidence fields. `--no-save` omits the file and the new directory.

All 40/40 target/variant combinations ran on real X5, S100, S100P and S600 boards with the board `hbm_runtime` SDK, and the 100-crop Python/C++ parity check passed for every combination with minimum cosine similarity at least 0.9999999999999994. Measured board runtime throughput (`hrt_model_exec`, 1 / 2 streams) across the ten variants spans:

| Target | HRT FPS, 1 stream | HRT FPS, 2 streams |
|---|---:|---:|
| X5 | 26.42–235.01 | 26.64–252.16 |
| S100 | 227.42–1757.14 | 243.61–3204.72 |
| S100P | 312.18–2162.75 | 338.06–3639.61 |
| S600 | 425.26–2415.40 | 474.63–4357.01 |

Full per-variant accuracy, parity and throughput tables are in the sample [expected results](../../README.md#expected-results).

<a id="integration-example"></a>
## Integration example

Prepare `model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin` first, then run from the repository root on X5:

```python
import cv2
from samples.vision.yolo26_reid.runtime.python.reid import Yolo26ReID
from samples.vision.yolo26_reid.runtime.python.cli import model_path, ROOT

model = Yolo26ReID(model_path("x5", "n"), "x5", resize_type=0)
try:
    image = cv2.imread(str(ROOT / "test_data/person.jpg"))
    embedding = model.predict(image)
    print(embedding.shape, embedding.dtype)
finally:
    model.close()
```

`predict` returns an owned `float64` array with shape `(1, 512)` and unit norm. The same pipeline is available as `postprocess(infer(preprocess(image)))`.

<a id="stage-io"></a>
## Stage contracts

`preprocess(image)` accepts a nonempty HWC `uint8` BGR array, stretches it to 448×448 with `cv2.resize` (aspect ratio ignored; only stretch mode 0 exists), converts it to NV12 with `bgr_to_nv12_planes`, and returns `{model_name: tensors}`. For X5 the single packed input is named `images` and holds the concatenated Y and UV bytes (448×672 NV12 bytes total). For S100/S100P/S600 the two split inputs are named `y` and `uv` or `images_y` and `images_uv`, with shapes `(1, 448, 448, 1)` and `(1, 224, 224, 2)` and `uint8` dtype.

`infer(inputs)` requires an open session and submits one synchronous frame through `RuntimeSession.run`, returning an owned output mapping that remains valid after later runs and `close()`. The constructor requires exactly one model, one output shaped `(1, 512)`, `(1, 512, 1, 1)` or `(1, 1, 1, 512)`, and output dtype `float32`, `int8`, `int16` or `int32`; `uint8` outputs are additionally allowed on S-series targets. Integer outputs require valid `SCALE` quantization metadata with a scale length of 1 or 512.

`postprocess(outputs)` checks that the output shape and dtype match the bound descriptor, dequantizes integer tensors to `float64`, reshapes to `(1, 512)` and divides by the float64 L2 norm. It raises `ValueError` on descriptor mismatch, nonfinite values or a zero norm, and returns an owned `(1, 512)` `float64` array. `predict(image)` chains `preprocess` → `infer` → `postprocess`.

<a id="troubleshooting"></a>
## Troubleshooting

- Missing artifact: install the local file under `model/<target>/` or pass `--model-path`; `download.sh` downloads and verifies the selected model.
- Binding or descriptor error: verify that the target matches the artifact stack (X5 packed input, S split Y/UV inputs), the output is 512-dimensional and quantized outputs carry `SCALE` metadata. Construction failures close the session before raising.
- Unsupported resize type: pass `--resize-type 0` or omit the flag; other values exit with code 2 or raise `ValueError`.
- Existing output directory: choose a new `--output` path or use `--no-save`.
- Missing image: confirm `--test-img` points to an existing image; the default resolves to the sample's `test_data/person.jpg`.
