English | [简体中文](README_cn.md)

# YOLO26 SemSeg · ADE20K

<a id="dataset"></a>
## Dataset and input identity

Download ADEChallengeData2016.zip from the [official ADE20K challenge](https://ade20k.csail.mit.edu/). Extract and verify on the data host.

```bash
unzip ADEChallengeData2016.zip -d /data
ROOT=/data/ADEChallengeData2016
set -- "$ROOT"/images/validation/*.jpg
test "$#" -eq 2000 || exit 1
for f do
  id=$(basename "$f" .jpg)
  test -f "$ROOT/annotations/validation/$id.png" || exit 1
done
```

Use the official ADEChallengeData2016 split with 2,000 images/validation/*.jpg and matching annotations/validation/*.png.

<a id="directory"></a>
## Directory structure

eval_ade20k.py provides eval and parity. Keep reports outside this directory.

<a id="environment"></a>
## Environment

Use Python 3.10+, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and hbm_runtime. Install onnxruntime for CPU evaluation.

<a id="command"></a>
## Commands and saved-output format

All listed arguments are required for the indicated mode.

| Argument | Mode | Value |
|---|---|---|
| `--root` | eval, parity | ADEChallengeData2016/ |
| `--backend` | eval, parity | x5 / s100 / s100p / s600 or onnx (eval only) |
| `--model` | eval, parity | Matching .onnx, .bin or .hbm |
| `--output` | eval, parity | New JSON path |
| `--cpp-dir` | parity | 100 C++ maps named `<image-stem>.png` |

Allow 2,000 × mean seconds per image for eval and 100 × combined C++ and Python time for parity, including C++ startup per image. At an illustrative 0.5 s per image per implementation this is about 17 min and 100 s respectively. Actual board times are pending Stage 2B.

Run from this directory. Use new output paths and an existing writable parent. Build the native executable first for parity.

```bash
ROOT=/data/ADEChallengeData2016
MODEL=../model/x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
python3 eval_ade20k.py eval --backend onnx --root "$ROOT" --model /data/semseg/onnx/yolo26n-sem-ade20k_op11.onnx --output /data/cpu.json
python3 eval_ade20k.py eval --backend x5 --root "$ROOT" --model "$MODEL" --output /data/x5.json
mkdir /data/ids
images=("$ROOT"/images/validation/*.jpg)
for img in "${images[@]:0:100}"; do
  name=$(basename "$img" .jpg)
  ../runtime/cpp/build/x5/yolo26_semseg --model-path "$MODEL" --test-img "$img" --output "/data/ids/$name.png" || exit 1
done < /dev/null
python3 eval_ade20k.py parity --backend x5 --root "$ROOT" --model "$MODEL" --cpp-dir /data/ids --output /data/parity.json
```

<a id="metrics"></a>
## Metrics and alignment

Resize labels with nearest neighbors. Exclude void 0 and padding, subtract one from IDs 1–150. Average IoU over classes with target pixels. Pixel accuracy is correct divided by valid pixels.

<a id="outputs"></a>
## Output artifacts

JSON contains model_sha256 and the 150×150 confusion matrix (target rows). parity compares the first 100 sorted canvases and exits nonzero on any different pixel.

<a id="reference-results"></a>
## Reference results

Full validation and board parity have not run for these templates.

<a id="boundaries"></a>
## Input requirements

eval accepts onnx, x5, s100, s100p and s600. parity uses a board backend and zero-based single-channel uint8 PNGs including padding.
