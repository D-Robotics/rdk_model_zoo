English | [简体中文](README_cn.md)

# YOLO26 SemSeg · ADE20K

<a id="dataset"></a>
## Dataset and input identity

Use the official ADEChallengeData2016 split with 2,000 images/validation/*.jpg and matching annotations/validation/*.png.

<a id="directory"></a>
## Directory structure

eval_ade20k.py provides eval and parity. Keep reports outside this directory.

<a id="environment"></a>
## Environment

Use Python 3.10+, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and hbm_runtime. Install onnxruntime for CPU evaluation.

<a id="command"></a>
## Commands and saved-output format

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
