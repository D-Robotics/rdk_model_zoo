English | [简体中文](README_cn.md)

# XFeat paired evaluation

<a id="dataset"></a>
## HPatches sequences

Get the [HPatches sequences](https://github.com/hpatches/hpatches-dataset) under the upstream dataset terms. Extract to `$D/hpatches-sequences-release`. Every i_* or v_* directory needs 1.ppm through 6.ppm and H_1_2 through H_1_6. All five reference pairs per directory are scored.

<a id="directory"></a>
## Directory

Use `evaluate.py` for both stages. Keep captures outside the repository.

<a id="environment"></a>
## Environment

Use a compatible RDK OS image with board-only `hbm_runtime` and X5 DNN 1.24.5 or S DNN/UCP 3.13.6. Use Python 3.10+, NumPy 1.23+, and OpenCV 4.6+. Install ONNX Runtime on the scoring host. MNN time grows quadratically with `--max-kpts`.

```bash
python3 -m pip install onnxruntime numpy opencv-python-headless
```

<a id="command"></a>
## Commands

From the repository root on S100 with matching ONNX and compiled files, capture to a new path.

```bash
export D="$HOME/xfeat-work"
args=(--dataset "$D/hpatches-sequences-release" --target s100 --model-path "$D/s100/compiled/xfeat_s100.hbm" --onnx "$D/export17/model.onnx" --capture "$D/features.npz")
python3 -m samples.vision.xfeat.evaluator.evaluate capture "${args[@]}"
```

Copy the capture and identical inputs to the host. Repeat the two variable definitions above in Bash. Enter the SHA-256 printed by capture via a trusted channel.

```bash
read -r HASH
python3 -m samples.vision.xfeat.evaluator.evaluate score "${args[@]}" --sha256 "$HASH" > "$D/scores.json"
```

Optional matching parameters accepted by both `capture` and `score` (defaults match runtime): `--max-kpts` (`1024`), `--min-cossim` (`0.82`), and `--ransac-thresh` (`3.0`).

<a id="metrics"></a>
## Metrics

Mean over pairs. MHA@1/3/5px counts estimates whose mean four-corner projection error is within the threshold. Failed fits count as misses. Repeatability divides the combined number of detections with a neighbor within 3 px in either projection direction by total co-visible detections in both frames. Matching Score divides co-visible MNN pairs within 3 destination pixels by the smaller co-visible count. Empty denominators score zero.

<a id="outputs"></a>
## Outputs

NPZ holds sparse features and metadata. JSON reports pair count, hashes and FP32/board metrics as fractions. Changes to images, labels, models or matching options invalidate scoring.

<a id="reference-results"></a>
## Reference results

Full HPatches evaluation across 116 sequences, 696 images and 580 pairs. Identical NV12 inputs, at most 1024 points, cosine threshold 0.82 and RANSAC threshold 3 px. Metrics are pair averages.

| Target | MHA@1px | MHA@3px | MHA@5px | Repeatability | Matching Score |
|---|---:|---:|---:|---:|---:|
| FP32 ONNX | 25.86% | 54.31% | 70.00% | 31.09% | 25.45% |
| x5 | 26.72% | 54.83% | 69.66% | 30.75% | 25.05% |
| s100 | 27.41% | 54.14% | 69.31% | 30.93% | 25.27% |
| s100p | 27.41% | 54.14% | 69.31% | 30.93% | 25.27% |
| s600 | 26.38% | 56.21% | 71.21% | 30.96% | 25.29% |

<a id="boundaries"></a>
## Scope

FP32 simulates NV12 encoding. Hardware color rounding may differ. This evaluates planar alignment, without trajectory estimation. Record sequence selection, compiler options and SDK versions alongside results.
