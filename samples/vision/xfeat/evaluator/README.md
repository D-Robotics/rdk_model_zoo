English | [简体中文](README_cn.md)

# XFeat paired evaluation

<a id="dataset"></a>
## HPatches sequences

Download the [HPatches sequences](https://github.com/hpatches/hpatches-dataset) under the dataset license and extract them to `$D/hpatches-sequences-release`.

Each `i_*` or `v_*` directory needs `1.ppm` through `6.ppm` and `H_1_2` through `H_1_6`. Pair the first image with each of the other five.

<a id="directory"></a>
## Directory

Use `evaluate.py` for both stages. Keep captures outside the repository.

<a id="environment"></a>
## Environment

- **Board capture** — Use RDK OS with the board-only `hbm_runtime` and X5 DNN 1.24.5 or S series DNN/UCP 3.13.6.
- **Both stages** — Use Python 3.10+, NumPy 1.23+ and OpenCV 4.6+.
- **Host scoring** — Install ONNX Runtime. MNN matching time grows quadratically with `--max-kpts`.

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

Use the same matching options for `capture` and `score`. Defaults match the runtime.

- `--max-kpts` limits each image to `1024` features.
- `--min-cossim` sets the minimum cosine similarity to `0.82`.
- `--ransac-thresh` sets the target-image reprojection tolerance to `3.0` pixels.

<a id="metrics"></a>
## Metrics

Average each metric over image pairs. A zero denominator gives a score of zero for that pair.

- **MHA@1/3/5px** measures the fraction of pairs whose mean four-corner projection error is within each threshold. Failed fits count as misses.
- **Repeatability** counts co-visible points with a neighbor within 3 px after projection in either direction and divides by the total co-visible count across both images.
- **Matching Score** divides the number of co-visible MNN pairs within 3 destination pixels by the smaller of the two co-visible counts.

<a id="outputs"></a>
## Outputs

NPZ holds sparse features and metadata. JSON reports pair count, hashes and FP32/board metrics as fractions. Changes to images, labels, models or matching options invalidate scoring.

<a id="reference-results"></a>
## Reference results

### Single-image feature extraction throughput

The model input is 640×480. Columns show total FPS for one stream (×1) and two streams (×2). Both measurements exclude pair matching.

- **Runtime** uses `hrt_model_exec perf` for 1000 frames per concurrency setting.
- **C++** measures extraction from an in-memory BGR image to keypoints and descriptors using all online CPU threads. Each stream runs 20 warmup frames and 500 timed frames. Two-stream FPS divides the total timed frame count by shared wall time.

| Target | Runtime FPS ×1 | Runtime FPS ×2 | C++ FPS ×1 | C++ FPS ×2 |
|---|---:|---:|---:|---:|
| x5 | 124.82 | 160.24 | 12.05 | 23.16 |
| s100 | 747.33 | 956.97 | 51.07 | 94.17 |
| s100p | 988.53 | 1313.06 | 66.74 | 123.69 |
| s600 | 793.35 | 1332.68 | 66.18 | 124.95 |

### HPatches matching accuracy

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

FP32 simulates NV12 encoding. Hardware color rounding may differ. For planar alignment comparisons, record sequence selection, compiler options and SDK versions alongside results.
