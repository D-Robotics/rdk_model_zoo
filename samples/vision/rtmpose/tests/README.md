English | [简体中文](README_cn.md)

# RTMPose host tests

<a id="overview"></a>
## Offline regression

From repository root with Python 3.10+, NumPy, ONNX, ONNX Runtime, PyYAML, OpenCV including development headers, CMake 3.16+ and GCC 11+. `test_conversion.py` checks precision settings. `test_download.py` verifies S-series model download URLs and SHA-256 handling. `test_pose.py` and `test_evaluator.py` exercise geometry, binding and scoring. `test_native.py` builds all four targets with `fake_sdk/` and runs CTest including `native.cpp` resource counts and `parity.py` exact float32 comparisons. Set `TMPDIR` to external scratch space.

```bash
python3 -m unittest discover -s samples/vision/rtmpose/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/rtmpose --rule-set strict --parser-mode import
```

<a id="performance"></a>
## Board performance

On the target, run from the repository root. Use the matching model path and target. Check that every X5 CPU policy is set to performance before each timing run.

```bash
export D="$HOME/rtmpose-work"
export TARGET=s100
export MODEL="$D/models/rtmpose_body_17_${TARGET}.hbm"
export PATH="/usr/hobot/bin:/usr/sbin:$PATH"
cmake -S samples/vision/rtmpose/runtime/cpp -B "$D/bench-$TARGET" -DRDK_TARGET="$TARGET" -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/bench-$TARGET" --target rtmpose_bench -j2
for n in 1 2; do
  hrt_model_exec perf --model_file "$MODEL" --thread_num "$n" --frame_count 1000
  "$D/bench-$TARGET/rtmpose_bench" "$MODEL" body-17 datasets/coco/assets/bus.jpg "$n" 48 390 245 905
done
```

Runtime uses the SDK performance tool. C++ uses one session per stream, all online CPUs for OpenCV, 20 warmups and 500 frames per stream. Each FRAME line gives stream ID and milliseconds for preprocessing, inference, decoding and total. BENCH gives streams, frames per stream, warmups, OpenCV threads and common elapsed milliseconds. Throughput includes result verification. Timed stages exclude file I/O, decoding the image and drawing. Body and whole-body use the bus image above. Hands use OneHand10K [33.jpg](https://raw.githubusercontent.com/open-mmlab/mmpose/v1.3.2/tests/data/onehand10k/33.jpg) with box 61,154,95,222. Values below are aggregate FPS for one / two streams on X5 DNN 1.24.5 and S UCP 3.13.6.

| Target | Variant | Runtime FPS 1 / 2 | C++ FPS 1 / 2 |
| --- | --- | ---: | ---: |
| x5 | body-17 | 99.65 / 94.45 | 64.14 / 92.95 |
| x5 | hand-21 | 39.85 / 41.88 | 34.52 / 41.77 |
| x5 | wholebody-133 | 29.32 / 30.50 | 25.45 / 30.53 |
| s100 | body-17 | 965.17 / 1337.59 | 296.99 / 583.98 |
| s100 | hand-21 | 289.75 / 317.04 | 143.96 / 284.82 |
| s100 | wholebody-133 | 281.79 / 307.52 | 162.85 / 307.15 |
| s100p | body-17 | 1201.98 / 1715.43 | 385.40 / 752.85 |
| s100p | hand-21 | 324.87 / 352.73 | 174.72 / 339.39 |
| s100p | wholebody-133 | 322.11 / 350.71 | 196.89 / 349.48 |
| s600 | body-17 | 1441.80 / 2841.93 | 560.09 / 1046.54 |
| s600 | hand-21 | 511.70 / 950.81 | 299.14 / 568.38 |
| s600 | wholebody-133 | 505.50 / 934.35 | 278.53 / 527.27 |
