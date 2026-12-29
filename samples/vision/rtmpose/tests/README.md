English | [简体中文](README_cn.md)

# RTMPose host tests

<a id="overview"></a>
## Offline regression

Use Python 3.10+, NumPy, ONNX, ONNX Runtime, PyYAML, OpenCV with development headers, CMake 3.16+ and GCC 11+. Point `TMPDIR` outside the checkout and run from the repository root.

```bash
python3 -m unittest discover -s samples/vision/rtmpose/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/rtmpose --rule-set strict --parser-mode import
```

- `test_conversion.py` checks precision settings. `test_download.py` checks S-series URLs and SHA-256 handling.
- `test_pose.py` and `test_evaluator.py` cover geometry, tensor binding and scoring.
- `test_native.py` builds all four targets with `fake_sdk/` and runs CTest. `native.cpp` checks resource counts and `parity.py` compares float32 results exactly.

<a id="performance"></a>
## Board performance

See [board throughput](../evaluator/README.md#performance) for `benchmark.cpp` build commands, measurement conditions and results.
