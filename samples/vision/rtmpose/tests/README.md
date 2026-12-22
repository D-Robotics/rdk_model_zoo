English | [简体中文](README_cn.md)

# RTMPose host tests

<a id="overview"></a>
## Offline regression

From repository root with Python 3.10+, NumPy, ONNX, ONNX Runtime, PyYAML, OpenCV including development headers, CMake 3.16+ and GCC 11+. `test_conversion.py` checks precision settings. `test_pose.py` and `test_evaluator.py` exercise geometry, binding and scoring. `test_native.py` builds all four targets with `fake_sdk/` and runs CTest including `native.cpp` resource counts and `parity.py` exact float32 comparisons. Set `TMPDIR` to external scratch space.

```bash
python3 -m unittest discover -s samples/vision/rtmpose/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/rtmpose --rule-set strict --parser-mode import
```
