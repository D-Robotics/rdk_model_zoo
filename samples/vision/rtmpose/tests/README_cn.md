[English](README.md) | 简体中文

# RTMPose 主机测试

<a id="overview"></a>
## 离线回归

仓库根使用 Python 3.10+、NumPy、ONNX、ONNX Runtime、PyYAML、OpenCV 及开发头文件、CMake 3.16+、GCC 11+。`test_conversion.py` 检验精度配置，`test_pose.py` 和 `test_evaluator.py` 检验几何、绑定与评测。`test_native.py` 使用 `fake_sdk/` 构建四平台并运行 CTest，`native.cpp` 统计资源，`parity.py` 逐项比对 float32。`TMPDIR` 指向仓库外临时目录。

```bash
python3 -m unittest discover -s samples/vision/rtmpose/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/rtmpose --rule-set strict --parser-mode import
```
