[English](README.md) | 简体中文

# RTMPose 主机测试

<a id="overview"></a>
## 离线回归

准备 Python 3.10+、NumPy、ONNX、ONNX Runtime、PyYAML、OpenCV 及开发头文件、CMake 3.16+ 和 GCC 11+。将 `TMPDIR` 指向仓库外的临时目录，在仓库根目录运行。

```bash
python3 -m unittest discover -s samples/vision/rtmpose/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/rtmpose --rule-set strict --parser-mode import
```

- `test_conversion.py` 检查精度配置，`test_download.py` 检查 S 系列模型下载地址和 SHA-256 校验。
- `test_pose.py` 与 `test_evaluator.py` 检查几何变换、张量绑定和计分。
- `test_native.py` 用 `fake_sdk/` 构建四个目标并运行 CTest。`native.cpp` 统计资源，`parity.py` 逐项检查 float32 结果是否完全一致。

<a id="performance"></a>
## 板端性能

`benchmark.cpp` 的构建命令、测速条件和结果见[板端吞吐量](../evaluator/README_cn.md#performance)。
