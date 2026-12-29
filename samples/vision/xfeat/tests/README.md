English | [简体中文](README_cn.md)

# XFeat offline tests

<a id="overview"></a>
## Host checks

Run the commands below from the repository root. The suite builds SDK doubles for all four targets in temporary directories and checks cleanup and Python/C++ parity.

- **Python** — Python 3.10+, NumPy, PyYAML and OpenCV 4.6 Python bindings.
- **C++** — CMake ≥3.16, a C++17 compiler and OpenCV development files with `calib3d` (OpenCV 4) or `geometry` (OpenCV 5).

```bash
python3 -m unittest discover -s samples/vision/xfeat/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/xfeat --rule-set strict --parser-mode import
```
