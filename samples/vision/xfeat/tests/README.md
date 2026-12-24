English | [简体中文](README_cn.md)

# XFeat offline tests

<a id="overview"></a>
## Host checks

Run at the repository root with Python 3.10+, NumPy, PyYAML, OpenCV 4.6 Python and development packages, CMake ≥3.16 and a C++17 compiler. The suite builds four fake SDK targets in temporary directories and checks cleanup and Python/C++ parity.

```bash
python3 -m unittest discover -s samples/vision/xfeat/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/xfeat --rule-set strict --parser-mode import
```
