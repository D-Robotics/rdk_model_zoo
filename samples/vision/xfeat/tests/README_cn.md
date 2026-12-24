[English](README.md) | 简体中文

# XFeat 离线测试

<a id="overview"></a>
## 主机检查

从仓库根目录运行，需 Python 3.10+、NumPy、PyYAML、OpenCV 4.6 Python 和开发包、CMake ≥3.16、C++17 编译器。套件在临时目录为四个平台构建 SDK 替身，检查资源清理及 Python/C++ 一致性。

```bash
python3 -m unittest discover -s samples/vision/xfeat/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/xfeat --rule-set strict --parser-mode import
```
