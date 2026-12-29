[English](README.md) | 简体中文

# XFeat 离线测试

<a id="overview"></a>
## 主机检查

在仓库根目录执行以下命令。测试在临时目录中为四个平台构建 SDK 替身，检查资源释放和 Python/C++ 结果一致性。

- **Python**　Python 3.10+、NumPy、PyYAML 和 OpenCV 4.6 Python 包。
- **C++**　CMake ≥3.16、C++17 编译器和 OpenCV 开发包，需包含 `calib3d`（OpenCV 4）或 `geometry`（OpenCV 5）。

```bash
python3 -m unittest discover -s samples/vision/xfeat/tests -v
python3 utils/tools/sample_contract/check.py --sample samples/vision/xfeat --rule-set strict --parser-mode import
```
