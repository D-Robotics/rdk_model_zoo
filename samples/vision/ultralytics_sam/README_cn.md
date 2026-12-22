# SAM 单框提示分割

[English](README.md)

实验范围包括 SAM B/L、SAM 2 和 2.1 各 T/S/B/L。输入原图和一个像素坐标框，输出二值掩码。暂不包含视频记忆、点提示或自动分割。

1. 用 Python 3.10+、Ultralytics 8.4.153、PyTorch、ONNX、ONNX Runtime、NumPy 和 OpenCV [导出模型](conversion/README_cn.md)。
2. 用 CPU 双图或实验性的板端编码器搭配 CPU 解码器[运行单图](runtime/python/README_cn.md)。
3. 安装 pycocotools 后[评测框提示分割](evaluator/README_cn.md)。

未附权重及发布指标。使用或分发前请核实[上游权重条款](https://github.com/ultralytics/assets/releases/tag/v8.4.0)和 [Ultralytics 许可](https://www.ultralytics.com/license)。命令均在仓库根目录运行。

[C++ 单框推理与测速](runtime/cpp/README_cn.md)
