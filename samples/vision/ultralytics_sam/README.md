# Single-box segmentation with SAM

[中文](README_cn.md)

This experimental image pipeline targets SAM B/L and SAM 2 or 2.1 T/S/B/L. For a box in original image pixels, it produces a binary mask. Video memory, point prompts and automatic mask generation are outside this sample.

1. [Export the graphs](conversion/README.md) with Python 3.10+, Ultralytics 8.4.153, PyTorch, ONNX, ONNX Runtime, NumPy and OpenCV.
2. [Run an image](runtime/python/README.md) using CPU graphs or an experimental board encoder plus CPU decoder.
3. [Evaluate box prompts](evaluator/README.md) with pycocotools.

No model files or release results are included. Review [checkpoint terms](https://github.com/ultralytics/assets/releases/tag/v8.4.0) and [Ultralytics licensing](https://www.ultralytics.com/license) before use or redistribution. Run commands from the repository root.

[Native C++ mask inference and benchmarking](runtime/cpp/README.md)
