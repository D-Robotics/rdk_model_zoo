[English](README.md) | 简体中文

# YOLO26 SemSeg · ADE20K

<a id="overview"></a>
## 概述

使用 [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) 对每个像素进行 150 类场景语义分割。

<a id="directory"></a>
## 目录结构

```text
model/          手动制品检查
runtime/python/ Python 接口和命令行
runtime/cpp/    原生推理与测速
conversion/     ONNX 导出与量化配方
evaluator/      ADE20K 指标和一致性
test_data/      示例图片
tests/          主机回归测试
```

<a id="support-matrix"></a>
## 支持矩阵

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | manual | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | manual | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | manual | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | manual | nashp · .hbm |

采用 manual 手动安装。尚无公开下载地址或已验证摘要。 `sha256: null (unknown)`

<a id="prerequisites"></a>
## 前提

使用 Python 3.10+、NumPy 和 OpenCV 4.x。板端推理需要匹配的 RDK 系统镜像和 hbm_runtime。预留本地制品和三张输出图的存储空间。

<a id="quickstart"></a>
## 快速开始

在 X5 的 samples/vision/yolo26_semseg 目录执行，先将对应的[转换产物](conversion/README_cn.md) 放入 /data。

```bash
mkdir -p model/x5
cp /data/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin model/x5/
bash model/download_model.sh --target x5 --variant n
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```

<a id="expected-results"></a>
## 预期结果与参考测量

本版本的 Stage 2B 精度、百图 Python/C++ 一致性和吞吐量实测均为 `not-run`。

检查 result/canvas.png（640×640，ID 为 0–149）、原图尺寸的 result/labels.png 和预览图 result/overlay.png。

<a id="entry-points"></a>
## 各入口与集成

制品安装、Python 推理、C++ 测速、量化、精度评测与示例图片的说明按下列顺序排列。

[model](model/README_cn.md) · [runtime/python](runtime/python/README_cn.md) · [runtime/cpp](runtime/cpp/README_cn.md) · [conversion](conversion/README_cn.md) · [evaluator](evaluator/README_cn.md) · [test_data](test_data/README_cn.md)

<a id="license"></a>
## 许可证

仓库代码遵循根目录 LICENSE。上游模型许可见 [AGPL-3.0](conversion/UPSTREAM_NOTICE.md).
