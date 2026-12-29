[English](README.md) | 简体中文

# PaddleOCR 两阶段文字检测与识别

<a id="overview"></a>
## 概述

[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 可读取招牌、票据和文档中的文字。DB 检测器定位文字区域，流水线按检测框裁剪并校正图像，再由识别器通过 CTC 解码得到每个区域的文本。

- PP-OCRv3 使用固定英文字符表。
- PP-OCRv6 使用随仓 UTF-8 词典，支持中文识别。

![PaddleOCR detection and recognition](test_data/readme_img/paddleocr.png)

<a id="directory"></a>
## 目录结构

```text
paddle_ocr/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── tests/  # 主机回归测试
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── __init__.py  # Python 脚本
```

<a id="support-matrix"></a>
## 支持矩阵

| 板卡 | Python 默认模型 | Python 可选模型 | C++ 模型 |
| --- | --- | --- | --- |
| X5 | PP-OCRv3 | — | — |
| S100 | PP-OCRv6 | PP-OCRv3 | PP-OCRv6 |
| S100P | PP-OCRv3 | — | — |
| S600 | PP-OCRv3 | — | PP-OCRv6（BSP） |

S100 上使用 PP-OCRv3 时，请从 `--list-models` 中选择同一组检测和识别模型 ID。S600 的 C++ 模型来自板卡镜像或 BSP 模型包。

<a id="prerequisites"></a>
## 环境前提

- 与目标匹配、自带 `hbm_runtime` 包的板卡镜像（X5 镜像对应 `.bin`
  模型对，RDK S 镜像对应 `.hbm` 模型对）。
- Python 3.10 或更新，含 NumPy、OpenCV-Python、PyYAML；检测器返回
  至少一个框时另需 `pyclipper`（help/list/dry-run 模式不需要任何板端
  SDK 包）。
- 已准备的模型制品（见[入口](#entry-points)）；推理路径不联网下载。
- 以下命令均在完整检出的仓库根目录执行。

<a id="quickstart"></a>
## 快速体验

在仓库根目录下载 X5 的 PP-OCRv3 模型对，再运行随仓测试图。下载脚本会打印两个文件的路径和 SHA-256。

```bash
bash samples/vision/paddle_ocr/model/download.sh --target x5 \
  --det-asset-id x5:paddleocr:en_PP-OCRv3_det_640x640_nv12.bin \
  --rec-asset-id x5:paddleocr:en_PP-OCRv3_rec_48x320_rgb.bin
bash samples/vision/paddle_ocr/runtime/python/run.sh --target x5 --output-format json
```

其他板卡请见[模型准备](model/README_cn.md#preparation)。在主机上可用 `bash samples/vision/paddle_ocr/runtime/python/run.sh --list-models` 查看五组模型。

<a id="expected-results"></a>
## 预期结果

文本输出逐行打印识别字符串及其有序多边形框。JSON 输出包含 `target`、
`image_shape`、`detector_asset`、`recognizer_asset` 与对齐的
`boxes`/`texts`，例如：

```json
{
  "target": "x5",
  "boxes": [[[20, 30], [180, 30], [180, 70], [20, 70]]],
  "texts": ["RDK"]
}
```

推理成功时退出码为 0。`boxes` 中的四个顶点以原图像素为单位，`texts` 按检测框顺序排列。未检测到文字时两个列表均为空。

S100 参考结果：

![Python OCR example](test_data/readme_img/python_demo.jpg)
![C++ OCR example](test_data/readme_img/cpp_demo.jpg)

X5 PP-OCRv3 在 ICDAR2019-ArT 上的检测和识别吞吐量见[参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md)介绍下载脚本、模型路径和校验值。
- [Python 推理](runtime/python/README_cn.md)介绍命令行参数和分阶段调用方法。
- [C++ 推理](runtime/cpp/README_cn.md)介绍 S100 和 S600 的编译与运行方法。
- [模型转换](conversion/README_cn.md)提供 `hb_mapper` 和 `hb_compile` 配方。
- [评估](evaluator/README_cn.md)介绍标注格式和评估指标。

<a id="license"></a>
## 许可

示例代码遵循仓库的 [Apache-2.0 许可](../../../LICENSE)。模型制品经平台发布清单发布；PP-OCRv3 与
PP-OCRv6 权重为 PaddlePaddle 上游发布，其使用受对应上游许可约束。
S100 词典与 C++ 演示字体自源交付原样携带。
