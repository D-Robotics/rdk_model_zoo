[English](README.md) | 简体中文

# YOLO26 SemSeg · ADE20K

<a id="overview"></a>
## 算法与来源

语义分割为图像中的每个像素标注类别。移动机器人可以用它区分道路、人行道和建筑物，室内机器人也可以据此识别地面与家具。

YOLO26 SemSeg 在 80×80 网格上预测 ADE20K 的 150 类得分。运行时将各类得分双线性上采样到 640×640，再为每个像素选取得分最高的类别。Python 还会把类别图还原到原图尺寸。

- **模型来源** [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics)，提供 `n/s/m/l/x` 五种规模。
- **支持平台** RDK X5、S100、S100P 和 S600，均提供 Python 与 C++ 推理入口。

<a id="directory"></a>
## 目录结构

```text
model/          模型下载与校验
runtime/python/ Python 接口和命令行
runtime/cpp/    原生推理与测速
conversion/     ONNX 导出与量化配方
evaluator/      ADE20K 评测与板端性能数据
test_data/      示例图片
tests/          主机回归测试
```

<a id="support-matrix"></a>
## 支持矩阵

| Target | march | Variant | 运行时 | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | Python / C++ | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | Python / C++ | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | Python / C++ | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | Python / C++ | nashp · .hbm |

下载脚本从公网 OSS 获取模型，并校验字节数和 SHA-256。

<a id="prerequisites"></a>
## 前提

使用 Python 3.10+、PyYAML、NumPy 和 OpenCV 4.x。板端推理需要匹配的 RDK 系统镜像和 hbm_runtime。预留本地制品和三张输出图的存储空间。

<a id="quickstart"></a>
## 快速开始

在 X5 的 `samples/vision/yolo26_semseg` 目录执行。

```bash
bash model/download_model.sh --target x5 --variant n
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```

<a id="expected-results"></a>
## 预期结果

运行成功后，终端打印 `classes` 和画布中的类别数。打开 `result/overlay.png` 查看街景中各类区域的彩色叠加效果。

- `result/canvas.png` 保存含填充区的 640×640 类别图，像素值为 0–149。
- `result/labels.png` 去掉填充区，按原图尺寸保存类别 ID，可直接用于逐像素分析。

四款板卡和五种模型的 ADE20K 精度、单路与双路帧率见[评测参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口索引

- [模型下载](model/README_cn.md)与[测试图片](test_data/README_cn.md)提供模型校验步骤和示例输入。
- [Python](runtime/python/README_cn.md) 提供命令行与分阶段调用示例，[C++](runtime/cpp/README_cn.md) 介绍构建、推理与测速。
- [模型转换](conversion/README_cn.md)介绍 ONNX 导出与量化，[评测](evaluator/README_cn.md)介绍精度计算和类别图对比。

<a id="license"></a>
## 许可证

仓库代码遵循根目录的 [Apache-2.0 许可](../../../LICENSE)。上游模型许可见 [AGPL-3.0](conversion/UPSTREAM_NOTICE.md)。
