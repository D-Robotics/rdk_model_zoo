[English](README.md) | 简体中文

# YOLO26 SemSeg（ADE20K 语义分割）

<a id="overview"></a>
## 算法与来源

**语义分割（Semantic Segmentation）** 为图像中的每个像素预测所属类别，常用于移动机器人的道路、人行道与障碍物理解，以及室内场景的地面、墙体与家具识别。

YOLO26 SemSeg 基于 [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) 在 80×80 特征网格上输出 ADE20K 150 类像素得分；运行时先将各类得分双线性上采样至 640×640 再逐像素取 `argmax`，Python 入口进一步裁去填充并还原至原图分辨率。

- **多档规模**：提供 `n / s / m / l / x` 五档模型，覆盖低延迟端侧实时分割到高精度场景解析。
- **数据集与类别**：在 ADE20K 150 类场景解析基准上训练与评测，覆盖室内外常见物体与背景。
- **平台与语言**：支持 RDK X5 / S100 / S100P / S600 全系列 BPU 推理，提供 Python 与 C++ 双语言实现。

<a id="directory"></a>
## 目录结构

```text
yolo26_semseg/
├── model/            # 模型下载与 SHA-256 校验
├── runtime/
│   ├── python/       # Python 推理接口与命令行
│   └── cpp/          # C++ 原生推理与双路测速
├── conversion/       # ONNX 导出与量化配置
├── evaluator/        # ADE20K 精度评测、双语言比对与板端性能
├── test_data/        # 示例街景图片
└── tests/            # Python 与 C++ 主机回归测试
```

<a id="support-matrix"></a>
## 支持矩阵

四款板卡均支持 `n / s / m / l / x` 五档模型，输入统一为 letterbox 640×640 NV12 图像。

| 板卡 | march | 变体 | 运行时 | 制品格式 |
| --- | --- | --- | --- | --- |
| `x5` | bayes-e | `n / s / m / l / x` | Python / C++ | `bayese` · `.bin` |
| `s100` | nash-e | `n / s / m / l / x` | Python / C++ | `nashe` · `.hbm` |
| `s100p` | nash-m | `n / s / m / l / x` | Python / C++ | `nashm` · `.hbm` |
| `s600` | nash-p | `n / s / m / l / x` | Python / C++ | `nashp` · `.hbm` |

下载脚本从公网 OSS 拉取模型，并自动校验文件字节数与 SHA-256。

<a id="prerequisites"></a>
## 环境前提

- **板卡与系统**：匹配目标板卡的 RDK 系统镜像（含板端 `hbm_runtime`）；单个模型约占用 2.6–47.3 MB 磁盘空间。
- **Python 依赖**：Python 3.10+、PyYAML、NumPy 与 OpenCV 4.x。
- **C++ 依赖**：CMake 3.16+、C++17、OpenCV 4.x 与板端 DNN SDK（S 系列需 UCP）。

<a id="quickstart"></a>
## 快速体验

在 RDK X5 的 `samples/vision/yolo26_semseg` 目录执行以下命令，下载模型并运行内置街景样图：

```bash
# 1. 下载模型并校验 SHA-256
bash model/download_model.sh --target x5 --variant n

# 2. 运行 Python 语义分割
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```

切换板卡或规模时同步调整 `--target` 与 `--variant` 即可（如 `--target s100 --variant s`）。

<a id="expected-results"></a>
## 预期结果

运行成功后终端打印 `classes` 及画布中检出的类别数量，并在 `result/` 生成三张结果图：

- `result/overlay.png`：原图与语义分割掩码的半透明彩色叠加预览图。
- `result/canvas.png`：含填充区的 640×640 单通道类别 ID 图（像素值 `0–149`）。
- `result/labels.png`：裁去填充并还原至原图尺寸的类别 ID 图，可直接用于逐像素分析。

四款板卡与五档模型的 [ADE20K 精度（mIoU / PA）与单/双路吞吐（FPS）](evaluator/README_cn.md#reference-results) 见评测说明。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md) —— 模型清单、下载脚本与 SHA-256 校验。
- [Python 推理](runtime/python/README_cn.md) —— 命令行参数与三阶段 API 集成示例。
- [C++ 推理](runtime/cpp/README_cn.md) —— CMake 构建、运行与单/双路测速。
- [模型转换](conversion/README_cn.md) —— ONNX 导出、校准数据与量化编译。
- [评测](evaluator/README_cn.md) —— ADE20K 指标计算、Python/C++ 类别图比对与全量基准表。
- [示例输入](test_data/README_cn.md) —— 替换测试图片说明。

<a id="license"></a>
## 许可说明

仓库代码遵循根目录 [Apache-2.0 许可](../../../LICENSE)。上游模型许可见 [AGPL-3.0 声明](conversion/UPSTREAM_NOTICE.md)。
