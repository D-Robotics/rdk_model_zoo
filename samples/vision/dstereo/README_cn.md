[English](README.md) | 简体中文

# DStereo（双目深度估计）

<a id="overview"></a>
## 算法与来源

DStereo 是地瓜机器人自研的双目深度估计算法，输入已极线校正的左右目图像，输出原图分辨率视差图；提供相机焦距与基线时，可进一步换算米制深度图。

- **核心功能**：双目视差估计、伪彩色可视化及可选米制深度换算
- **支持平台**：RDK X5（`v2.7`）、RDK S100 / S600（`v2.4`、`v3.1`）
- **运行语言**：提供 Python 与 C++ 双语言板端推理实现
- **官方来源**：预编译制品来自 [`D-Robotics/hobot_stereonet`](https://github.com/D-Robotics/hobot_stereonet/tree/ddaa5d14c18e6004e84461fc6e43805007b01ef0/model)，示例图来源见 [`test_data/source.json`](test_data/source.json)

<a id="directory"></a>
## 目录结构

```text
dstereo/
├── model/               # 支持矩阵、下载脚本与 SHA-256 清单
├── runtime/
│   ├── python/          # Python 推理入口、估计器类与启动脚本
│   └── cpp/             # C++ 推理源码、CMake 构建与启动脚本
├── evaluator/           # 板端性能测速脚本、Python/C++ 一致性比对与基准数据
├── test_data/           # 1280×720 已校正左右样图与真机效果图
├── tests/               # 离线主机单元测试与 C++ 契约测试
├── README.md            # 英文说明
└── README_cn.md         # 中文说明
```

<a id="support-matrix"></a>
## 支持矩阵

| 平台 | 版本 | 语言 | 预编译制品 | 模型输入 |
| --- | --- | --- | --- | --- |
| `x5` | `v2.7`（默认） | Python / C++ | `DStereoV2.7_int16.bin` | NV12 `640×352` |
| `s100` | `v2.4` | Python / C++ | `S100_DStereoV2.4_416x640.hbm` | split NV12 `640×416` |
| `s100` | `v3.1`（默认） | Python / C++ | `S100_DStereoV3.1.0_320x576_mix.hbm` | split NV12 `504×280` |
| `s600` | `v2.4` | Python / C++ | `S600_DStereoV2.4_640x416.hbm` | split NV12 `640×416` |
| `s600` | `v3.1`（默认） | Python / C++ | `S600_DStereoV3.1.0_352x640.hbm` | split NV12 `560×308` |

`--variant auto` 会按板卡自动选择默认版本（`x5 → v2.7`，`s100`/`s600 → v3.1`）。详细输入输出张量尺寸见 [`model/variants.json`](model/variants.json)。

<a id="prerequisites"></a>
## 环境前提

- **板卡与系统**：RDK X5（RDK OS ≥ 3.5.0）、RDK S100（Ubuntu 22.04 + hobot-dnn 4.0.5）或 RDK S600（RDK OS V5.1.0）；当前不支持 S100P。
- **Python 依赖**：系统 Python 3.10、NumPy、OpenCV 及板端 `hbm_runtime`。
- **C++ 依赖**：C++17、CMake ≥ 3.16、OpenCV 与板端 DNN/UCP SDK。
- **模型文件**：按目标板卡提前下载对应制品（单文件 9.6 MB–350.5 MB）。

<a id="quickstart"></a>
## 快速体验

在仓库根目录下载模型并运行内置 1280×720 样图（以 RDK S100 `v3.1` 为例）：

```bash
# 1. 下载对应板卡模型（自动校验 SHA-256）
bash samples/vision/dstereo/model/download.sh --target s100 --variant v3.1

# 2. 运行 Python 推理（提供焦距与基线可同时生成深度图）
python3 samples/vision/dstereo/runtime/python/main.py \
  --target s100 --variant v3.1 \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# 预期：退出码 0，结果写入 dstereo-results/
```

快捷入口与主机预览：

- 可用 `bash samples/vision/dstereo/runtime/python/run.sh --target s100 --variant v3.1` 透传参数；省略 `--fx` 与 `--baseline` 时仅输出视差图。
- 在开发机无板卡环境下，可用 `--list-models` 和 `--dry-run` 检查模型配置。

<a id="expected-results"></a>
## 预期结果

运行成功后，在 `--output-dir`（默认 `dstereo-results/`）下生成原图分辨率结果：

- `disparity.npy`：float32 `(H, W)` 原图像素视差（无效或负值置 `0`）。
- `disparity_color.png`：Turbo 伪彩色视差预览图。
- `depth_m.npy` / `depth_mm.png`：传入 `--fx` 与 `--baseline` 时生成的米制浮点深度与 uint16 毫米深度图（截断上限 65.535 m）。
- `report.json`：运行平台、模型版本、SHA-256 与参数记录。

内置 1280×720 样图（`test_data/left.png`、`test_data/right.png`）在板端的实测可视化结果：

![RDK X5 v2.7 视差结果](test_data/result_x5_v2_7.png)

*RDK X5（`v2.7`）视差可视化结果。*

![RDK S100 v3.1 视差结果](test_data/result_s100_v3_1.png)

*RDK S100（`v3.1`）视差可视化结果。*

![RDK S600 v3.1 视差结果](test_data/result_s600_v3_1.png)

*RDK S600（`v3.1`）视差可视化结果。*

完整的三平台延迟实测（Python / C++ / HRT `perf`）、Python–C++ 数值一致性与测速方法请查看 [`evaluator/README_cn.md`](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口索引

- 模型准备：[`model/README_cn.md`](model/README_cn.md) —— 制品矩阵、下载脚本与 SHA-256 校验值。
- Python 运行：[`runtime/python/README_cn.md`](runtime/python/README_cn.md) —— CLI 参数、结果格式与 Python API 集成示例。
- C++ 运行：[`runtime/cpp/README_cn.md`](runtime/cpp/README_cn.md) —— CMake 构建、运行参数与 C++ 接口说明。
- 性能评估：[`evaluator/README_cn.md`](evaluator/README_cn.md) —— 延迟测速脚本、一致性比对与全平台参考性能表。
- 模型转换：不包含 —— 本 Sample 直接交付地瓜机器人官方预编译 TROS 制品，不提供训练与导出配方。

<a id="license"></a>
## 许可说明

示例代码遵循仓库顶层 [Apache-2.0 许可](../../../LICENSE)；官方预编译模型与测试图遵循 [`D-Robotics/hobot_stereonet`](https://github.com/D-Robotics/hobot_stereonet) 及 [`test_data/source.json`](test_data/source.json) 所载条款。
