[English](README.md) | 简体中文

# YOLOE-PF 开放词表目标检测与实例分割

<a id="overview"></a>
## 算法与来源

机器人在桌面拾取物品时，既要识别物品类别，也要分清同类物品各自的轮廓。免提示模型 YOLOE-PF 能在板端识别数千类物体，推理时无需输入文字或图像提示。

YOLOE-11 和 YOLOE-26 都使用模型内置的 4585 类有序词表预测类别和检测框。每个目标还会输出 32 个系数，与共享掩码原型组合，得到该实例的掩码。

- **应用场景**包括机器人抓取和场景理解，适用于 LVIS、RAM++ 这类大词表任务。具体类别及编号见[随附词表](test_data/classes.names)。
- **板卡与语言**覆盖 RDK X5、S100、S100P 和 S600，提供 Python 和 C++ 两种实现。
- **官方来源**包括清华大学团队的 [YOLOE 论文](https://arxiv.org/pdf/2503.07465v1)和[官方仓库](https://github.com/um-assn/yoloe)（X5），以及 [Ultralytics](https://github.com/ultralytics/ultralytics)（S11）。

<a id="directory"></a>
## 目录结构

```text
yoloe/
├── model/          # 下载脚本、模型标识与校验值
├── runtime/python/ # Python 命令行入口与 YOLOE 类
├── runtime/cpp/    # CMake 构建、原生程序与应用库
├── conversion/     # 权重导出、校准与编译
├── evaluator/      # COCO 评测与板端性能
├── tests/          # 运行时、文档示例与转换测试
├── test_data/      # 样图与 PF 有序词表
├── README.md       # 英文说明
└── README_cn.md    # 中文说明
```

<a id="support-matrix"></a>
## 支持矩阵

`11{s,m,l}` 和 `v8{s,m,l}` 共 6 款 PF 模型，在四款板卡上有 24 种本地转换组合。使用本地模型时请提供对应文件的 SHA-256。

| PF 变体 | 发布模型 | 本地模型 | 运行语言 |
| --- | --- | --- | --- |
| 11s/m/l | X5 和 S100（Python） | 四款板卡 | Python / C++ |
| v8s/m/l | 见下方 X5 混合精度规格 | 四款板卡 | Python / C++ |
| 11s-native-20261102 | X5，十个 FLOAT32 输出头 | — | Python / C++ |
| 11s/m/l 和 v8s/m/l 加 `-int16` 后缀 | X5（Python） | X5，使用基础变体名和摘要 | Python / C++ |
| 26n/s/m/l/x | S100 和 S100P | 四款板卡 | Python / C++ |

> **转换限制（Quarantine）**　`ultralytics==8.4.127` 的 `one2one_cv3` 与 `lrpc.vocab` 错配，影响 `26{n,s,m,l,x}` 的 20 种新转换组合。
>
> 请使用原发布模型。修正上游分支与词表映射后，需重新核对权重与 ONNX 输出、COCO 精度和板端结果。

- Python 按 SDK 的 SCALE 参数反量化 S11 的 float32/int32/int16 混合输出中的整数头及 S26 的 int32/int8 输出。C++ 支持 S100/S100P E26 对称 SCALE 输出。
- 本地 FLOAT32 NHWC 模型需指定文件路径和摘要。S600 规格与 X5 INT16 用法见[模型准备](model/README_cn.md)。

<a id="prerequisites"></a>
## 环境与前提

- **主机环境**需要 Python 3.10+、NumPy、OpenCV、SciPy 和 PyYAML，可查看参数、预览模型并运行合成张量测试。
- **板端环境**需要带 `hbm_runtime` 的匹配镜像，X5 未指定最低镜像版本。
- **S26 参考环境**为 RDK OS 4.0.5-Beta、UCP 3.13.6、HBRT 4.7.5、OE 3.7.0。
- **内存预算**中，每张图的 float32 分类头约占 154 MB，另需预留中间张量和掩码空间。增加视频流前请查看 [X5 内存用量](evaluator/README_cn.md#reference-results)。

<a id="quickstart"></a>
## 快速开始

在 X5 板端进入仓库根目录，下载模型并运行随附样图。

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

下载脚本将模型保存到 `model/x5/` 并校验发布方 SHA-256。推理直接读取本地模型与 `office_desk.jpg`。也可用 `runtime/python/run.sh` 传入相同参数。

在主机上可查看模型列表，或用 `--dry-run` 预览 JSON 配置，无需加载板端 SDK。

```bash
# cwd: repository root
python3 samples/vision/yoloe/runtime/python/main.py --list-models
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 11s --dry-run
```

如需在 X5 上运行混合精度模型，可显式选择 `11m-int16`。

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```

<a id="expected-results"></a>
## 预期结果

运行成功时退出码为 0，终端打印包含目标数量、分数和 PF 类别 ID 的 JSON。打开 `test_data/result.jpg` 查看叠加图。

[Python 接口](runtime/python/README_cn.md#results)还返回原图坐标框和掩码。

以下为 S100 量化模型在 `office_desk.jpg` 上的示例结果。

![S100 上的 YOLOE-11s PF](test_data/source_s11_result_figure.jpg)

![S100 上的 YOLOE-26n PF](test_data/source_s26_result_figure.jpg)

X5 和 S100 的 Runtime 延迟、FPS 与测量条件见[参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口

- [模型准备](model/README_cn.md) — 制品身份、下载、哈希。
- [模型转换](conversion/README_cn.md) — 导出、校准和编译 X5 E11、S E11 与 S E26 模型。
- [评估](evaluator/README_cn.md) — 显式 PF 映射、CPU/板端后端、COCO 指标、来源与历史性能。
- [Python](runtime/python/README_cn.md) — 参数、协议、库接口与排障。
- [C++ 运行时](runtime/cpp/README_cn.md) — 构建板端程序或集成三阶段 SDK 库。
- [测试数据](test_data/README_cn.md) — 示例图片、类别词表与结果插图。

<a id="license"></a>
## 许可

示例代码遵循仓库 [Apache-2.0 许可](../../../LICENSE)。YOLOE、Ultralytics 及模型权重的许可见[上游声明](conversion/UPSTREAM_NOTICE.md)。
