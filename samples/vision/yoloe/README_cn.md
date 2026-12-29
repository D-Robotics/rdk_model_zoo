[English](README.md) | 简体中文

# YOLOE-PF（开放词表免提示检测与实例分割）

<a id="overview"></a>
## 算法与来源

**开放词表免提示目标检测与实例分割（Prompt-Free Open-Vocabulary Detection & Segmentation）** 突破了传统 80 类闭集检测器的类别局限，推理时无需输入文本或图像提示即可在板端识别数千类常见物体并分割每个实例的像素轮廓，适用于机器人桌面抓取、开放环境巡检与通用场景理解。

YOLOE-PF（涵盖 `YOLOE-v8`、`YOLOE-11` 与 `YOLOE-26` 系列）基于内置的 4,585 类有序词表预测类别分数与边界框，同时为每个检测实例输出 32 个掩码系数并与共享掩码原型线性组合，一次性生成目标框与精细实例掩码。

- **4,585 类大词表**：开箱覆盖 LVIS / RAM++ 级宽词表目标，完整类别与索引见[随附词表](test_data/classes.names)。
- **多代架构与精度**：支持 `v8/11`（含 X5 INT16 混合精度）及 `26n/s/m/l/x` 多档规模。
- **支持平台与语言**：覆盖 RDK X5 / S100 / S100P / S600 全系列，提供 Python 与 C++ 双语言推理。
- **官方来源**：清华大学 [YOLOE 论文](https://arxiv.org/pdf/2503.07465v1) · [官方仓库](https://github.com/um-assn/yoloe)（X5）· [Ultralytics](https://github.com/ultralytics/ultralytics)（S11 / S26）

<a id="directory"></a>
## 目录结构

```text
yoloe/
├── model/            # 下载脚本、模型标识与 SHA-256 校验值
├── runtime/
│   ├── python/       # Python 命令行入口与 YOLOE 推理类
│   └── cpp/          # CMake 构建、原生 CLI 与三阶段 SDK 库
├── conversion/       # 权重导出、校准与多板卡 OE 编译
├── evaluator/        # COCO 映射评测与全平台板端性能表
├── test_data/        # 样图、4585 类有序词表与结果插图
└── tests/            # 运行时、文档示例与转换主机测试
```

<a id="support-matrix"></a>
## 支持矩阵

`11{s,m,l}` 和 `v8{s,m,l}` 共 6 款 PF 模型覆盖四款板卡 24 种本地转换组合；使用本地编译模型时需显式提供对应文件的 SHA-256。

| PF 变体 | 发布模型 | 本地模型 | 运行语言 |
| --- | --- | --- | --- |
| `11s/m/l` | X5 与 S100（Python） | 四款板卡 | Python / C++ |
| `v8s/m/l` | 见下方 X5 混合精度规格 | 四款板卡 | Python / C++ |
| `11s-native-20261102` | X5（十路 FLOAT32 输出头） | — | Python / C++ |
| `11s/m/l`、`v8s/m/l`（`-int16` 后缀） | X5（Python） | X5（传基础变体名与摘要） | Python / C++ |
| `26n/s/m/l/x` | S100 与 S100P | 四款板卡 | Python / C++ |

> **转换限制（Quarantine）**：`ultralytics==8.4.127` 的 `one2one_cv3` 与 `lrpc.vocab` 存在映射错配，影响 `26{n,s,m,l,x}` 的 20 种新转换组合。
>
> 请直接使用已发布的原模型；修正上游分支与词表映射后，需重新核对权重与 ONNX 输出、COCO 精度及板端结果。

- Python 端按 SDK SCALE 参数反量化 S11 混合输出中的整数头及 S26 `int32/int8` 输出；C++ 端支持 S100/S100P E26 对称 SCALE 输出。
- 本地 FLOAT32 NHWC 模型需指定文件路径与摘要；S600 规格与 X5 INT16 详情见[模型准备](model/README_cn.md)。

<a id="prerequisites"></a>
## 环境前提

- **主机环境**：Python 3.10+、NumPy、OpenCV、SciPy 与 PyYAML（用于模型预览、列表查看与合成张量测试）。
- **板端环境**：匹配目标板卡且含 `hbm_runtime` 的 RDK OS 镜像（S26 参考环境：RDK OS 4.0.5-Beta、UCP 3.13.6、HBRT 4.7.5、OE 3.7.0）。
- **内存预算**：单帧 float32 分类头约占 154 MB，另需预留中间张量与掩码缓冲；多路部署前请先查看 [X5 内存预算](evaluator/README_cn.md#reference-results)。

<a id="quickstart"></a>
## 快速体验

在 RDK X5 的仓库根目录下载发布模型并运行内置办公桌样图 `office_desk.jpg`：

```bash
# 1. 下载模型至 model/x5/ 并校验 SHA-256
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s

# 2. 运行 Python 推理（也可用 runtime/python/run.sh 透传相同参数）
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

在无板卡的开发机上可查看发布清单或使用 `--dry-run` 预览 JSON 配置：

```bash
python3 samples/vision/yoloe/runtime/python/main.py --list-models
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 11s --dry-run
```

如需在 X5 上体验混合精度模型，可显式指定 `11m-int16`：

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```

<a id="expected-results"></a>
## 预期结果

运行成功后退出码为 0，终端打印含目标数量、置信度与 PF 类别 ID 的 JSON，并在 `samples/vision/yoloe/outputs/result.jpg` 生成检测框与实例掩码叠加图；[Python 接口](runtime/python/README_cn.md#results)同时返回原图坐标框与掩码数组。

以下为 S100 量化模型在 `office_desk.jpg` 上的实测效果图：

![S100 上的 YOLOE-11s PF](test_data/source_s11_result_figure.jpg)

![S100 上的 YOLOE-26n PF](test_data/source_s26_result_figure.jpg)

X5 与 S100 的 [Runtime 延迟、FPS、内存预算与测量条件](evaluator/README_cn.md#reference-results) 见评测说明。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md) —— 制品清单、下载脚本与 SHA-256 校验值。
- [Python 推理](runtime/python/README_cn.md) —— CLI 参数、输出协议、库接口与排障指南。
- [C++ 推理](runtime/cpp/README_cn.md) —— 板端程序构建与三阶段 SDK 库集成。
- [模型转换](conversion/README_cn.md) —— X5 E11、S E11 与 S E26 导出、校准与编译配方。
- [评测](evaluator/README_cn.md) —— 显式 PF→COCO 映射、CPU/板端精度评测与参考性能表。
- [示例输入](test_data/README_cn.md) —— 样图、4,585 类词表与结果插图。

<a id="license"></a>
## 许可说明

示例代码遵循仓库 [Apache-2.0 许可](../../../LICENSE)。YOLOE、Ultralytics 及模型权重条款见[上游声明](conversion/UPSTREAM_NOTICE.md)。
