[English](README.md) | 简体中文

# YOLOE PF 实例分割

本批通过验证的 6 档 PF 为 `11{s,m,l}` 和 `v8{s,m,l}`，覆盖 X5、S100、S100P、S600 共 24 种组合。历史目录中的已发布资产保留原有版本和验证范围。

> **隔离警告（Quarantine）**　暂停使用 `26{n,s,m,l,x}` 这 5 档的新增转换结果。`ultralytics==8.4.127` 中 `one2one_cv3` 与 `lrpc.vocab` 错配，影响全部 20 种组合。须修正上游分支与词表的对应关系，重新通过权重与 ONNX 数值对照、COCO 精度及板端验证后才能解除隔离。

<a id="overview"></a>
## 概述

YOLOE 在本示例中提供固定 4585 类词表的 Prompt-Free（PF）实例分割。11（E11）使用 DFL16 框回归——64 个框通道在 stride 8/16/32 上按 LTRB 四边各解码为 16-bin 分布——随后做类别内 NMS。26（E26）不使用 DFL（reg_max=1）：框头对每边直接输出一个 LTRB 距离，候选筛选取全局 Top-K 分数，不做 NMS。模型词表固定，不提供任意文字或视觉提示输入。

两版的实例掩码组合方式相同：每个保留候选携带 32 个掩码系数，与模型 32 通道 160×160 原型特征线性组合，再按 sigmoid 中点二值化。

本示例位于 `samples/vision/yoloe`。

来源出处：

- 论文：[YOLOE: Real-Time Seeing Anything](https://arxiv.org/pdf/2503.07465v1)；官方仓库：[um-assn/yoloe](https://github.com/um-assn/yoloe)（X5 源）
- 基础检测器谱系：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)（S11 源）

<a id="directory"></a>
## 目录结构

```text
yoloe/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── tests/
├── test_data/  # 示例输入
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

权重导出、转换准备和评估流程见下方文档。浮点导出检查覆盖图结构；编译与板端运行见[转换指南](conversion/README_cn.md)。

<a id="support-matrix"></a>
## 支持矩阵

| 变体 | x5 | s100 | s100p | s600 | Python | C++ |
| --- | --- | --- | --- | --- | --- | --- |
| v8s/m/l | 本地 | 本地 | 本地 | 本地 | 浮点 | 浮点 |
| 11s-native-20261102 | 已转换，未板测 | — | — | — | 浮点头 | 浮点头 |
| 11s/m/l | 历史发布 + 本地 | 历史发布 + 本地 | 本地 | 本地 | 发布版和本地* | 仅本地浮点† |
| 26n/s/m/l/x（新增转换已隔离） | 本地 | 历史发布 + 本地 | 历史发布 + 本地 | 本地 | 发布版和本地* | S 发布版或本地浮点† |

* Python 支持 S11 发布制品的混合 float32/int32/int16 输出与 S26 的 int32/int8 输出。整数头需要有效的运行时 SCALE 元数据，postprocess 先反量化，再执行与浮点头相同的 logit/sigmoid 解码。可选本地浮点模型需显式 SHA-256。S100 11m 与 11l 是已发布制品，本仓库没有它们的延迟记录。新增 S600 组合需指定本地路径。

† S100 和 S100P 的 [C++ 运行时](runtime/cpp/README_cn.md)支持 YOLOE-26 发布版 INT32/INT8 对称 SCALE 输出。本地转换模型仍须提供 SHA-256 和未量化 FLOAT32 NHWC 输出。X5 和 S11 的发布版请使用 Python。

权重导出与校准/配置准备工作见[转换说明](conversion/README_cn.md)。下方板测数据使用已发布制品测得；本地浮点路线在自行编译后另行测量。

原生依赖、精确模型选择、构建运行命令及运行结果见 [C++ 流程](runtime/cpp/README_cn.md)；下面的快速启动使用 Python。

<a id="prerequisites"></a>
## 环境与前提

Python 3.10+，NumPy、OpenCV、SciPy、PyYAML；实际推理由匹配板卡系统提供 `hbm_runtime`。主机可运行帮助、列表、dry-run 和合成张量测试。

X5 使用提供 `hbm_runtime` 的系统镜像即可，本示例不固定最低镜像版本。S26 参考记录使用 RDK OS 4.0.5-Beta、UCP 3.13.6、HBRT 4.7.5、OE 3.7.0。每张图分类头共约 154 MB float32，另有中间张量和掩码；板端内存预算以目标板实际运行为准。

<a id="quickstart"></a>
## 快速开始

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

在 X5 上执行。下载命令将原制品保存到 `model/x5/` 并校验发布 SHA-256；推理使用随附 `office_desk.jpg`，成功退出为 0，输出 JSON 计数/分数/类别并写入 `test_data/result.jpg`。默认运行不下载。可用 `runtime/python/run.sh` 转发相同参数。

主机检查：

```bash
# cwd: repository root
python3 samples/vision/yoloe/runtime/python/main.py --list-models
python3 samples/vision/yoloe/runtime/python/main.py --target s100 --variant 11s --dry-run
```

dry-run 解析选择并以 JSON 预览显示，不加载模型、不连接板卡。X5 与 S 发布模型按各自原生运行时张量契约执行。

<a id="expected-results"></a>
## 预期结果

输出为原图 xyxy float32 框、sigmoid float32 概率和 int64 PF 类别 ID。X5 E11/v8 保留 `[N,H,W]` bool 整图掩码；S 返回逐检测 ROI 掩码，由 `mask_layout` 区分：S11 为 uint8（裁剪到 letterbox 有效内容区，经 Lanczos4 缩放和可选开运算后输出 0/1），S26 为 bool。空输出框形状为 `[0,4]`，分数和 ID 为 `[0]`。

X5 E11/v8 的 Python 和 C++ 均返回整图掩码（`mask_layout=full`）。在 160×160 上按浮点框裁剪 sigmoid 概率，双线性缩放至 640×640，去除填充后再双线性缩放至原图，严格以 `> 0.5` 判定前景。S E11/v8 和原生 E26 仍使用 ROI。X5 的 64 通道 DFL 模型保留十路 FLOAT32 输出，单路占 153.12 MiB。仅提供单路实测结果。两套输出约占 306.24 MiB，320 MiB CMA/ION 池仅余约 13.76 MiB 供模型与运行时缓冲使用。当前配置不支持双路。

下表为 Runtime 性能（不含前后处理）；端到端性能另含各阶段主机侧开销：

| 模型（参考记录） | 目标 | Runtime 延迟 / FPS |
| --- | --- | --- |
| YOLOE-11s PF | X5 | 146.16 ms / 6.84 |
| YOLOE-11m PF | X5 | 177.14 ms / 5.65 |
| YOLOE-11l PF | X5 | 189.97 ms / 5.26 |
| YOLOE-26n PF | S100 | 4.943 ms / 200.74 |
| YOLOE-26s PF | S100 | 9.944 ms / 100.08 |
| YOLOE-26m PF | S100 | 11.765 ms / 84.55 |
| YOLOE-26l PF | S100 | 13.417 ms / 74.18 |
| YOLOE-26x PF | S100 | 22.013 ms / 45.31 |

X5 为源单线程 libdnn Runtime 记录。S100 为源 2026-09-08、200 帧、warmup、thread_num=1/core_id=0 记录，不含前后处理。S100P 无已发布的 Runtime 测量记录。完整条件与精度边界见[评估说明](evaluator/README_cn.md)。

基于随附 `office_desk.jpg` 的示例结果图：

![YOLOE-11s PF 结果插图](test_data/source_s11_result_figure.jpg)

S100 量化 YOLOE-11s PF 模型在 `office_desk.jpg` 上的示例结果。

![YOLOE-26n PF 结果插图](test_data/source_s26_result_figure.jpg)

S100 量化 YOLOE-26n PF 模型在 `office_desk.jpg` 上的示例结果。

运行本示例会写入 `test_data/result.jpg`；精度指标来自[评估器](evaluator/README_cn.md)。

<a id="entry-points"></a>
## 入口

- [Model](model/README_cn.md) — 制品身份、下载、哈希。
- [转换](conversion/README_cn.md) — 权重导出、浮点输出检查、各平台校准、编译命令与制品记录；包含原始 X5 E11、S E11、S E26 配方——S 源配方产生量化输出，本准备入口保留浮点输出节点，实际编译精度以编译产物元数据为准。
- [评估](evaluator/README_cn.md) — 显式 PF 映射、CPU/板端后端、COCO 指标、来源与历史性能。
- [Python](runtime/python/README_cn.md) — 参数、协议、库接口与排障。
- [C++ 运行时](runtime/cpp/README_cn.md) — 可复用三阶段 C++ 库，包含独立持有的 NV12 输入、浮点绑定和 E11/E26 解码与掩码；SDK 适配器、板卡/模型/词表核验、发布制品选择、CLI 及结果记录一并提供；SDK 构建与板端运行按 C++ 流程指南执行。
- [Test data](test_data/README_cn.md) — 示例图片、类别词表与结果插图。

<a id="license"></a>
## 许可

样例代码沿用源文件 Apache-2.0 声明和仓库 [LICENSE](../../../LICENSE)。权重与上游 YOLOE/Ultralytics 软件遵循其各自许可，仓库代码许可不自动覆盖模型权重；版本来源见概述中的源说明。

<!-- converted-all-20261103 -->

## 本轮 S 系列转换规格（2026-11-03）

本轮新增的独立规格和显式命令见 [模型准备](model/README_cn.md)。板端精度与性能尚未实测。

<!-- BEGIN CPU S CONVERSIONS 20261104 -->

## Additional CPU PTQ S profiles (2026-11-04)

These exact trained-checkpoint exports passed the source host gate and the full-output CPU source/CPU SDK gate (three frozen images plus deterministic random input, atol=1e-4, rtol=1e-3). Each target has its own INT16 PTQ, compiler metadata, OE report and checksum in `converted_targets_20261103.json`. Compiler estimates describe conversion; board accuracy, Runtime 1/2 concurrency and C++ 1/2 streams remain not run.

Models and intermediate outputs stay on dev-server. The Mac holds code and metadata only; Archive uploads stream from server files without a local model copy.

| Target | Native variant | Manifest filename | SHA-256 | Bytes |
|---|---|---|---|---:|
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `6582c867d89472f3b5c6aed29944fb15768fcc07adb376965dd831c617a0ed30` | 167799968 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `9358de5bc440818e81cd51fbdf669e68b65dbc32060b95fabc7304e5238ad0f2` | 174226456 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-p/yoloe_26n_seg_pf_nashp_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `bd831c5607a7091c19d63ba4e8ffa0db41d9b818f3a65139550fb19010253efd` | 12553336 |
| s600 | `11s-int16-cal32-cpuptq-s-o1-20261103` | `s:yoloe11_seg:nash-p/yoloe_11s_seg_pf_nashp_640x640_nv12_float_20261103_o1_cpuptq.hbm` | `d0f400a5e1f7d9fe59cbde4b0b0b9841c16b19588d67b660bd7305dfeb5520e5` | 54169136 |

<!-- END CPU S CONVERSIONS 20261104 -->

### X5 混合精度权重

在仓库根目录使用下列命令。可选规格为 `11s-int16`、`11m-int16`、`11l-int16`、
`v8s-int16`、`v8m-int16`、`v8l-int16`。默认规格保持不变。三路分类头保留 INT16，
其余七个输出为 FP32。11l 双路实测在 320 MiB 专用内存池中仅余 40 KiB，接入相机前请复核内存。

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```
