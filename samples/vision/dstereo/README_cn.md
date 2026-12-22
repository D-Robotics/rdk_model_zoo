[English](README.md) | 简体中文

# DStereo（双目深度估计）

<a id="overview"></a>
## 算法与来源

DStereo 是地瓜机器人自研的双目深度估计算法。给定已极线校正的左右目图像，它在原图分辨率上预测视差；提供真实相机标定时可进一步换算为米制深度。本 Sample 仅交付 5 组官方预编译 TROS DStereo 模型（来源 `D-Robotics/hobot_stereonet@ddaa5d14`）与 Python/C++ 两套运行时，不包含训练或量化教程，也不包含 `conversion/` 与 `evaluator/` 目录。

输入的左右图必须已经极线校正且分辨率一致。米制深度换算依赖该相机对真实且为正的焦距 `--fx`（原图像素）与基线 `--baseline`（米）；未提供时运行时只输出原图像素视差。在已实测的 S600 `v3.1` 环境中，两套运行时在 `HB_DNN_USER_DEFINED_L2M_SIZES` 未设置时均可正常运行，不强制要求手工配置 L2M；实际捕获的值会写入 `report.json`。

来源：DStereo 由地瓜机器人自研；编译制品来自 [`D-Robotics/hobot_stereonet`](https://github.com/D-Robotics/hobot_stereonet/tree/ddaa5d14c18e6004e84461fc6e43805007b01ef0/model)。内置已校正测试图的来源与标定记录见 [`test_data/source.json`](test_data/source.json)。

<a id="directory"></a>
## 目录结构

```text
dstereo/
├── model/               # 制品矩阵、下载脚本、发布清单与校验记录
├── runtime/
│   ├── python/          # Python 推理 CLI、估计器、启动脚本与说明
│   └── cpp/             # C++ 推理、板端后端、CMake 构建与说明
├── test_data/           # 已校正左右图、标定记录与真机结果图
├── tests/               # CLI、阶段、资产与 C++ ABI 的离线主机测试
├── README.md            # 英文说明
└── README_cn.md         # 中文说明
```

本 Sample 不包含 `conversion/` 与 `evaluator/` 目录。两套运行时都从 [`model/variants.json`](model/variants.json) 读取支持矩阵；`.bin` 与 `.hbm` 制品不入库。

<a id="support-matrix"></a>
## 支持矩阵

| Target | Variant | 语言 | 制品与输出几何 |
| --- | --- | --- | --- |
| x5 | v2.7（默认） | Python / C++ | `DStereoV2.7_int16.bin`；NV12 `640×352` → `disp[1,9,88,160]` + `spx[1,9,352,640]`；RDK X5，RDK OS ≥ 3.5.0，实测 hobot-dnn 3.0.4 / DNN Runtime 1.24.5 |
| s100 | v2.4 | Python / C++ | `S100_DStereoV2.4_416x640.hbm`；split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]`；S100 镜像，实测 hobot-dnn 4.0.5 / DNN Runtime 3.13.6 |
| s100 | v3.1（默认） | Python / C++ | `S100_DStereoV3.1.0_320x576_mix.hbm`；split NV12 `504×280` → `disp_pred[1,320,576]`；S100 镜像，实测 hobot-dnn 4.0.5 / DNN Runtime 3.13.6 |
| s600 | v2.4 | Python / C++ | `S600_DStereoV2.4_640x416.hbm`；split NV12 `640×416` → `disp[1,9,104,160]` + `spx[1,9,416,640]`；S600 镜像，实测 hobot-dnn 5.1.0 / DNN Runtime 3.13.6 |
| s600 | v3.1（默认） | Python / C++ | `S600_DStereoV3.1.0_352x640.hbm`；split NV12 `560×308` → `disp_pred[1,352,640]`；S600 镜像，实测 hobot-dnn 5.1.0 / DNN Runtime 3.13.6 |

`--variant auto`（以及下载脚本的 `--variant auto`）将 `x5` 映射为 `v2.7`，将 `s100`/`s600` 映射为 `v3.1`。`x5 + v2.4`、`x5 + v3.1`、`s100 + v2.7`、`s600 + v2.7`、版本 `v3.2` 与目标 `s100p` 均不受支持，下载脚本与两套运行时都会显式拒绝。精确输入输出几何记录在 [`model/variants.json`](model/variants.json)。

<a id="prerequisites"></a>
## 环境前提

- 板卡：RDK X5（RDK OS ≥ 3.5.0；实测 `x5-8g`，Ubuntu 22.04.5，hobot-dnn 3.0.4 / DNN Runtime 1.24.5）；RDK S100（实测 Ubuntu 22.04.5，hobot-dnn 4.0.5 / DNN Runtime 3.13.6）；RDK S600（实测 `s600-64g`，RDK OS V5.1.0，hobot-dnn 5.1.0 / DNN Runtime 3.13.6）。不支持 RDK S100P。
- Python：系统 Python 3.10，依赖 NumPy 与 OpenCV；不依赖发布清单的模型下载脚本仅使用 Python 标准库与仓库公共工具。`hbm_runtime` 仅存在于板端镜像并由公共模块惰性导入。
- C++：C++17 编译器、CMake ≥ 3.16、OpenCV `core`/`imgproc`/`imgcodecs`，以及匹配的板端 SDK（X5 为 `libdnn`；S100/S600 为 `libdnn` + `libhbucp`）。
- 模型制品：需提前下载匹配 target/variant 的制品（单文件 9.6 MB–350.5 MB，见[快速体验](#quickstart)与[模型准备](model/README_cn.md)）。

<a id="quickstart"></a>
## 快速体验

在仓库根目录准备 S100 `v3.1` 制品，并使用内置已校正左右图推理：

```bash
# cwd：仓库根目录
bash samples/vision/dstereo/model/download.sh --target s100 --variant v3.1
# 预期：samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm
# 校验 158795616 字节与 SHA-256 059e85714888775cc1bb5f198cbac71d9c809eb1cc8a2823aba5257f2595cd78

# cwd：仓库根目录
python3 samples/vision/dstereo/runtime/python/main.py --target s100 --variant v3.1 \
  --output-dir dstereo-results \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# 预期：退出码 0；写入 dstereo-results/disparity.npy、disparity_color.png、
# depth_m.npy、depth_mm.png 与 report.json
```

省略 `--target`/`--variant` 或传入 `--target auto --variant auto` 时按本机板卡选择默认版本（`x5` → `v2.7`，`s100`/`s600` → `v3.1`）；`--target all --variant all` 可准备全部 5 个制品。上方标定值是内置 1280×720 测试图在 [`test_data/source.json`](test_data/source.json) 中记录的焦距与基线；请替换为自己已校正相机对的真实标定。同时省略 `--fx` 与 `--baseline` 时只写视差文件。便捷脚本 `bash samples/vision/dstereo/runtime/python/run.sh --target s100 --variant v3.1 --fx 507.53142614849384 --baseline 0.06554171017544054` 会在仓库根目录转发相同参数。在没有板卡或制品的开发机上，可用 `python3 samples/vision/dstereo/runtime/python/main.py --list-models` 与 `--dry-run` 在不加载 SDK 的情况下检查矩阵。

<a id="expected-results"></a>
## 预期结果

成功运行退出码为 `0`，并在 `--output-dir`（默认 `dstereo-results`）下写入原图分辨率结果：

- `disparity.npy`：float32 `(H, W)` 原图像素视差；内置 1280×720 测试图得到 `(720, 1280)`；无效或负值像素为 0。
- `disparity_color.png`：Turbo 彩色预览，无效像素为黑色。
- 同时提供 `--fx` 与 `--baseline` 时增加 `depth_m.npy`（float32，米）与 `depth_mm.png`（uint16，毫米，裁剪到 `0..65535`）。
- `report.json`：记录 target、variant、标定值、模型 SHA-256 与实际捕获的 `HB_DNN_USER_DEFINED_L2M_SIZES`。

内置输入为已校正左右图 [`test_data/left.png`](test_data/left.png) 与 [`test_data/right.png`](test_data/right.png)，均为 1280×720。同一输入在真机回收的可视化结果如下：

![RDK X5 v2.7 视差结果](test_data/result_x5_v2_7.png)

*RDK X5 + `v2.7`：内置 1280×720 测试图输出的 `disparity_color.png`。*

![RDK S100 v3.1 视差结果](test_data/result_s100_v3_1.png)

*RDK S100 + `v3.1`：内置 1280×720 测试图输出的 `disparity_color.png`。*

![RDK S600 v3.1 视差结果](test_data/result_s600_v3_1.png)

*RDK S600 + `v3.1`：内置 1280×720 测试图输出的 `disparity_color.png`。*

### 板端延迟实测

测量条件：固定 1280×720 测试图 `test_data/{left,right}.png`；Python 与 C++ 为预热 3 次后 11 次 `predict()` 的中位延迟，CPU governor 为 `performance`；HRT 为 `hrt_model_exec perf` 单线程 30 帧平均延迟。这些数值仅反映单对图像的单次模型执行延迟，不代表视频流水线吞吐，也不代表数据集精度。`max_abs_diff` 为 Python 与 C++ 输出在原图像素视差上的最大绝对差值。

| 板卡 | 环境 | 版本 | Python | C++ | HRT `perf` | Py–C++ `max_abs_diff` |
| --- | --- | --- | --- | --- | --- | --- |
| RDK X5（`x5-8g`） | Ubuntu 22.04.5，hobot-dnn 3.0.4 / DNN Runtime 1.24.5 | `v2.7`（默认） | 161.89 ms（6.18 FPS） | 114.71 ms（8.72 FPS） | 65.025 ms | 4.578e-5 px |
| RDK S100（`s100`） | Ubuntu 22.04.5，hobot-dnn 4.0.5 / DNN Runtime 3.13.6 | `v2.4` | 37.56 ms（26.63 FPS） | 28.80 ms（34.72 FPS） | 14.157 ms | 4.578e-5 px |
| RDK S100（`s100`） | Ubuntu 22.04.5，hobot-dnn 4.0.5 / DNN Runtime 3.13.6 | `v3.1`（默认） | 98.41 ms（10.16 FPS） | 96.34 ms（10.38 FPS） | 89.647 ms | 0 px |
| RDK S600（`s600-64g`） | RDK OS V5.1.0，hobot-dnn 5.1.0 / DNN Runtime 3.13.6 | `v2.4` | 15.51 ms（64.47 FPS） | 17.53 ms（57.05 FPS） | 6.208 ms | 0 px |
| RDK S600（`s600-64g`） | RDK OS V5.1.0，hobot-dnn 5.1.0 / DNN Runtime 3.13.6 | `v3.1`（默认） | 69.44 ms（14.40 FPS） | 68.03 ms（14.70 FPS） | 63.198 ms | 0 px |

S600 `v3.1` 在清除 `HB_DNN_USER_DEFINED_L2M_SIZES` 后两套运行时也都实测正常运行，不强制要求手工设置该环境变量。

### 深度长尾行为

米制深度仅在视差为正处按 `fx * baseline / disparity` 计算。因此极小的正视差（例如远距离背景的残余视差）会产生非常大的深度长尾：`depth_m.npy` 保留原始 float32 米制值，而 `depth_mm.png` 将 16 位毫米图像裁剪到 `0..65535` mm（即 65.535 m）。无效或负视差像素被置为 `0`，对应深度为 `0`；下游应用可按自身场景对深度长尾做阈值过滤或饱和处理。

<a id="entry-points"></a>
## 入口索引

- 模型准备：[`model/README_cn.md`](model/README_cn.md) —— 支持制品矩阵、带校验下载脚本、真实 URL 与 SHA-256 校验值。
- Python 运行：[`runtime/python/README_cn.md`](runtime/python/README_cn.md) —— CLI、参数表、结果文件与估计器 API。
- C++ 运行：[`runtime/cpp/README_cn.md`](runtime/cpp/README_cn.md) —— 板端后端、构建、运行与 C++ 接口生命周期。
- 模型转换：不包含 —— 本 Sample 仅交付预编译官方 DStereo 制品，不提供导出、量化、校准或训练配方。
- 模型评估：不包含 —— 本 Sample 不提供评估数据配方、数据集精度指标或 benchmark 脚本。

<a id="license"></a>
## 许可说明

示例代码遵循仓库 [Apache-2.0 许可](../../../LICENSE)。DStereo 模型制品与算法为地瓜机器人官方交付物；本仓库未另行声明公开许可协议，使用时应遵循官方发布所附条款。内置测试图沿用 [`test_data/source.json`](test_data/source.json) 所示来源记录的相关条款。
