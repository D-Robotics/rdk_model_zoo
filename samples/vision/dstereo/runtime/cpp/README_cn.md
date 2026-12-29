[English](README.md) | 简体中文

# DStereo C++ 推理

<a id="overview"></a>
## C++ 推理概述

本目录提供 DStereo 在 RDK X5、S100、S600 上的原生 C++ 推理实现，直接调用板端 DNN/UCP SDK，对外暴露 `ds::DStereoEstimator`（`preprocess → infer → postprocess → predict`）。

<a id="directory"></a>
## 目录结构

```text
cpp/
├── CMakeLists.txt      # 按 -DRDK_TARGET=x5|s100|s600 构建板端程序（支持主机伪 SDK 测试）
├── run.sh              # 启动 build/dstereo 并透传参数
├── inc/
│   ├── cli.hpp         # Options 结构与参数解析/结果保存声明
│   └── depth.hpp       # Spec、Result、Pair、Heads 与 DStereoEstimator 接口
└── src/
    ├── backend.hpp     # 公共张量元数据校验、缓存分配与反量化逻辑
    ├── backend_x5.cpp  # RDK X5 HB-DNN 后端适配
    ├── backend_s.cpp   # RDK S100/S600 DNN + UCP 后端适配
    ├── cli.cpp         # 参数解析、variants.json 读取、NPY/PNG/JSON 输出
    ├── depth.cpp       # 标定校验、前处理、9 通道凸上采样后处理与 predict
    └── main.cpp        # 命令行入口
```

<a id="supported-boards"></a>
## 适用板卡

| 板卡 | 支持状态 | 编译宏与核心依赖 |
| --- | --- | --- |
| RDK X5 | 支持（`v2.7`） | `-DRDK_TARGET=x5`，`libdnn`（`dnn/hb_dnn.h`、`dnn/hb_sys.h`），OpenCV |
| RDK S100 | 支持（`v2.4` / `v3.1`） | `-DRDK_TARGET=s100`，`libdnn` + `libhbucp`（`hobot/dnn/hb_dnn.h`、`hobot/hb_ucp.h`），OpenCV |
| RDK S600 | 支持（`v2.4` / `v3.1`） | `-DRDK_TARGET=s600`，`libdnn` + `libhbucp`，OpenCV |
| RDK S100P | 不支持 | 暂未提供对应模型制品 |

<a id="dependencies"></a>
## 依赖

- C++17 编译器与 CMake ≥ 3.16。
- OpenCV 开发库（`core`、`imgproc`、`imgcodecs`）。
- 匹配目标板卡的系统 DNN/UCP SDK（X5 链接 `dnn`；S100/S600 链接 `dnn` 与 `hbucp`）。
- 仓库公共头/源码 `utils/c_utils/`（`platform_identity`、`sha256`，CMake 自动引入）。

<a id="build"></a>
## 构建

在对应板卡（或配套交叉编译环境）中显式指定 `-DRDK_TARGET`：

```bash
# cwd：samples/vision/dstereo/runtime/cpp
cmake -S . -B build -DRDK_TARGET=s100   # 可选：x5 / s100 / s600
cmake --build build -j
# 预期：生成 build/dstereo 可执行文件
```

- 二进制会在启动时校验编译宏 `BOARD` 与本机板卡身份一致，避免跨板误跑。
- 开发机跑离线契约测试时可追加 `-DDSTEREO_FAKE_SDK=ON`（仅构建测试目标，不生成板端程序）。

<a id="run"></a>
## 运行

先按 [模型准备](../../model/README_cn.md) 下载匹配模型，再在板端执行：

```bash
# cwd：samples/vision/dstereo/runtime/cpp/build
./dstereo --target s100 --variant v3.1 \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# 预期：退出码 0，结果写入 dstereo-results/
```

快捷入口与预检：

```bash
# 在仓库根目录通过 run.sh 启动
bash samples/vision/dstereo/runtime/cpp/run.sh --target s100 --variant v3.1

# 仅查看矩阵或预检模型路径（不加载 BPU 图）
./dstereo --list-models
./dstereo --target s100 --variant v3.1 --dry-run
```

<a id="parameters"></a>
## 参数说明

选项采用空格分隔（`--option value`），不支持 `--option=value`：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--target` | `auto` | 目标板卡：`auto`、`x5`、`s100`、`s600` |
| `--variant` | `auto` | 模型版本：`auto`、`v2.4`、`v2.7`、`v3.1`（`auto`：`x5→v2.7`，`s100/s600→v3.1`） |
| `--model` | `samples/vision/dstereo/model/<filename>` | 显式模型路径，后缀须与平台格式匹配 |
| `--left` | `samples/vision/dstereo/test_data/left.png` | 已校正左目图像（uint8 BGR） |
| `--right` | `samples/vision/dstereo/test_data/right.png` | 已校正右目图像 |
| `--output-dir` | `dstereo-results` | 输出目录（不存在时自动创建） |
| `--fx` | `null` | 原图像素焦距（正数），需与 `--baseline` 成对传入 |
| `--baseline` | `null` | 双目基线（米，正数），需与 `--fx` 成对传入 |
| `--vis-max-disp` | `null` | 伪彩色视差上限（像素） |
| `--list-models` | `false` | 打印 5 组支持矩阵并退出 |
| `--dry-run` | `false` | 打印解析结果并退出，不加载模型 |

<a id="interface-lifecycle"></a>
## 接口与资源生命周期

- **配置结构**：`ds::Options`（[`inc/cli.hpp`](inc/cli.hpp)）保存 CLI 选项与路径；`ds::Spec`（[`inc/depth.hpp`](inc/depth.hpp)）保存目标、版本与输入输出尺寸。
- **RAII 生命周期**：`ds::DStereoEstimator` 构造时校验板卡身份与张量元数据并分配输入/输出缓存，析构时自动释放全部张量内存与模型句柄（不可复制）。
- **并发策略**：单实例内部无锁，调用方需串行调用；多线程并发请为每个线程创建独立实例。静态方法 `postprocess()` 无状态。

三阶段接口说明：

| 方法 | 作用与关键细节 |
| --- | --- |
| `preprocess(left, right) -> Pair` | 校验等尺寸 `CV_8UC3` 左右图，`INTER_LINEAR` 缩放至模型输入尺寸并保存原图尺寸 |
| `infer(pair) -> Heads` | 编码 NV12、执行 BPU 推理并按 `(raw - zero) * scale` 反量化为独立 `CV_32F` 输出头 |
| `postprocess(heads, original, fx, baseline) -> Result` | `v2.4`/`v2.7` 做 9 通道加权凸上采样，`v3.1` 直接取 `disp_pred`；负值置 0 并缩放到原图尺寸，可选计算米制深度 |
| `predict(left, right, fx, baseline) -> Result` | 校验标定参数并顺序执行 `preprocess → infer → postprocess` |

<a id="results-interpretation"></a>
## 结果解释

正常推理退出码为 `0`（不输出冗余日志），异常打印至 stderr 并返回退出码 `1`。`--output-dir` 下输出文件如下：

| 文件 | 格式与含义 |
| --- | --- |
| `disparity.npy` | NumPy `'<f4'` `(H, W)` 原图像素视差，无效或负值置 `0` |
| `disparity_color.png` | Turbo 伪彩色预览图，视差 `<= 0` 为黑色 |
| `depth_m.npy` | 可选 float32 `(H, W)` 米制深度（`fx * baseline / disparity`） |
| `depth_mm.png` | 可选 uint16 毫米深度图，上限裁剪至 `65535` mm（65.535 m） |
| `report.json` | 平台、版本、模型 SHA-256、L2M 环境变量与标定参数记录 |

完整三平台 C++ 延迟实测与 Python 数值一致性数据见 [`evaluator/README_cn.md`](../../evaluator/README_cn.md#reference-results)。
