[English](README.md) | 简体中文

# C++ 运行 — DStereo

<a id="overview"></a>
## C++ 推理

在 RDK X5、S100 与 S600 上使用原生 DNN/UCP SDK，从已校正的左右目图像运行 DStereo。[`DStereoEstimator`](inc/depth.hpp) 为所选 target/variant 加载一个计算图，校验板卡与张量元数据，并提供 `preprocess`、`infer`、`postprocess` 与 `predict`。在已实测的 S600 `v3.1` 环境中，运行时不会改动 `HB_DNN_USER_DEFINED_L2M_SIZES`，该变量未设置时仍可正常运行，不强制要求手工配置 L2M；`report.json` 会记录实际捕获的环境变量值。

<a id="directory"></a>
## 目录结构

```text
cpp/
├── CMakeLists.txt  # 显式 target 构建（x5/s100/s600）；可选伪 SDK 主机测试
├── run.sh  # 转发参数运行 build/dstereo
├── inc/
│   ├── cli.hpp  # Options、parse、describe 与 save 声明
│   └── depth.hpp  # Spec、Result、Pair、Heads 与 DStereoEstimator 接口
└── src/
    ├── backend.hpp  # 共享张量校验、分配与解码辅助
    ├── backend_s.cpp  # S100/S600 DNN + UCP 后端
    ├── backend_x5.cpp  # X5 HB-DNN 后端
    ├── cli.cpp  # 参数解析、variants.json 加载、预览与报告
    ├── depth.cpp  # 标定校验、preprocess、postprocess 与 predict
    └── main.cpp  # 入口：解析、describe 或执行、保存
```

<a id="supported-boards"></a>
## 适用板卡

| 板卡 | C++ 入口 | 前提 |
| --- | --- | --- |
| X5 | 可用 | `DStereoV2.7_int16.bin`（`v2.7`）、X5 系统 `libdnn`（`dnn/hb_dnn.h`、`dnn/hb_sys.h`；实测 hobot-dnn 3.0.4 / DNN Runtime 1.24.5）、OpenCV 开发库、`-DRDK_TARGET=x5` |
| S100 | 可用 | `S100_DStereoV2.4_416x640.hbm`（`v2.4`）或 `S100_DStereoV3.1.0_320x576_mix.hbm`（`v3.1`）、S100 DNN/UCP SDK（`hobot/dnn/hb_dnn.h`、`hobot/hb_ucp.h`、`libdnn` + `libhbucp`；实测 hobot-dnn 4.0.5 / DNN Runtime 3.13.6）、OpenCV、`-DRDK_TARGET=s100` |
| S600 | 可用 | `S600_DStereoV2.4_640x416.hbm`（`v2.4`）或 `S600_DStereoV3.1.0_352x640.hbm`（`v3.1`）、S600 DNN/UCP SDK（实测 hobot-dnn 5.1.0 / DNN Runtime 3.13.6）、OpenCV、`-DRDK_TARGET=s600` |
| S100P | — | 不支持；运行时与下载脚本均显式拒绝 |

`--variant auto`（默认）在 X5 上映射为 `v2.7`，在 S100/S600 上映射为 `v3.1`。上表 5 组之外的组合（`x5 + v2.4`、`x5 + v3.1`、`s100/s600 + v2.7`、`v3.2`）会在参数解析阶段被拒绝。请按[模型准备](../../model/README_cn.md)准备匹配制品。

<a id="dependencies"></a>
## 依赖

- 工具链：C++17 编译器（匹配 RDK OS 镜像的板端 GCC，或面向该镜像的 OE 交叉编译器）。
- CMake ≥ 3.16。
- OpenCV 开发库，提供 `core`、`imgproc` 与 `imgcodecs`（`find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)`）。
- 板端 SDK：X5 链接 `dnn`，包含 `dnn/hb_dnn.h` / `dnn/hb_sys.h`；S100 与 S600 链接 `dnn` 和 `hbucp`，包含 `hobot/dnn/hb_dnn.h` / `hobot/hb_ucp.h`。
- 构建会自动加入仓库公共 `utils/c_utils` 辅助（`platform_identity.h`、`sha256.h`，生产构建还会编译 `platform_identity.cc`）。

<a id="build"></a>
## 构建

目标板卡通过 `-DRDK_TARGET=x5|s100|s600` 显式指定；缺少变量或取值非法时 CMake 直接报错。本 Sample 不在 configure 阶段自动探测 SoC。请在匹配的板卡上（或使用匹配的交叉编译器）执行构建：

```bash
# cwd：samples/vision/dstereo/runtime/cpp（RDK X5）
cmake -S . -B build -DRDK_TARGET=x5
cmake --build build -j
# 预期：build/dstereo，链接 X5 libdnn 与 OpenCV

# cwd：samples/vision/dstereo/runtime/cpp（RDK S100）
cmake -S . -B build -DRDK_TARGET=s100
cmake --build build -j
# 预期：build/dstereo，链接 libdnn + libhbucp 与 OpenCV

# cwd：samples/vision/dstereo/runtime/cpp（RDK S600）
cmake -S . -B build -DRDK_TARGET=s600
cmake --build build -j
# 预期：build/dstereo，链接 libdnn + libhbucp 与 OpenCV
```

生产构造函数会在运行时校验编译宏 `BOARD` 与系统身份文件读取到的板卡身份（`rdk::identify_target(rdk::read_native_identity())`）是否一致，不一致时以 `Local or build target mismatch` 失败退出；请运行与板卡同 target 的二进制。仅在主机测试时添加 `-DDSTEREO_FAKE_SDK=ON`：它会基于 `tests/fake_sdk/` 下的 SDK 替身构建 `test_cli`、`test_native_contract`、`test_native_io` 与 `test_resources`，不链接厂商 SDK，也不生成板端可执行程序。`run.sh` 使用转发参数运行 `build/dstereo`。

<a id="run"></a>
## 运行

先准备制品（见[模型准备](../../model/README_cn.md)），然后在匹配板卡的构建目录运行：

```bash
# cwd：samples/vision/dstereo/runtime/cpp/build（RDK X5；auto -> x5 + v2.7）
./dstereo --fx 507.53142614849384 --baseline 0.06554171017544054
# 预期：退出码 0；在 dstereo-results/ 写入 disparity.npy、disparity_color.png、
# depth_m.npy、depth_mm.png 与 report.json

# cwd：samples/vision/dstereo/runtime/cpp/build（RDK S100；auto -> s100 + v3.1）
./dstereo --target s100 --variant v3.1 \
  --fx 507.53142614849384 --baseline 0.06554171017544054

# cwd：samples/vision/dstereo/runtime/cpp/build（RDK S600；auto -> s600 + v3.1）
./dstereo --target s600 --variant v3.1 \
  --fx 507.53142614849384 --baseline 0.06554171017544054
```

带显式路径与标定值的自定义命令：

```bash
# cwd：samples/vision/dstereo/runtime/cpp/build
./dstereo --target s100 --variant v3.1 \
  --model ../../../model/S100_DStereoV3.1.0_320x576_mix.hbm \
  --left ../../../test_data/left.png \
  --right ../../../test_data/right.png \
  --output-dir dstereo-results \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# 预期：退出码 0；额外写入 depth_m.npy 与 depth_mm.png
```

默认左右图与解析后的模型路径基于编译期 `SAMPLE` 目录（`samples/vision/dstereo`）。命令行中的相对路径按当前工作目录解析。在仓库根目录也可执行 `bash samples/vision/dstereo/runtime/cpp/run.sh --target s100 --variant v3.1 --fx 507.53142614849384 --baseline 0.06554171017544054`，使用仓库根目录相对默认路径运行同一二进制。未提供 `--fx` 与 `--baseline` 时只写视差文件与报告。

不加载计算图的列表与 dry-run：

```bash
# cwd：samples/vision/dstereo/runtime/cpp/build
./dstereo --list-models
./dstereo --target s100 --variant v3.1 --dry-run
# 预期：5 行 "target variant filename"，或 1 行 "target variant model"
```

`./dstereo --help`（或 `-h`）会打印用法说明并以退出码 `0` 结束。

<a id="parameters"></a>
## 参数

选项使用分离的参数值（`--option value`），不支持 `--option=value`。开关参数不接收值。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--target` | `auto` | 板卡：`auto`、`x5`、`s100` 或 `s600`；`auto` 在运行时根据本机板卡身份解析 |
| `--variant` | `auto` | 计算图版本：`auto`、`v2.4`、`v2.7` 或 `v3.1`；`auto` 将 `x5` 映射为 `v2.7`，将 `s100`/`s600` 映射为 `v3.1` |
| `--model` | 解析为 `samples/vision/dstereo/model/<所选文件名>` | 编译后的 BIN 或 HBM；后缀必须匹配矩阵格式（X5 为 `.bin`，S100/S600 为 `.hbm`） |
| `--left` | `samples/vision/dstereo/test_data/left.png` | 已校正左目图像（uint8 BGR） |
| `--right` | `samples/vision/dstereo/test_data/right.png` | 匹配的已校正右目图像 |
| `--output-dir` | `dstereo-results` | 输出目录，不存在时创建 |
| `--fx` | `null` | 原图像素焦距（正数）；必须与 `--baseline` 同时提供 |
| `--baseline` | `null` | 基线（米，正数）；必须与 `--fx` 同时提供 |
| `--vis-max-disp` | `null` | 预览着色使用的正数最大视差（原图像素） |
| `--list-models` | `false` | 打印全部 5 行矩阵行并退出 |
| `--dry-run` | `false` | 打印解析后的选择并退出，不加载计算图 |

`--fx`/`--baseline` 必须为有限正数且成对提供；非正/非有限数值、不受支持的 target/variant 组合以及未知选项都会失败。

<a id="interface-lifecycle"></a>
## 接口与资源生命周期

- 配置：[`inc/cli.hpp`](inc/cli.hpp) 中的 `ds::Options` 保存 `Spec spec`、`std::string model`、`left`、`right`、`dir`、`Number fx`、`baseline`、`maximum`，以及 `bool list`、`dry`。[`inc/depth.hpp`](inc/depth.hpp) 中的 `ds::Spec` 保存 `target`、`variant`、`filename`、`cv::Size input` 与 `output`。
- 模型：`ds::DStereoEstimator` 拥有一个经过校验的计算图。构造函数校验 `spec.target` 与编译宏 `BOARD` 及本机身份（`rdk::identify_target(rdk::read_native_identity())`）一致，检查模型后缀（X5 为 `.bin`，S100/S600 为 `.hbm`）与受支持版本组合，随后打开计算图、校验全部张量元数据并分配张量。它不会设置或修改 `HB_DNN_USER_DEFINED_L2M_SIZES`。析构函数释放全部已分配输入/输出张量与打包模型句柄。该估计器不可复制（`std::unique_ptr<Impl>`）。
- 数据流：`preprocess(const cv::Mat&, const cv::Mat&) -> Pair` 校验尺寸一致的非空 `CV_8UC3` uint8 BGR 图像，按矩阵 `input_size` 用 `INTER_LINEAR` 缩放并记录原始尺寸。`infer(const Pair&) -> Heads` 将两幅视图编码为 NV12 uint8 平面并校验计算图张量元数据：X5 `v2.7`（`640×352`）使用每目一个打包张量的双输入 `infra1`/`infra2`；S100/S600 `v2.4`（`640×416`）使用 4 个拆分 Y/UV 输入 `infra1_y`/`infra1_uv`/`infra2_y`/`infra2_uv`；S100/S600 `v3.1`（S100 `504×280`，S600 `560×308`）使用 4 个拆分 Y/UV 输入 `img1_y`/`img1_uv`/`img2_y`/`img2_uv`。它按 `(raw - zero) * scale` 反量化 SCALE 输出，并按语义顺序返回独立的 float32 输出：X5 `v2.7` 输出 `disp [1,9,88,160]`（int32，逐通道 SCALE）与 `spx [1,9,352,640]`（int16，SCALE）；S100/S600 `v2.4` 输出 `disp [1,9,104,160]` 与 `spx [1,9,416,640]`（均为 float32，S100 的 `initdisp`/`initspx` 辅助输出会被安全忽略）；S100/S600 `v3.1` 输出单个 float32 `disp_pred`（S100 `[1,320,576]`，S600 `[1,352,640]`）。`postprocess(const Heads&, cv::Size, Number fx, Number baseline) -> Result` 为静态、无 SDK 依赖，对 `v2.4`/`v2.7` 用九通道加权凸上采样融合 9 个候选与全分辨率权重，对 `v3.1` 使用单个 `disp_pred` 平面，将负视差截断为 0，恢复原图分辨率（`INTER_LINEAR` 缩放并按 `original.width / plane.cols` 缩放视差）并计算可选深度；`predict` 串联以上阶段。`Result` 包含 CV_32F `cv::Mat disparity`（原图像素）与可选 CV_32F `cv::Mat depth`（米）。`ds::validate(fx, baseline)` 负责标定参数契约。
- 线程边界：内部不提供锁，对同一估计器的调用由调用方串行化。并发工作线程应各自持有独立估计器实例。`postprocess` 无状态。

<a id="results-interpretation"></a>
## 结果解释

`--list-models` 每个矩阵行打印一行：`target variant filename`。`--dry-run` 打印 `target variant resolved_model_path`。正常推理成功时不输出 stdout 并返回退出码 `0`；异常会向 stderr 打印错误并返回退出码 `1`。

各 variant 的计算图输入/输出张量名、shape、dtype 与量化处理见[接口与资源生命周期](#interface-lifecycle)。

`--output-dir` 下的输出：

| 文件 | 格式与含义 |
| --- | --- |
| `disparity.npy` | NumPy `'<f4'` `(H, W)` float32 原图像素视差；无效或负值像素为 `0` |
| `disparity_color.png` | Turbo 调色板 BGR 预览；视差 `<= 0` 为黑色；由 `--vis-max-disp` 或当前帧最大值决定色标上限 |
| `depth_m.npy` | 同时提供 `--fx` 与 `--baseline` 时的可选 float32 `(H, W)` 深度（米） |
| `depth_mm.png` | 可选 uint16 深度（毫米），裁剪到 `0..65535` |
| `report.json` | OpenCV `FileStorage` JSON，包含 `target`、`variant`、模型 `sha256`、实际捕获的 `HB_DNN_USER_DEFINED_L2M_SIZES`，提供标定时还包含 `fx`/`baseline` |

视差与深度使用原图校正尺寸。深度在视差为正处按 `fx * baseline / disparity` 计算，其余位置为 `0`；极小的正视差会在 `depth_m.npy` 中产生很大的深度长尾，而 `depth_mm.png` 在 65.535 m（`65535` mm）处裁剪。本运行时不测量延迟或精度。

三平台已记录环境下的 C++ 中位延迟（固定 1280×720 测试图，预热 3 次后 11 次 `predict()` 中位数，CPU governor 为 `performance`）为：RDK X5 `v2.7` 114.71 ms（8.72 FPS）；RDK S100 `v2.4` 28.80 ms（34.72 FPS）、`v3.1` 96.34 ms（10.38 FPS）；RDK S600 `v2.4` 17.53 ms（57.05 FPS）、`v3.1` 68.03 ms（14.70 FPS）。完整环境、Python/HRT 对比与测量条件见 [Sample 预期结果](../../README_cn.md#expected-results)。S600 `v3.1` 在清除 `HB_DNN_USER_DEFINED_L2M_SIZES` 后也已实测正常运行。
