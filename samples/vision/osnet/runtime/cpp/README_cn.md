[English](README.md) | 简体中文

# OSNet 原生 C++ 验证

<a id="overview"></a>
## 用途

用固定的 RGB 裁剪图和参考特征核对输入与输出，再用单流或双流测量预处理、同步推理和 L2 归一化耗时。

<a id="directory"></a>
## 目录

- `inc/matching.hpp` 声明不依赖 SDK 的模型接口，`src/matching.cpp` 封装板端实现。
- `inc/cli.hpp`、`src/cli.cpp` 和 `src/main.cpp` 处理参数、固定输入、数值核对和测速报告。
- `run.sh` 核对板型和模型 SHA-256，再通过 `CMakeLists.txt` 在 `build/<target>/` 中编译。

<a id="supported-boards"></a>
## 适用板卡

按[模型准备说明](../../model/README_cn.md)获取 X5 RGB BIN 或 S100/S100P/S600 对应的 F32 输入 HBM。X5 使用 `--fixtures` 导入私有包。S 系列使用相同 HBM 和 Python SDK 生成[配套参考特征](../../evaluator/S_SERIES_cn.md)。

固定输入目录须包含 `images.dat`（已解码 RGB 裁剪图和 Pillow 有符号平面参考字节）以及 `<variant>.f32`（按相同顺序排列，每张图含 512 个原始 float32 值）。

<a id="dependencies"></a>
## 依赖

- CMake ≥3.16、支持 NEON 的 AArch64 C++17 编译器、pthreads 和启动脚本所需的 Python 3。
- X5 使用 `dnn/hb_dnn.h`、libdnn 1.24.5 和 HBRT 3.15.55.0。
- S 系列使用 `hobot/dnn/hb_dnn.h`、`hobot/hb_ucp.h`、libdnn/libhbucp 3.13.6 和 HBRT 4.7.5。

<a id="build"></a>
## 构建

在仓库根目录手动构建 X5 程序。使用启动脚本时会自动执行这一步。

```bash
cpp=samples/vision/osnet/runtime/cpp
cmake -S "$cpp" -B "$cpp/build/x5" -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$cpp/build/x5" --parallel
```

`RDK_TARGET` 必须指定为 `x5`、`s100`、`s100p` 或 `s600`，每种板卡使用独立构建目录。S 系列构建定义 `OSNET_UCP`。SDK 路径默认为 `/usr/hobot/include` 和 `/usr/hobot/lib`，可通过 `RDK_INCLUDE_DIR` 和 `RDK_LIBRARY_DIR` 修改。

主机可通过模拟 SDK 检查模型接口和命令行。需安装 Python 3、NumPy 和 Pillow ≥9.1。在仓库根目录运行下列命令。

```bash
cpp=samples/vision/osnet/runtime/cpp
cmake -S "$cpp" -B "$cpp/build/host-x5" -DRDK_TARGET=x5 -DOSNET_HOST_TESTS=ON
cmake --build "$cpp/build/host-x5" --parallel
(cd "$cpp/build/host-x5" && ctest --output-on-failure)
```

<a id="run"></a>
## 运行

准备好模型和固定输入后，在仓库根目录按需执行以下示例。

```bash
bash samples/vision/osnet/runtime/cpp/run.sh
VARIANT=spatial-rgb-int16 RUNS=3000 OUTPUT_JSON=/tmp/osnet-int16.json \
  bash samples/vision/osnet/runtime/cpp/run.sh
TARGET=s100 VARIANT=s100-f32-int16 FIXTURE_DIR=/data/osnet/s100 \
  bash samples/vision/osnet/runtime/cpp/run.sh
```

逐帧测速时，请指定可写的输出目录。

```bash
BENCHMARK=1 STREAMS=1 WARMUP=20 RUNS=200 ROUNDS=3 OUTPUT_JSON=/absolute/new/e2e-1.json bash samples/vision/osnet/runtime/cpp/run.sh
BENCHMARK=1 STREAMS=2 WARMUP=20 RUNS=200 ROUNDS=3 OUTPUT_JSON=/absolute/new/e2e-2.json bash samples/vision/osnet/runtime/cpp/run.sh
```

<a id="parameters"></a>
## 参数

启动脚本读取以下环境变量。自定义相对路径以当前工作目录为基准。

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| TARGET | x5 | x5 / s100 / s100p / s600 |
| VARIANT | spatial-rgb-late8 | S 系列使用 `<target>-f32-int16` |
| MODEL_PATH | `model/<filename>` | 登记的 BIN/HBM |
| FIXTURE_DIR | `test_data/fixture` | 固定输入与参考特征 |
| BUILD_DIR | `runtime/cpp/build` | 各板卡构建目录的父目录 |
| OUTPUT_JSON | `<BUILD_DIR>/<TARGET>/result.json` | 测速报告 |
| BENCHMARK | 0 | 1 开启逐帧计时 |
| STREAMS | 1 | 测速线程数为 1 或 2 |
| WARMUP | 20 | 每轮每线程预热帧数 |
| RUNS | 3000 / 200 | 默认模式 / 逐帧模式每轮每流帧数 |
| ROUNDS | 3 | 逐帧测速轮数 |
| PYTHON_BIN | python3 | 启动检查 |
| CXX | CMake | 首次配置时选择编译器 |

直接运行二进制时使用位置参数，跳过启动脚本的板型与摘要检查。第一种形式的 `RUNS` 默认为 1000。

```bash
osnet MODEL images.dat reference.f32 result.json [RUNS]
osnet --benchmark MODEL images.dat reference.f32 result.json STREAMS WARMUP RUNS ROUNDS
```

<a id="interface-lifecycle"></a>
## 接口与生命周期

按 [main.cpp](src/main.cpp) 的示例用 `OSNetConfig` 构造 `osnet::OSNet`。每个线程独占一个实例。析构时释放模型、缩放缓存和 SDK 缓冲区，各阶段返回值持有独立存储。

1. `preprocess` 将 RGB `Crop` 缩放到 128×256。`PreparedInput` 保存有符号 RGB 平面，S 系列另存归一化 F32 NCHW 输入。
2. `infer` 上传张量、刷新缓存、同步等待并释放任务，使输出缓存失效后复制 512 个原始浮点值。
3. `postprocess` 做 L2 归一化。`predict` 串联三个阶段。

<a id="results-interpretation"></a>
## 结果解读

每个线程先核对全部固定输入，核对失败时退出码非零。运行成功后查看 `result.json`。

- 默认模式记录 `preprocess_exact`、`feature_max_abs_error` 和 `l2_norm_max_error`。原生推理和流水线各预热 50 次。
- `native_forward`、`pipeline`、`preprocess` 分别给出毫秒级均值、中位数、p95、p99、最小值和最大值。
- 逐帧模式记录每帧各阶段耗时、每轮墙钟时间及按共同墙钟时间计算的总 FPS。每流每轮 200 帧，3 轮共计 600 或 1,200 帧。解码、文件读写与检索在计时范围外。

各板测量值见[参考结果](../../evaluator/README_cn.md#reference-results)。
