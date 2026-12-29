[English](README.md) | 简体中文

# YOLO26 ReID · C++17

<a id="overview"></a>
## C++ 推理

输入一张 BGR 行人裁剪图，输出 512 维单位向量。测速时可同时运行一到两路独立推理。

<a id="directory"></a>
## 目录结构

```text
cpp/
├── inc/            # reid.hpp, cli.hpp, backend.hpp
├── src/            # main.cpp, reid.cpp, cli.cpp, backend.cpp
├── CMakeLists.txt  # 选择板卡和 SDK
├── launcher.py     # 定位模型和可执行文件
└── run.sh          # 启动 launcher.py
```

<a id="supported-boards"></a>
## 适用板卡

每款板卡均支持[全部 10 个变体](../../model/README_cn.md#artifacts)。每个目标使用独立构建目录。

| 目标 | 模型 | SDK | 构建目录 |
| --- | --- | --- | --- |
| `x5` | `bayese` · `.bin` | DNN / hbSys | `build/x5` |
| `s100` | `nashe` · `.hbm` | DNN / UCP | `build/s100` |
| `s100p` | `nashm` · `.hbm` | DNN / UCP | `build/s100p` |
| `s600` | `nashp` · `.hbm` | DNN / UCP | `build/s600` |

<a id="dependencies"></a>
## 依赖

- CMake 3.16+、C++17、OpenCV 4.x、启动器所需的 Python 3.10+，以及 `pthread`、`rt` 和 `dl`。
- **X5** `RDK_EXPECT_X5` 对应 `/usr/include` 下的 `dnn/hb_sys.h` 和 `/usr/lib` 下的 `libdnn`。
- **S 系列** `RDK_EXPECT_UCP` 需要 `hb_ucp_sys.h`。头文件目录为 `/usr/include/hobot`、`/usr/include/hobot/dnn` 和 `/usr/hobot/include`，`libdnn` 与 `libhbucp` 位于 `/usr/hobot/lib`。

<a id="build"></a>
## 构建

在 X5 的 `samples/vision/yolo26_reid/runtime/cpp` 目录下载模型并构建。

```bash
bash ../../model/download.sh --target x5 --variant n
cmake -S . -B build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build build/x5 -j2
```

板端使用 `RDK_TARGET=auto` 时由 `resolve_target()` 识别板卡。交叉编译需指定目标和配套 sysroot。可用 `RDK_SDK_INCLUDES` 和 `RDK_SDK_LIB_DIR` 指向对应的一套 SDK。

<a id="run"></a>
## 运行

继续在本目录执行。默认命令写入 `embedding.json`，每次保存请使用新文件名。

```bash
bash run.sh
bash run.sh --target x5 --dry-run
bash run.sh --target x5 --variant n --output person.json
bash run.sh --target x5 --variant n --no-save
bash run.sh --target x5 --variant n --benchmark --pipeline-streams 2 \
  --warmup 20 --runs 200 --rounds 3 --json timing.json
```

`run.sh` 默认复用 `build/<target>/yolo26_reid`，加 `--build` 可先编译再运行。直接运行二进制时需传入 `--model-path FILE` 和 `--test-img FILE`，参数名与值用空格分开。启动器也接受 `--key=value`。

<a id="parameters"></a>
## 参数

下表列出启动器与原生程序合并后的默认值。单图用 `--output` 指定结果文件，测速用 `--benchmark` 和 `--json`。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 可选 auto、x5、s100、s100p 或 s600 |
| `--variant` | str | `n` | 选择 n、s、m、l、x，微调版加 `-market` 后缀 |
| `--model-path` | Path | `null` | 指定本地模型文件 |
| `--test-img` | Path | `samples/vision/yolo26_reid/test_data/person.jpg` | 输入 BGR 行人裁剪图 |
| `--output` | Path | `embedding.json` | 单图 JSON 输出路径，须以 `.json` 结尾 |
| `--list-models` | flag | `false` | 列出发布地址、摘要、大小与路径并退出 |
| `--dry-run` | flag | `false` | 仅解析并打印命令，不执行 |
| `--no-save` | flag | `false` | 将结果或测速 JSON 打印到标准输出 |
| `--build` | flag | `false` | 运行前配置并编译 |
| `--benchmark` | flag | `false` | 测量各阶段耗时与总吞吐 |
| `--json` | Path | `null` | 测速报告路径（默认输出到终端） |
| `--pipeline-streams` | int | `1` | 每轮独立推理路数（1 或 2） |
| `--warmup` | int | `20` | 每轮每路预热帧数（不小于 0） |
| `--runs` | int | `200` | 每轮每路计时帧数（不小于 1） |
| `--rounds` | int | `3` | 计时轮数（不小于 1） |
| `--opencv-threads` | int / all | `all` | OpenCV 线程数或 `all`（全部在线 CPU） |
| `--resize-type` | int | `0` | 直接拉伸至 448×448（仅模式 0） |
| `--runtime-source-sha256` | str | `null` | 调用方提供的 64 位十六进制摘要，原样写入测速 JSON |
| `--executable-sha256` | str | `null` | 调用方提供的 64 位十六进制摘要，原样写入测速 JSON |

<a id="interface-lifecycle"></a>
## 接口与生命周期

每路创建一个 [`yolo::Yolo26ReID`](inc/reid.hpp) 实例，串行调用。构造时加载模型并分配可复用的张量，析构时先释放张量再卸载模型。

```cpp
const std::string model_path =
    "../../model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin";
const auto image = cv::imread("../../test_data/person.jpg");
yolo::Yolo26ReID model(model_path);
const std::vector<double> embedding = model.predict(image);
```

| 阶段 | 处理过程 |
| --- | --- |
| `preprocess` | 将 `CV_8UC3` BGR 图拉伸到 448×448，返回持有 Y 和交错 UV 数据的 `Prepared`。 |
| `infer` | 上传 NV12，等待 BPU 完成，将输出字节和 `OutputPlan` 复制到 `RawResult`。 |
| `postprocess` | `normalized_embedding` 按字节步长读取 512 个值，反量化整数并返回 L2 归一化的 `std::vector<double>`。 |

`predict` 依次调用三个阶段。张量异常抛出 `std::invalid_argument`，SDK 调用失败抛出 `std::runtime_error`。

<a id="results-interpretation"></a>
## 结果说明

原生程序成功时退出码为 0，出错时为 2。单图模式打印含 512 个双精度数的 JSON 数组，最多保留 17 位有效数字。默认保存同一数组，`--no-save` 只打印。

测速模式将每轮和汇总统计打印到标准错误流，JSON 报告写入 `--json` 指定的文件或标准输出。

- `metrics_ms` 给出预处理、推理、后处理及端到端的均值、p50、p95、最小值与最大值，单位为毫秒。
- `throughput_fps` 为 `timed_frames × 1000 / aggregate_wall_ms`。计时从内存中的 BGR 图像开始，到输出归一化特征结束，不含文件读写。
- `model_sha256` 由程序读取模型计算，源码和可执行文件的可选摘要按传入值记录。各板卡数据见[参考结果](../../evaluator/README_cn.md#reference-results)。
