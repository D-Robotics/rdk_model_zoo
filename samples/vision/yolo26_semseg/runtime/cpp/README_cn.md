[English](README.md) | 简体中文

# YOLO26 SemSeg · C++17

<a id="overview"></a>
## C++ 推理

保存 ID 图或测量单流、双流性能。

<a id="directory"></a>
## 目录结构

```text
cpp/
├── inc/                    # 公开接口 semseg.hpp 和 cli.hpp
├── src/                    # 程序入口、命令行、推理阶段与 SDK 私有实现
├── CMakeLists.txt          # 选择板端 SDK 并构建程序
├── launcher.py             # 选择模型并启动原生程序
└── run.sh                  # 将参数转交给 launcher.py
```

<a id="supported-boards"></a>
## 支持的板卡

| 板卡 | 目标架构 | 变体 | 运行时 | 制品格式 |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | Python / C++ | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | Python / C++ | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | Python / C++ | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | Python / C++ | nashp · .hbm |

<a id="dependencies"></a>
## 依赖

依赖 CMake 3.16+、C++17、OpenCV 4.x，X5 使用 libdnn，S 使用 libdnn 和 hbucp。

<a id="build"></a>
## 模型准备与构建

本机构建时，`RDK_TARGET=auto` 调用 Python 的 `resolve_target()`。请在编译器搜索路径中仅保留目标板对应的 SDK。

- X5 定义 `RDK_EXPECT_X5`，需要 `dnn/hb_sys.h`。
- S100、S100P 和 S600 定义 `RDK_EXPECT_UCP`，需要 `hb_ucp_sys.h`。

在本目录[下载模型](../../model/README_cn.md)并构建程序。交叉编译时请显式指定目标和匹配的 sysroot。

```bash
bash ../../model/download.sh --target x5
cmake -S . -B build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build build/x5 -j2
```

<a id="run"></a>
## 运行与测速

在本目录执行。`bash run.sh` 默认使用当前板卡的 `n` 模型，将类别图写入 `canvas.png`。下列示例依次预览命令、构建并运行单图推理、测量双流吞吐量。

```bash
bash run.sh --target x5 --dry-run
bash run.sh --target x5 --build --output canvas.png
bash run.sh --target x5 --benchmark --pipeline-streams 2 --warmup 20 --runs 200 --rounds 3 --json timing.json
```

<a id="parameters"></a>
## 参数

`run.sh` 默认复用已构建的程序，`--build` 会先编译再运行。原生程序使用 `--key value` 格式。

- `--target` 可选 `auto`（默认）、`x5`、`s100`、`s100p`、`s600`。在主机上用 `--dry-run` 预览命令时请指定板卡。
- `--variant` 可选 `n`（默认）、`s`、`m`、`l`、`x`。用 `--list-models` 查看发布清单，或用 `--model-path` 指定本地模型。
- `--test-img` 默认为 `test_data/bus.jpg`。单图模式下 `--output` 默认为 `canvas.png`。请使用新文件名。
- `--opencv-threads` 默认为 `all`（所有在线 CPU），也可指定正整数。

`--benchmark` 默认使用单流（`--pipeline-streams 1`），可设为 2。每轮每流预热 20 帧（`--warmup`），计时 200 帧（`--runs`），共 3 轮（`--rounds`）。

`--json` 指定新报告路径，默认打印到终端。`--no-save` 关闭文件写入，测速时仍向终端输出 JSON。

<a id="interface-lifecycle"></a>
## API、阶段与资源生命周期

每个 `Yolo26SemSeg` 实例独占 SDK 张量，析构时释放。每路使用独立实例。`predict` 依次调用以下三个阶段。

- `preprocess` 接收 `CV_8UC3` BGR 图像，生成 Y 和交错 UV 平面。
- `infer` 返回独立的输出字节副本、步长和量化参数。
- `postprocess` 返回保留填充区的 640×640 `CV_8U` 类别图。可用 `RawResult::transform` 在原图和画布之间转换坐标。

<a id="results-interpretation"></a>
## 结果解读

单图模式输出 640×640 单通道 PNG，像素值为类别 ID 0–149，含填充区。可直接与 Python 的 `canvas.png` 比较。

测速报告中的 `metrics_ms` 记录各阶段耗时（毫秒）。`throughput_fps` 是所有流的总帧数除以实际计时秒数，排除图像文件读写。

[评测参考结果](../../evaluator/README_cn.md#reference-results)列出了各板卡的单路与双路帧率及 Python 与 C++ 类别图对比结果。
