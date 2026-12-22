[English](README.md) | 简体中文

# YOLO26 SemSeg · C++17

<a id="overview"></a>
## C++ 推理

保存 ID 图或测量单流、双流性能。

<a id="directory"></a>
## 目录结构

inc/ 提供 semseg.hpp、cli.hpp 和 backend.hpp，src/ 实现阶段、命令行、SDK 与主入口，run.sh 调用 launcher.py。

<a id="supported-boards"></a>
## 支持的板卡与验证

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | manual | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | manual | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | manual | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | manual | nashp · .hbm |

<a id="dependencies"></a>
## 依赖

依赖 CMake 3.16+、C++17、OpenCV 4.x，X5 使用 libdnn，S 使用 libdnn 和 hbucp。

<a id="build"></a>
## 模型准备与构建

本机构建时 `RDK_TARGET=auto` 调用 Python 的 `resolve_target()`。X5 定义 `RDK_EXPECT_X5`，需要 `dnn/hb_sys.h`。S100、S100P 和 S600 定义 `RDK_EXPECT_UCP`，需要 `hb_ucp_sys.h`。若两套头文件同时可见、均不可见或与目标不符，编译会报错。

在本目录执行。交叉编译需显式指定目标与匹配的 sysroot。

```bash
bash ../../model/download.sh --target x5
cmake -S . -B build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build build/x5 -j2
```

<a id="run"></a>
## 运行或只查看解析结果

```bash
bash run.sh --target x5 --dry-run
bash run.sh --target x5 --build --output canvas.png
bash run.sh --target x5 --benchmark --pipeline-streams 2 --warmup 20 --runs 200 --rounds 3 --json timing.json
```

<a id="parameters"></a>
## 参数

`--build` 显式编译。默认复用已构建的程序。原生程序参数按 `--key value` 传入，`--opencv-threads all` 默认使用全部在线 CPU，也可指定正整数。

`--target auto|x5|s100|s100p|s600` · `--variant n|s|m|l|x` · `--model-path PATH` · `--test-img PATH` · `--list-models` · `--dry-run` · `--no-save`

默认选择 auto、n 与 test_data/bus.jpg。主机检查时显式选择目标板。 --output 默认 canvas.png。测速默认单流，每轮预热 20 次，每流 200 帧，共 3 轮。--no-save 仅向终端输出测速 JSON。

测速可传入 64 位十六进制的 `--runtime-source-sha256` 和 `--executable-sha256`。报告原样记录调用方提供的摘要。

<a id="interface-lifecycle"></a>
## API、阶段与资源生命周期

每个 Yolo26SemSeg 实例独占 SDK 张量，析构时释放。preprocess 输入 CV_8UC3，infer 返回自含字节、步长与量化参数的结果，postprocess 输出 CV_8U。predict 串联各阶段。

<a id="results-interpretation"></a>
## 输出与验证边界

640×640 PNG 中 ID 为 0–149。JSON 记录各阶段毫秒数及总帧数除以实际耗时得到的 FPS，不含图像读写。
