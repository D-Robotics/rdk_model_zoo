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

在冻结提交 `b3b4d222` 上，全部 20/20 组均重新完成了 Python/C++ 百图逐像素对照、Runtime 和 C++ 端到端的单路与双路测速。每组差异像素均为 0。

- **9/20 组 ADE20K 全量精度**（S100、S100P、S600 × `m/l/x`）由冻结版本的评测器重新实测，覆盖全部 2,000 张验证图。
- **11/20 组 ADE20K 全量精度**（X5 × `n/s/m/l/x`，以及 S100、S100P、S600 × `n/s`）复用历史实板结果。每份历史制品的 SHA-256 与当前入选制品完全一致。历史评测与 `b3b4d222` 口径等价，使用同一批 2,000 张验证图、相同的 584,497,884 个有效像素、150×150 混淆矩阵和解码流程（letterbox、双线性上采样、argmax）。冻结版本对这 11 组逐一做了百图复核，Python/C++ 差异像素均为 0。

Runtime 为 1/2 提交线程的三轮 FPS 中位数。C++ 为 1/2 路从内存 BGR 到类别图的总 FPS，不含文件读写。CPU 和 BPU 均使用 performance 模式。温度范围涵盖各轮前后所有热区的采样值。

| YOLO26 | 平台 | Runtime FPS (1 / 2) | C++ FPS (1 / 2) | CPU / BPU (MHz) | 温度 (°C) |
|---|---|---|---|---|---|
| n | X5 | 108.81 / 172.72 | 14.18 / 27.35 | 1500 / 996 | 50.72–55.60 |
| n | S100 | 864.93 / 1131.16 | 63.52 / 73.76 | 1500 / 1000 | 50.24–54.83 |
| n | S100P | 1081.20 / 1452.93 | 82.76 / 96.83 | 2000 / 1500 | 47.67–55.02 |
| n | S600 | 1564.66 / 2475.00 | 134.72 / 235.87 | 2100 / 1500 | 42.84–48.91 |
| s | X5 | 63.24 / 80.40 | 15.78 / 27.52 | 1500 / 996 | 50.86–55.16 |
| s | S100 | 515.41 / 603.15 | 59.36 / 68.82 | 1500 / 1000 | 49.50–55.02 |
| s | S100P | 699.10 / 831.43 | 78.27 / 91.17 | 2000 / 1500 | 47.67–55.75 |
| s | S600 | 993.98 / 1304.68 | 127.54 / 226.65 | 2100 / 1500 | 43.22–50.58 |
| m | X5 | 31.33 / 35.05 | 12.72 / 24.37 | 1500 / 996 | 52.62–58.34 |
| m | S100 | 233.41 / 250.20 | 51.82 / 64.64 | 1500 / 1000 | 49.69–56.49 |
| m | S100P | 318.25 / 344.94 | 67.70 / 85.44 | 2000 / 1500 | 46.94–55.94 |
| m | S600 | 461.02 / 519.24 | 111.34 / 211.72 | 2100 / 1500 | 42.28–52.99 |
| l | X5 | 23.78 / 25.96 | 11.23 / 21.66 | 1500 / 996 | 55.45–60.19 |
| l | S100 | 186.74 / 198.03 | 49.61 / 65.49 | 1500 / 1000 | 51.16–58.52 |
| l | S100P | 258.18 / 275.71 | 66.02 / 84.30 | 2000 / 1500 | 46.94–55.94 |
| l | S600 | 373.44 / 411.14 | 105.32 / 202.22 | 2100 / 1500 | 42.10–52.99 |
| x | X5 | 11.64 / 12.13 | 6.88 / 12.20 | 1500 / 996 | 56.87–62.39 |
| x | S100 | 97.07 / 100.41 | 39.63 / 71.38 | 1500 / 1000 | 50.24–58.50 |
| x | S100P | 136.40 / 141.39 | 53.50 / 92.47 | 2000 / 1500 | 46.94–58.69 |
| x | S600 | 183.02 / 191.59 | 81.72 / 159.31 | 2100 / 1500 | 42.66–54.66 |
