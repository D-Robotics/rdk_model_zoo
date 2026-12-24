[English](README.md) | 简体中文

# YOLO26 ReID · C++17

<a id="overview"></a>
## C++ 推理

把 512 维、L2 归一化的特征保存为 JSON，或从内存 BGR 像素出发测量单路、双路独立流水线。输入裁剪图直接拉伸到 448×448，仅接受 `--resize-type 0`。`--no-save` 禁止所有文件写入。benchmark JSON 描述的是特征提取，不含检测阈值。

<a id="directory"></a>
## 目录结构

`inc/` 提供 `reid.hpp`、`cli.hpp` 和 `backend.hpp`；`src/` 实现推理阶段、命令行、SDK 后端与主入口；`run.sh` 调用 `launcher.py`。

<a id="supported-boards"></a>
## 支持的板卡与验证

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | bayese · .bin |
| s100 | nash-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashp · .hbm |

全部 40 个目标板/变体组合均已实现。下载脚本从公网 OSS 获取模型，并校验字节数和 SHA-256。执行前需在 `model/<target>/` 准备匹配的制品。

<a id="dependencies"></a>
## 依赖

需要 CMake 3.16+、C++17、OpenCV 4.x，X5 使用 libdnn，S 使用 libdnn 和 hbucp，另需 pthread、rt 与 dl。主机 SDK 桩测试还使用 OpenCV 与 Python 3。

<a id="build"></a>
## 模型准备与构建

本机构建时 `RDK_TARGET=auto` 调用 Python 的 `resolve_target()`。X5 定义 `RDK_EXPECT_X5`，需要 `dnn/hb_sys.h`。S100、S100P 和 S600 定义 `RDK_EXPECT_UCP`，需要 `hb_ucp_sys.h`。若两套头文件同时可见、均不可见或与目标不符，编译会报错。交叉编译需显式指定目标与匹配的 sysroot。

在本目录执行。第一条命令准备模型。

```bash
bash ../../model/download.sh --target x5 --variant n
cmake -S . -B build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build build/x5 -j2
```

可执行文件输出到 `build/x5/yolo26_reid`。其他目标板使用 `build/s100`、`build/s100p` 或 `build/s600`。

<a id="run"></a>
## 运行或只查看解析结果

```bash
bash run.sh --target x5 --dry-run
bash run.sh --target x5 --variant n --output embedding.json
bash run.sh --target x5 --variant n --no-save
bash run.sh --target x5 --variant n --benchmark --pipeline-streams 2 --warmup 20 --runs 200 --rounds 3 --json timing.json
```

`--build` 显式编译后运行；默认复用已构建的程序。`--dry-run` 只打印解析出的命令，不加载 SDK。单图模式下 `--output` 必须以 `.json` 结尾，且不能与 `--benchmark` 同时使用；测速输出路径使用 `--json`。原生解析器会拒绝重复参数、缺失取值、非法摘要、非 `0` 的 `--resize-type` 以及超出范围的测速参数。

<a id="parameters"></a>
## 参数

默认值列给出 launcher 与原生解析器默认值共同作用后的有效值；launcher 未指定原生参数时原样交给可执行文件使用其默认值。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--target` | `auto` | 目标板：auto、x5、s100、s100p 或 s600 |
| `--variant` | `n` | 模型变体，包含 5 个 `-market` 名称 |
| `--model-path` | `null` | 本地制品路径覆盖 |
| `--test-img` | `samples/vision/yolo26_reid/test_data/person.jpg` | 输入 BGR 行人裁剪图 |
| `--output` | `embedding.json` | 单图 JSON 输出路径，须以 `.json` 结尾 |
| `--list-models` | `false` | 列出发布地址、摘要、大小与路径并退出 |
| `--dry-run` | `false` | 仅解析并打印命令，不执行 |
| `--no-save` | `false` | 禁止写文件；测速 JSON 输出到标准输出 |
| `--build` | `false` | 运行前配置并编译 |
| `--benchmark` | `false` | 执行计时流水线而非单图推理 |
| `--json` | `null` | 测速 JSON 路径；省略或配合 `--no-save` 时输出到标准输出 |
| `--pipeline-streams` | `1` | 每轮独立流水线数：1 或 2 |
| `--warmup` | `20` | 每轮每路预热帧数（不小于 0） |
| `--runs` | `200` | 每轮每路计时帧数（不小于 1） |
| `--rounds` | `3` | 计时轮数（不小于 1） |
| `--opencv-threads` | `all` | OpenCV 线程数或 `all`（全部在线 CPU） |
| `--resize-type` | `0` | 缩放模式；仅接受 0（448×448 直接拉伸） |
| `--runtime-source-sha256` | `null` | 调用方提供的 64 位十六进制摘要，原样写入测速 JSON |
| `--executable-sha256` | `null` | 调用方提供的 64 位十六进制摘要，原样写入测速 JSON |

默认选择 `auto`、`n` 与 `test_data/person.jpg`。测速默认单流，每轮预热 20 帧，每流计时 200 帧，共 3 轮。`--no-save` 使单图只输出到终端、测速 JSON 输出到标准输出且不写文件。可选摘要参数要求 64 位十六进制字符并原样记录，二进制程序不会据此重新校验摘要。

<a id="interface-lifecycle"></a>
## 接口、阶段与资源生命周期

每个 `yolo::Yolo26ReID` 实例独占打包模型、输入张量与输出张量；析构时先释放自有张量再卸载模型。实例为同步调用，不可跨线程共享；每路并发应使用独立实例。`preprocess(const cv::Mat &)` 要求 `CV_8UC3`，直接拉伸到 448×448，转换 BGR 为 NV12，返回包含自有 Y 平面与交织 UV 平面的 `Prepared`。`infer(const Prepared &)` 上传平面、同步提交一帧任务、复制原始输出字节，返回带 `OutputPlan`（支持 `F32`、`I8`、`U8`、`I16`、`I32`，包含字节步长、所需跨度与 `SCALE` 系数）的 `RawResult`。`postprocess(const RawResult &)` 与 `normalized_embedding(...)` 校验 512 维跨度、对整数反量化并以双精度归一化，返回归调用方所有的 `std::vector<double>` 单位向量。`predict(const cv::Mat &)` 串接三个阶段。`yolo::parse` 与 `yolo::execute` 位于 `cli.hpp`，`Nv12Input`、`PackedModelOwner`、`OutputTensorOwner` 与 `InputPlan` 位于 `backend.hpp`。描述符非法时抛出 `std::invalid_argument`，SDK 或运行时失败时抛出 `std::runtime_error`，命令行捕获异常并返回退出码 2。

<a id="results-interpretation"></a>
## 输出与验证边界

单图模式向标准输出打印 512 个双精度浮点数的 JSON 数组（17 位有效数字，双精度 L2 归一化）；未设置 `--no-save` 时把同一数组写入 `embedding.json` 或 `--output` 指定路径。退出码 0 表示成功；参数、SDK、写盘以及测速运行或测速 JSON 写盘失败均以退出码 2 结束。`--no-save` 不写任何文件；输出路径已存在时以退出码 2 失败。输出是用于余弦相似度或平方欧氏距离比对的单位特征，不含检测框或置信度分数。

测速模式下标准错误输出每轮及汇总的阶段统计。JSON（写入 `--json FILE`，未给路径或设置 `--no-save` 时输出到标准输出）记录 `model_sha256`、`schema_version: 1`、`model`、`image`、`implementation: "native_cpp_yolo26_reid"`、`output_kind: "embedding"`、`timing_scope: "in_memory_bgr_to_embedding"`、`pipeline_streams`、`runtime_submission_threads`、CPU/OpenCV 线程信息、可选调用方摘要、`resize_type: 0`、预热/计时/轮数、`timed_frames`、`aggregate_wall_ms`、`outputs_per_frame: 512`、各阶段 `metrics_ms` 统计（preprocess、runtime、postprocess、end_to_end 的 mean、p50、p95、min、max）以及 `throughput_fps`。其中不含检测分数、置信度或 NMS 阈值字段。计时范围为内存 BGR 到归一化特征，不含图像解码与文件读写。

全部 40/40 个目标板/变体组合均已在真机上使用原生可执行文件完成验证：百图 Python/C++ 一致性检查通过，最小余弦相似度不低于 0.9999999999999994。实测 1 / 2 路端到端总吞吐（内存 BGR 到归一化特征）范围如下：

| 目标板 | C++ E2E FPS（单路） | C++ E2E FPS（双路） |
|---|---:|---:|
| X5 | 25.00–156.00 | 26.65–252.66 |
| S100 | 187.22–651.25 | 243.56–994.01 |
| S100P | 253.33–824.22 | 337.77–1269.32 |
| S600 | 327.28–897.05 | 638.48–1528.73 |

全部 40 个组合的板端精度、一致性与运行时吞吐记录在样例[预期结果](../../README_cn.md#expected-results)。
