[English](README.md) | 简体中文

# SDDF C++ 推理

<a id="overview"></a>
## 概述

在 X5 上直接调用 DNN SDK。下方命令均从仓库根目录执行。

<a id="directory"></a>
## 目录结构

`inc/detect.hpp` 定义接口，`src/detect.cpp` 处理图像与模型。`src/cli.cpp` 负责参数、结果和测速，入口是 `src/main.cpp`。

<a id="supported-boards"></a>
## 适用板卡

RDK X5 · RDK OS 3.5.0 · SDDF-S/M/L · INT8 + INT16

<a id="dependencies"></a>
## 依赖

使用板载 `libdnn` 和 `dnn/hb_dnn.h`，另需 g++、CMake、pkg-config、libopencv-dev 和 libcjson-dev。

<a id="build"></a>
## 构建

```bash
S=samples/vision/sddf
cmake -S "$S/runtime/cpp" -B "$S/runtime/cpp/build" -DTARGET_PLATFORM=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$S/runtime/cpp/build" -j4
```

<a id="run"></a>
## 运行

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant s
bash samples/vision/sddf/runtime/cpp/run.sh --target x5 --variant s
```

<a id="parameters"></a>
## 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--target` | x5 | X5 |
| `--variant` | s | s、m、l |
| `--model` | — | 指定本地 BIN |
| `--image` | owl.jpg | 输入图像 |
| `--threshold` | 0.001 | 原始分数阈值 |
| `--show-score` | false | 在图上显示原始分数的百分比 |
| `--output` | sddf-results | 结果目录 |
| `--list-models` | — | 列出制品 |
| `--dry-run` | — | 仅预处理 |
| `--streams` | 1 | 测速并发 1 或 2 |
| `--frames` | 0 | 测速总帧数，0 表示单图推理 |
| `--warmup` | 8 | 每路预热帧数 |

<a id="interface-lifecycle"></a>
## 接口与资源生命周期

每路复用一个 `SDDFDetector`，析构时释放句柄与缓存。`predict` 依次执行 `preprocess`、`infer`、`postprocess`。BGR 图像等比缩放并填充至 640 × 640，转成全范围 NV12。三个尺度的输出经 DFL 解码与分类别 NMS 后得到原图坐标。

<a id="results-interpretation"></a>
## 结果解释

`detections.json` 保存全部保留框的零基类别、名称、分数与 xyxy 坐标。`result.jpg` 对重叠框执行跨类别 NMS（IoU 0.5），最多绘制 20 个目标。测速生成 `timings.json` 和 `frames.csv`。[评测步骤](../../evaluator/README_cn.md)
