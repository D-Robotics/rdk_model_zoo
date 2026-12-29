[English](README.md) | 简体中文

# SDDF C++ 推理

<a id="overview"></a>
## 概述

C++ 检测器调用 X5 DNN SDK，在 BGR 图像中定位伪装目标。命令行可保存检测框与类别，也可测量单路或双路推理速度。

<a id="directory"></a>
## 目录结构

- [inc/detect.hpp](inc/detect.hpp) 与 [src/detect.cpp](src/detect.cpp) 定义和实现检测器。
- [inc/cli.hpp](inc/cli.hpp) 与 [src/cli.cpp](src/cli.cpp) 处理参数、文件读写与测速。
- [run.sh](run.sh) 启动 `build/sddf`，程序入口为 [src/main.cpp](src/main.cpp)。

<a id="supported-boards"></a>
## 适用板卡

RDK X5 · RDK OS ≥ 3.5.0 · DNN 1.24.5 · [SDDF-S/M/L](../../model/README_cn.md) · INT8 + INT16

<a id="dependencies"></a>
## 依赖

使用板载 `libdnn` 与 `dnn/hb_dnn.h`，准备 C++17 编译器和 CMake ≥ 3.16。安装 OpenCV、cJSON 以及下载脚本所需的 PyYAML。

```bash
sudo apt install g++ cmake pkg-config libopencv-dev libcjson-dev python3-yaml
```

<a id="build"></a>
## 构建

在 X5 的仓库根目录构建。CMake 配置时需显式指定 `-DTARGET_PLATFORM=x5`。

```bash
S=samples/vision/sddf
cmake -S "$S/runtime/cpp" -B "$S/runtime/cpp/build" -DTARGET_PLATFORM=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$S/runtime/cpp/build" -j4
```

<a id="run"></a>
## 运行

在仓库根目录下载 S 模型并运行内置样图。最后一条命令中的 `owl.jpg` 请换成自己的图片路径。

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant s
bash samples/vision/sddf/runtime/cpp/run.sh
bash samples/vision/sddf/runtime/cpp/run.sh --target x5 --variant s --image owl.jpg --show-score --output out
```

<a id="parameters"></a>
## 参数

选项名与参数值用空格分隔，例如 `--variant s`。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `x5` | RDK X5 |
| `--variant` | str | `s` | 模型尺寸（`s`、`m`、`l`） |
| `--model` | path | — | 优先加载指定的本地 BIN |
| `--image` | path | `test_data/owl.jpg` | 输入图像 |
| `--threshold` | float | `0.001` | 阈值取 (0, 1)，保留高于阈值的 sigmoid 分数 |
| `--show-score` | flag | `false` | 在图中显示分数百分比 |
| `--output` | path | `sddf-results` | 结果目录 |
| `--list-models` | flag | `false` | 列出模型文件和校验值后退出 |
| `--dry-run` | flag | `false` | 仅解码图像并打包 NV12 |
| `--streams` | int | `1` | 测速并发路数（1 或 2） |
| `--frames` | int | `0` | 0 为单图模式，测速总帧数至少等于路数 |
| `--warmup` | int | `8` | 每路预热帧数（≥ 1），不计入耗时 |

<a id="interface-lifecycle"></a>
## 接口与资源生命周期

每路创建一个 `sddf::SDDFDetector(path, threshold)`，串行调用 `predict(image)`。构造时加载 BIN 并分配缓冲区，析构时释放资源。

1. `preprocess` 将 `CV_8UC3` BGR 图像等比缩放并填充至 640 × 640，返回全范围 NV12 字节及缩放、填充参数。
2. `infer` 将六个 float32 张量复制到 `RawOutputs`。三个步幅（8、16、32）各有 87 通道 NCHW 类别输出和 64 通道 NHWC 距离输出。
3. `postprocess` 解码 DFL 距离，还原原图坐标，按类别执行 NMS（IoU 0.7）。最多返回 300 个检测结果，框类型为 `cv::Rect2d`（左上角 x、y、宽、高）。

<a id="results-interpretation"></a>
## 结果解释

单图推理成功后退出码为 0，在 `--output` 目录生成两个文件。

- `detections.json` 保存每个保留框的类别 ID（`cls`，0–86）、类别名 `label`、原始 sigmoid 分数 `score` 和原图像素坐标 `xyxy`。
- `result.jpg` 额外执行跨类别 NMS（IoU 0.5），最多绘制 20 个框。用 `--show-score` 显示百分比，或用 `--threshold 0.01` 过滤低分框。

当 `--frames` 大于 0 时，程序写入 `timings.json` 和 `frames.csv`。详见[测速命令](../../evaluator/README_cn.md#command)。
