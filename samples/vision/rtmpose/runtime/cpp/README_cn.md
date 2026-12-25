[English](README.md) | 简体中文

# RTMPose C++ 接口

<a id="overview"></a>
## 概述

基于 DNN 或 UCP 的 C++17 自顶向下姿态推理。

<a id="directory"></a>
## 目录

`inc/pose.hpp` 定义接口，`src/pose.cpp` 管理 SDK，`inc/cli.hpp` 与 `src/cli.cpp` 处理参数和输出。`run.sh` 启动 `src/main.cpp` 对应的程序。

<a id="supported-boards"></a>
## 板卡与制品

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="dependencies"></a>
## 依赖

使用 CMake ≥3.16、GCC 11+、OpenCV 4 开发包（`core`、`imgproc`、`imgcodecs`）。X5 需要 `dnn/hb_dnn.h` 和 libdnn 1.24.5，S 需要 `hobot/dnn/hb_dnn.h`、`hobot/hb_ucp.h`、libdnn 与 libhbucp 3.13.6。

<a id="build"></a>
## 构建

在板端仓库根执行。S 系列同步替换构建路径、`RDK_TARGET` 与 `RTMPOSE_BIN` 中的 `x5`。配置时必须显式指定平台，仅 X5 定义 `RTMPOSE_X5`。

```bash
export D="$HOME/rtmpose-work"
cmake -S samples/vision/rtmpose/runtime/cpp -B "$D/cpp-x5" -DRDK_TARGET=x5 -DSDK_INCLUDE=/usr/include -DSDK_LIB=/usr/hobot/lib
cmake --build "$D/cpp-x5" -j2
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
```

<a id="run"></a>
## 运行

在仓库根执行。S100/S100P/S600 可直接通过 [model/download.sh](../../model/README_cn.md) 下载已校验 HBM（如 `$D/models/rtmpose_body_17_s100.hbm`）；X5 按[转换指南](../../conversion/README_cn.md)本地编译并放到下列路径。无参数会报缺少文件。仅传必填参数时自动识别板卡并使用整图。

```bash
export D="$HOME/rtmpose-work"
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/cpp/run.sh --image datasets/coco/assets/bus.jpg --model-path "$MODEL" --no-save
bash samples/vision/rtmpose/runtime/cpp/run.sh --target x5 --dry-run --bbox '[[48,390,245,905],[221,400,345,860]]'
```

```bash
export D="$HOME/rtmpose-work"
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/cpp/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

<a id="parameters"></a>
## 参数

选项和值用空格分隔。`--list-models` 列出当前构建目标。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 自动识别或指定 x5、s100、s100p、s600 |
| `--variant` | str | `body-17` | body-17、hand-21、wholebody-133 |
| `--model-path` | path | `null` | 推理必填，编译模型文件 |
| `--image` | path | `null` | 推理必填，原图路径 |
| `--bbox` | str | `null` | 默认整图，可填 xyxy 逗号串、二维 JSON 数组或 .json 文件 |
| `--score-thres` | float | `0.3` | 仅绘制达到阈值的点，阈值范围 [0,1] |
| `--output-dir` | path | `outputs` | pose.png 输出目录 |
| `--no-save` | flag | `false` | 仅打印 |
| `--list-models` | flag | `false` | 列出当前构建目标支持的配置档 |
| `--dry-run` | flag | `false` | 只检查参数 |

<a id="interface-lifecycle"></a>
## 接口与生命周期

每个同步工作线程以明确目标构造 `pose::RTMPose(path,target,variant)`。`predict(bgr,box)` 串联各阶段，`Prepared`、`Heads`（K×2W 和 K×2H）、`Result` 在模型析构后仍拥有数据。RAII 释放任务、缓冲区和模型。

每个 uint8 HWC BGR 区域绕中心扩展 1.25 倍，保持模型宽高比，双线性采样、越界补黑。`preprocess` 返回独立 NV12 数据与逆仿射信息。X5 按 Y 后接 UV 打包，S 分为 Y [1,H,W,1] 和 UV [1,H/2,W/2,2]。`infer` 按名称核验双头，按 SCALE 反量化有符号 16/32 位整数，返回独立 float32 logits。X5 允许尾部额外单维。`postprocess` 取首个最大值索引，除以 2 后用 float64 逆变换，最终转 float32，不做 softmax。

<a id="results-interpretation"></a>
## 结果

退出码 0 表示成功，按框顺序打印 JSON，每框一个 `K × 3` 数组。三列分别为原图未裁剪的 x、y 像素和两轴峰值的较小值。分数可能为负或超过 1。阈值只影响 `pose.png` 中的黄色标记。绘制时取最近整数，半整数取偶数。错误返回非零。
