[English](README.md) | 简体中文

# RTMPose C++ 接口

<a id="overview"></a>
## 概述

通过 C++17 接口 `pose::RTMPose` 调用 X5 DNN 或 S 系列 UCP。每次推理返回一只手或一个人的关键点。

<a id="directory"></a>
## 目录结构

- `inc/pose.hpp` 和 `src/pose.cpp` 定义模型接口并管理 SDK 资源。
- `inc/cli.hpp` 和 `src/cli.cpp` 处理参数和输出。
- `CMakeLists.txt` 以 `src/main.cpp` 为入口构建程序，`run.sh` 负责启动。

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

- **构建工具**　CMake ≥ 3.16、GCC 11+ 和 OpenCV 4 开发包（`core`、`imgproc`、`imgcodecs`）
- **X5**　`dnn/hb_dnn.h`、`dnn/hb_sys.h` 和 libdnn 1.24.5
- **S 系列**　`hobot/dnn/hb_dnn.h`、`hobot/hb_ucp.h`、libdnn 和 libhbucp 3.13.6

<a id="build"></a>
## 构建

在板端仓库根目录显式设置 `RDK_TARGET`。S 系列需同步替换构建目录和 `RTMPOSE_BIN` 中的 `x5`。仅 X5 定义 `RTMPOSE_X5`。

```bash
export D="$HOME/rtmpose-work"
cmake -S samples/vision/rtmpose/runtime/cpp -B "$D/cpp-x5" -DRDK_TARGET=x5 -DSDK_INCLUDE=/usr/include -DSDK_LIB=/usr/hobot/lib
cmake --build "$D/cpp-x5" -j2
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
```

<a id="run"></a>
## 运行

在仓库根目录运行，推理时必填 `--model-path` 和 `--image`。默认自动识别板卡，以整张图片为一个目标框。

- **X5**　[编译 BIN](../../conversion/README_cn.md) 并复制到下方路径。
- **S 系列**　[下载 HBM](../../model/README_cn.md) 并替换板卡和模型路径，例如 `s100` 和 `$D/models/rtmpose_body_17_s100.hbm`。两段命令中的 `RTMPOSE_BIN` 也需同步替换。

### 检查两个目标框（不推理）

```bash
bash samples/vision/rtmpose/runtime/cpp/run.sh --target x5 --dry-run --bbox '[[48,390,245,905],[221,400,345,860]]'
```

### 整图推理并打印结果

```bash
export D="$HOME/rtmpose-work"
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/cpp/run.sh --image datasets/coco/assets/bus.jpg --model-path "$MODEL" --no-save
```

### 绘制单人关键点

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
| `--list-models` | flag | `false` | 列出当前构建目标支持的变体 |
| `--dry-run` | flag | `false` | 只检查参数 |

<a id="interface-lifecycle"></a>
## 接口与生命周期

每个工作线程用明确的板卡型号构造一个 `pose::RTMPose(path,target,variant)`。串行调用 `predict(bgr,box)`，也可逐步调用以下接口。

RAII 自动释放任务、缓冲区和模型。`Prepared`、`Heads` 和 `Result` 各自持有数据，模型析构后仍可使用。

1. **`preprocess`** 按模型宽高比调整目标框，绕中心扩展 1.25 倍。对 uint8 HWC BGR 图像做双线性采样，越界补黑，返回 NV12 数据和逆仿射参数。
   - **NV12 布局**　X5 将 Y 和 UV 顺序打包。S 系列分别输入 Y `(1,H,W,1)` 和 UV `(1,H/2,W/2,2)`。
2. **`infer`** 上传输入平面，对 int16/int32 输出做 SCALE 反量化。X5 输出末尾可能多一维 1。`Heads` 保存 `K × 2W` 和 `K × 2H` 两个 float32 矩阵。
3. **`postprocess`** 取各轴首个最大值的索引并除以 2。用 float64 将坐标映射回原图，返回 float32 三元组，分数不做 softmax。

<a id="results-interpretation"></a>
## 结果

推理成功时退出码为 0，终端按输入框顺序打印 JSON，每框一个 `K × 3` 数组。出错时返回非零退出码。

- **`x`、`y`** 为原图像素坐标，保留超出图像边界的值。
- **`score`** 为两轴原始峰值中的较小值，可能为负或大于 1。
- **`pose.png`** 用黄色标出达到 `--score-thres` 的点。绘制时取最近整数，半整数取偶数。阈值不影响 JSON 输出。

程序将 `model_sha256` 写入标准错误流，标准输出只包含预测结果。
