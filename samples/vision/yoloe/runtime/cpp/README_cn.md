[English](README.md) | 简体中文

# YOLOE C++ Runtime

<a id="overview"></a>
## C++ 推理

用 `run.sh` 运行单图检测和实例分割，或将 `Detector` 集成到应用。启动器选择模型、核验板卡与文件并保存日志及掩码。只需目标数量时加 `--no-save`。

<a id="directory"></a>
## 目录结构

```text
cpp/
├── tests/  # 主机单元测试
├── inc/  # 模型与 CLI 头文件：detect.hpp、cli.hpp
├── src/
│   ├── main.cpp  # 单图推理入口
│   ├── cli.cpp  # 参数、渲染与多流测速
│   ├── detect.cpp  # 模型阶段与输出解码
│   ├── backend.cpp  # 板端内存管理与同步推理
│   ├── backend.hpp  # 私有 SDK 接口
│   ├── tensor_ops.hpp  # NV12、DFL 与张量步长
│   └── benchmark.hpp  # 多流同步、统计与报告
├── CMakeLists.txt  # 构建配置
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── launcher.py  # Python 脚本
└── run.sh  # 运行示例
```

<a id="supported-boards"></a>
## 支持的板卡

| 目标 | 变体 / 默认值 | 模型前提 | 支持 |
| --- | --- | --- | --- |
| X5 | v8s/m/l, 11s/m/l, 26n/s/m/l/x；默认 11s | 自行转换、满足 NHWC 输出契约的浮点输出模型，显式提供 SHA-256 | 支持 |
| S100 | v8s/m/l, 11s/m/l, 26n/s/m/l/x；默认 11s | 26 系列发布版或自行转换的浮点输出 HBM，显式提供 SHA-256 | 支持 |
| S100P | v8s/m/l, 11s/m/l, 26n/s/m/l/x；默认 26n | 26 系列发布版或自行转换的浮点输出 HBM，显式提供 SHA-256 | 支持 |
| S600 | v8s/m/l, 11s/m/l, 26n/s/m/l/x；显式指定变体 | 本地浮点 HBM 与 SHA-256 | 本地验证 |

- S100 和 S100P 可选 YOLOE-26 PF 发布版 HBM，启动器校验清单 SHA-256。
- X5 和 S100 原版 11s/m/l 的运行方法见 [Python 指南](../python/README_cn.md)。
- 本地模型使用十个 FLOAT32 NHWC 输出头，X5 还可按下文使用 INT16 分类头。

[X5 十路 FLOAT32 模型](../../model/README_cn.md#converted-x5-11s-2026-11-02)需指定 `--target x5 --variant 11s-native-20261102`。

该版本及 X5 本地 v8s/m/l、E26 使用全范围 NV12。原始 11s/m/l 采用 I420 转换。

<a id="dependencies"></a>
## 依赖

准备 C++17 编译器、CMake 3.16+ 和 OpenCV C++ core/imgproc/imgcodecs 开发库。将 `OpenCV_DIR` 指向已安装的 OpenCV CMake 包目录。

板端推理还需要目标板卡的 DNN SDK；使用 UCP 头文件时同时链接 `libhbucp`。

<a id="build"></a>
## 选择、构建与运行

下列命令从仓库根目录执行。启动器需要 Python 3.10+ 和 NumPy，无需 Python OpenCV。可用 `PYTHON` 指定 `run.sh` 的解释器。

从其他目录调用时，用户相对路径和默认输出位置以调用目录为准。子进程在仓库根目录运行。

以下命令可在主机执行，仅查看当前清单和准备命令，不下载、不构建、不检查板卡、不执行推理：

```bash
bash samples/vision/yoloe/runtime/cpp/run.sh --list-models
bash samples/vision/yoloe/runtime/cpp/run.sh --target x5 --variant 11s --dry-run
bash samples/vision/yoloe/runtime/cpp/run.sh --target s100p --variant 26n --dry-run
```

使用 `--dry-run` 时请显式指定目标板卡，预览所选文件路径和原生程序参数。S11 整型输出需先完成本地浮点转换。

- 原版 X5 示例使用 `python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s`。
- 本地 S 模型请按[转换流程](../../conversion/README_cn.md)准备。将下例中的占位符换成 FLOAT32 NHWC 模型路径和对应的 64 位十六进制 SHA-256。

```sh
bash samples/vision/yoloe/runtime/cpp/run.sh --target s100p --variant 26n \
  --model-path /path/to/converted-float.hbm \
  --local-float-sha256 REPLACE_WITH_EXPECTED_64_HEX_SHA256 \
  --build --output outputs/yoloe_cpp_s100p_26n_run1
```

- `--build` 先校验输入，再在目标板卡上以 Release 模式构建 `runtime/cpp/build/<target>/yoloe_demo`。省略时复用现有程序。
- 单独构建时，用 `--binary /absolute/path/yoloe_demo` 替换 `--build`。以下命令可显式指定 SDK 路径。

手动构建 SDK 库或 CLI 时，按板卡将 `RDK_TARGET` 设为 `x5`、`s100`、`s100p` 或 `s600`。启动器会自动传入所选板卡。

```sh
cmake -S samples/vision/yoloe/runtime/cpp -B /tmp/yoloe-board-cli \
  -DRDK_TARGET=s100p -DYOLOE_BUILD_CLI=ON -DCMAKE_BUILD_TYPE=Release \
  -DYOLOE_DNN_INCLUDE_DIR=/path/to/sdk/include \
  -DYOLOE_DNN_LIBRARY=/path/to/sdk/lib/libdnn.so
cmake --build /tmp/yoloe-board-cli --parallel 2
```

若 CMake 找不到 `libhbucp`，请用 `YOLOE_UCP_LIBRARY` 指定匹配的 UCP 库。运行时使用 `--binary /tmp/yoloe-board-cli/yoloe_demo`。

## 构建应用库

从仓库根目录构建可供应用链接的核心静态库：

```bash
cmake -S samples/vision/yoloe/runtime/cpp -B /tmp/yoloe-stage-core
cmake --build /tmp/yoloe-stage-core --parallel 4
```

产物为 `libyoloe_core.a`。通过 CMake `add_subdirectory` 加入本目录并链接 `yoloe_core`；头文件与 OpenCV 依赖会传递给应用。

板端推理使用下文的 `YOLOE_BUILD_SDK=ON` 构建，或上方 `YOLOE_BUILD_CLI=ON` 可执行程序构建。

<a id="run"></a>
## 运行

在 S100P [准备发布模型](../../model/README_cn.md)后构建并运行。

若已进入 `samples/vision/yoloe/runtime/cpp`，可执行 `bash run.sh --target s100p --variant 26n --build`。

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target s100p --variant 26n
bash samples/vision/yoloe/runtime/cpp/run.sh --target s100p --variant 26n --build
```

<a id="parameters"></a>
## 启动器参数

| 参数 | 默认值 / 作用 |
| --- | --- |
| `--target` | `auto`；执行时识别本机，dry-run 必须显式指定 |
| `--variant`、`--asset-id` | 默认变体见上表；asset ID 是当前清单的精确引用，冲突选择拒绝 |
| `--model-path` | 选定模型的标准路径，可覆盖为现有文件 |
| `--local-float-sha256` | 自行转换浮点模型的摘要，必须同时提供 `--model-path` |
| `--test-img` | 示例的 `test_data/office_desk.jpg`，按 BGR 解码 |
| `--no-save` | 普通推理跳过输出目录、图片、日志与报告 |
| `--label-file` | 示例的 `test_data/classes.names`；固定顺序的 4585 类，要求摘要一致 |
| `--output` | `outputs/yoloe_cpp`；必须为新目录，不覆盖已有运行 |
| `--build`、`--binary` | 显式构建或指定已构建程序，互斥 |
| `--score-thres` | 0.25，严格位于 0 与 1 之间 |
| `--nms-thres` | 仅 E11，默认 0.7，范围 [0,1]；E26 即使显式传默认值也拒绝 |
| `--resize-type` | 1 = letterbox；E11 还支持 0 = stretch；E26 只能为 1 |
| `--max-det` | 仅 E26 调整，默认 300，范围 1..8400；E11 只接受不变的默认值 |
| `--multi-label` | 仅 E26；默认每个选中 anchor 只保留一个类别 |
| `--no-morph` | 关闭 S E11 CLI 默认的 5×5 开运算；X5 E11/E26 原本就不开启 |
| `--no-contour` | 不画轮廓，不改变检测和掩码 |
| `--list-models`、`--dry-run` | 只读检查模式，互斥 |

启动器会自动填写原生程序参数。直接运行时使用 `--key value` 格式，单独传 `--help` 可查看帮助。

- 必填 `--target`、`--variant`、`--model-path`、`--model-sha256`、`--test-img` 和 `--label-file`。保存结果时另传 `--output`。
- `--model-sha256` 对应已核验的模型文件。SDK 使用默认核数和调度优先级。

## 模块与模型契约

| 模块 | 职责 |
| --- | --- |
| `launcher.py`、`run.sh` | 发布制品选择、显式构建、进程日志和运行记录 |
| `src/main.cpp` | CLI 编排：预检 → 输入 → 以 model/config/gate 构造 `Detector` → `predict` → 保存结果 |
| `src/cli.cpp`、`inc/cli.hpp` | 严格参数解析、图片/标签逐字节读取、全新输出目录策略及报告/掩码写入 |
| `src/detect.cpp`、`inc/detect.hpp` | 单一单元承载完整 YOLOE 模型：几何、NV12 准备、`bind_heads` 角色绑定、E11/E26 解码、掩码还原、板卡/模型/词表预检、`preprocess`/`infer`/`postprocess`/`predict` 阶段及板端 DNN 适配器（以 `YOLOE_HAS_SDK` 编译） |

`src/tensor_ops.hpp` 在解码前检查张量布局和缓冲区容量。

- `nhwc_float_plan` 检查未量化的 batch=1 FLOAT32 NHWC、行和单元步长及缓冲容量。
- `copy_float_output` 去除物理填充并拒绝非有限值。
- `bind_heads` 按唯一形状绑定十个输出。

| 角色 | stride 8 / 16 / 32 对应形状 |
| --- | --- |
| 类别 logits | `[1,80,80,4585]` / `[1,40,40,4585]` / `[1,20,20,4585]` |
| E11 DFL 框 | 相同空间形状，64 通道 |
| E26 直接 LTRB 框 | 相同空间形状，4 通道 |
| 掩码系数 | 相同空间形状，32 通道 |
| Prototype | 单个 `[1,160,160,32]` 张量 |

选择 E11（64 个框通道）或 E26（4 个）。分配内存前会检查模型家族、词表宽度和十个唯一输出，缺失、重复或多余输出均会报错。

私有 DNN 后端（`src/backend.hpp` 和 `src/backend.cpp`）提供 `PackedModelOwner`、`Nv12Input`、`BasicTaskOutputs` 及同步推理。

S100/S100P 的 E26 发布版采用对称 SCALE INT32 检测头与 INT8 原型。适配器按物理步长读取并应用标量或逐通道尺度。

## 候选解码

两个解码器都先校验十个紧凑浮点向量的长度与有限性。每个步长依次提供分类、框和系数，最后提供原型。分数经 sigmoid 转换，系数随候选框一起保留。

| 规则 | `decode_e11`（E11/v8） | `decode_e26` |
| --- | --- | --- |
| 框回归 | 四组数值稳定的 16-bin DFL 期望 | 四个直接 LTRB 距离 |
| 分数阈值 `(0,1)` | 默认 ≥ 0.25 | 默认 > 0.25 |
| 筛选 | 每个 anchor 取一类，类别内 NMS 后最多 300 个 | 全局 Top-K，默认 300，范围 `1..8400`，无 NMS |
| 同分顺序 | 同类内按原始尺度和 anchor 顺序 | 尺度、anchor、类别升序，多标签按已选排名和类别排序 |

E11 仅抑制 IoU 大于阈值的同类框，默认 0.7，范围 `[0,1]`。结果按类别升序、分数降序排列，超过上限时按全局分数截取。

E26 多标签模式的内存开销与已选 anchor 数 × 4585 成正比。解码拒绝非有限框，包括乘步长时产生的溢出。

### 坐标和掩码还原

`prepare_bgr` 返回独立存储的 640×640 BGR 画布及几何信息。线性等比缩放后各边至少为 1 像素。还原框时使用实际横纵比例。

- E11 截断尺寸，填充 127。拉伸模式使用最近邻。
- E26 仅支持等比缩放，遇到半整数时取最近偶数，填充 114。

每个实例的 32 个系数与共享原型做线性组合。几何无效、框边界反向、原型长度错误、数值非有限或溢出时会报错。

- **X5 DFL** 的 `restore_e11_masks` 在 160×160 网格按浮点边界裁剪 sigmoid 概率。双线性缩放至 640×640，去填充后再双线性缩放到原图，按 `> 0.5` 生成整图掩码（`mask_layout=full`）。
- **S11** 将框裁至有效内容，在原型尺度截断边界。原始投影值按 `> 0.5` 二值化，Lanczos4 缩放后可做 5×5 矩形开运算（库默认 `do_morph=false`），再将非零像素归一为 1。
- **E26** 的 `restore_e26_masks` 将 logits 插值到 640×640，按零阈值二值化并在模型框内裁剪。去除填充后，用最近邻采样还原到原图整数截断的 ROI。

掩码独立持有 `CV_8UC1` 数据（`uint8 {0, 1}`）。ROI 的宽或高可为零。

<a id="interface-lifecycle"></a>
## 接口与生命周期

`yoloe::YOLOE` 是 `yoloe::Detector` 的别名。`Detector` 独占 `std::unique_ptr<Runner>`。`Detector(SdkModel, Config, SdkPreflight)` 构造板端适配器。测试或自定义后端可注入匹配的执行器。

构造时检查配置与协议，失败会释放后端。具体后端负责核验硬件、模型和 SDK 元数据，按语义顺序返回十个独立的紧凑 FLOAT32 向量。

1. `preprocess` 返回独立的 Y 平面（409600 字节）、交错 UV 平面（204800 字节）和原图几何信息。
2. `infer` 只调用一次执行器，返回独立输出及本次几何信息。
3. `postprocess` 将框、分数、类别与掩码对齐到各个 `Instance`。

每个线程使用一个模型。即使协议相同，也要用原模型处理各自的输入和原始输出。后续调用不会覆盖已返回的原始输出和掩码。

下例由应用提供匹配的后端。

```cpp
#include "detect.hpp"
yoloe::Result process_image(yoloe::Config config,
                            std::unique_ptr<yoloe::Runner> backend,
                            const cv::Mat& image) {
    yoloe::Detector task(config, std::move(backend));
    auto prepared = task.preprocess(image);
    auto raw = task.infer(prepared);
    return task.postprocess(raw);
    // task.predict(image) composes the same three operations.
}
```

库默认使用 E11、分数 0.25、NMS 未设置（E11 取 0.7）、关闭形态学、等比缩放、`max_det` 300、`single_label` 为 true。

E11 不能覆盖 E26 专用参数。仅当后端匹配时设置 `config.protocol = yoloe::Protocol::E26`，并省略 NMS、形态学与拉伸。

- `bind_heads` 返回索引。`decode_e11` 和 `decode_e26` 仅在调用时借用十个向量，返回独立的框、分数和系数。返回后可释放输入张量。
- 使用像素期间请保留 OpenCV 结果矩阵。其引用计数管理的存储独立于输入图片、原型及 SDK。
- 几何和解码函数不持有模型或上次图片的状态。参数无效抛出 `std::invalid_argument`，内存分配异常向外传播。

## SDK 后端库

`SdkRunner(SdkModel, SdkPreflight)` 持有一个模型及缓冲区。在 `SdkModel` 中填写 `path`、`target`、`variant`，自编译文件另设 `local_float`。

- 必须提供 `void(const SdkModel&)` 预检回调。回调抛出异常时，在调用 SDK 之前停止构造。
- `make_preflight(expected_model_sha256, label_path)` 核验板卡、文件、64 位 SHA-256 和固定的 4585 类词表。本地 HBM 请保留转换记录。
- 适配器核对 SDK、唯一具名模型、640×640 NV12 输入及十路 NHWC 输出。物理输出可乱序。
- 推理上传 Y/UV、清理输入缓存，提交、等待并释放任务。随后使输出缓存失效，按语义顺序复制有限 FLOAT32 值。
- 析构时依次释放输出、输入和模型。构造失败也会释放已获取的资源。

以下示例由模型创建并持有 SDK 适配器。

```cpp
#include "detect.hpp"
yoloe::Result process_sdk_image(const cv::Mat& image, yoloe::SdkModel model,
                                const std::string& expected_model_sha256,
                                const std::string& label_path) {
    yoloe::Config config;
    config.protocol = model.variant.rfind("26", 0) == 0 ? yoloe::Protocol::E26
                                                        : yoloe::Protocol::E11;
    yoloe::Detector task(model, config,
                      yoloe::make_preflight(expected_model_sha256, label_path));
    return task.predict(image);
}
```

在安装了匹配板端 SDK 的环境中构建后端库：

```sh
cmake -S samples/vision/yoloe/runtime/cpp -B /tmp/yoloe-board-lib \
  -DRDK_TARGET=s100p -DYOLOE_BUILD_SDK=ON
cmake --build /tmp/yoloe-board-lib --parallel 4
```

库构建生成 `libyoloe_core.a` 和 `libyoloe_sdk.a`。通过 CMake `add_subdirectory` 集成后链接 `yoloe_sdk`。主机默认 `YOLOE_BUILD_SDK=OFF`。

- `YOLOE_DNN_INCLUDE_DIR` 指向包含 `dnn/hb_dnn.h` 的目录，`YOLOE_DNN_LIBRARY` 指向匹配的 DNN 库。
- 使用厂商提供的 hbSys 或 UCP 头文件，不能混用。UCP 另需 `YOLOE_UCP_LIBRARY`。两者均需 OpenCV 开发文件。

### 本地模型

四款板卡均可使用 v8s/m/l、11s/m/l 和 26n/s/m/l/x 的本地模型，默认要求十路 FLOAT32 NHWC 输出。

- Python 和启动器传入 `--target`、`--variant`、`--model-path`、`--local-float-sha256`。
- C++ 原生程序传入 `--local-float` 和 `--model-sha256`。清单外模型同样检查板卡、文件摘要与张量。

### X5 本地 INT16 分类头

YOLOE-11/v8 的 s、m、l 混合精度模型见[转换配方](../../conversion/README_cn.md#x5-int16)。使用基础变体名和 `*_cls_int16.bin` 的 SHA-256。

此模式需要三个对称单尺度 SCALE INT16 分类头和七个 FP32 输出头。输入采用全范围 NV12，CPU 按物理步长读取有效通道并恢复浮点 logits。

<a id="results-interpretation"></a>
## 输出及失败记录

```text
outputs/yoloe_cpp/    # 默认目录，指定 --output outputs/yoloe_cpp_x5_11s_run1/ 可更改
  launch-report.json
  configure.stdout.log / configure.stderr.log   # only with --build
  build.stdout.log / build.stderr.log           # when configuration succeeds
  native.stdout.log / native.stderr.log
  result/
    report.json
    annotated.png
    masks/000000.png ...
```

- `launch-report.json` 包含发布引用、模型类型、预期与实际摘要、配置、程序与输出哈希、argv/cwd、UTC 时间和退出码。日志保留 stdout/stderr 的原始字节，包括非 UTF-8 数据。
- 清单未提供校验值时，记录的摘要仅用于标识本地文件。本地模型的发布 ID 只表示参考架构。
- `result/report.json` 使用 `rdk-model-zoo/yoloe-native-run/v1`，记录板卡、变体、模型/图片/词表摘要、图像尺寸、配置与实例。
- 每个实例包含从 0 开始的类别 ID、标签、分数、原图 `[x1,y1,x2,y2]` 框、掩码路径及尺寸。
- PNG 掩码存储 0/255，内存中为 0/1。零面积 ROI 保留空轴，记录 `mask: null`，不写 PNG。`annotated.png` 用于预览，下游处理请读取掩码。

失败时查看日志，目录尚未创建时查看终端。重试请使用新路径。原生校验失败或信号终止返回 2，启动器保留原生程序的正退出码。

### 板端吞吐量

在 Linux 板端直接运行原生程序，保持输入及校验参数一致，每次使用新输出目录。双流运行前请查看 [X5 内存限制](../../evaluator/README_cn.md#reference-results)。

1. 加 `--pipeline-streams 1`，按 `yoloe_demo --help` 中 “Benchmark only” 一行的配套选项传入构建源码清单的 SHA-256 小写值。程序通过 `/proc/self/exe` 计算自身摘要。
2. 内存充足时改为 2 流。E26 的 COCO 限框测速两次均加 `--score-thres 0.001 --max-det 100`。
3. 查看 `benchmark.json`。每流独占 SDK 上下文，三轮各预热 20 帧、计时 200 帧。吞吐量按各流共用的实际时间计算。

延迟包含 BGR 预处理、同步推理和掩码还原，不含文件读写与渲染。报告记录 `score_threshold`、`resize_type` 和 `max_det`。

仅 E11/v8 记录 `nms_threshold`，NMS 后保留至多 300 个框。全量数据集精度请单独用[评估器](../../evaluator/README_cn.md)测量。
