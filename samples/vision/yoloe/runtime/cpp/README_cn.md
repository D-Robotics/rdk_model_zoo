[English](README.md) | 简体中文

# YOLOE C++ Runtime

普通推理加 `--no-save` 可跳过结果文件。X5 本地 v8s/m/l 和 26 系列使用全范围 NV12，历史 11s/m/l 沿用 I420 转换。S 系列保持分离的 Y 和 UV 输入。


使用 `run.sh` 执行 E11/E26 无提示实例分割，或将 C++ 三阶段库嵌入应用。启动器精确选择模型，核验本机和文件身份，按显式要求构建原生程序，并保留日志、图片和掩码结果。真实 SDK 编译与板端推理按下文构建/运行说明执行。Python 入口见 [Python runtime](../python/README_cn.md)，注意其 X5 掩码协议不同。

新转换的 X5 制品通过 `--target x5 --variant 11s-native-20261102` 显式选择，保留完整十个 FLOAT32 输出头，并使用该制品专用的 full-range NV12 输入转换。精确身份见[模型说明](../../model/README_cn.md#converted-x5-11s-2026-11-02)。旧默认选项和历史实测保持不变；该制品尚无板端精度或性能测量。

<a id="overview"></a>
## C++ 推理

使用匹配的 X5 或 S 模型运行免提示 YOLOE 实例分割。程序解码候选目标、还原掩码，并写入预测结果与可视化文件。

<a id="directory"></a>
## 目录结构

```text
cpp/
├── tests/
├── inc/  # 模型与 CLI 头文件：detect.hpp、cli.hpp
├── src/  # 五文件运行时：detect.cpp、cli.cpp、main.cpp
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

S100 和 S100P 可直接使用目录内 YOLOE-26 免提示 HBM，启动器校验 SHA-256。示例为 `bash run.sh --target s100p --variant 26n --build`。X5 已发布 11s/m/l BIN 和 S100 已发布 11s/m/l 请使用 [Python 运行时](../python/README_cn.md)。本地转换模型仍需十个未量化 FLOAT32 NHWC 输出。

## 选择、构建与运行

下面命令从仓库根目录执行。启动器需要 Python 3.10+ 和 NumPy，本原生入口不需要 Python OpenCV；用 `PYTHON` 指定 `run.sh` 使用的解释器。脚本也支持从其他目录调用。用户传入的相对路径及默认输出位置相对于调用目录解析；子进程在仓库根目录运行。

以下命令可在主机执行，仅查看当前清单和准备命令，不下载、不构建、不检查板卡、不执行推理：

```bash
bash samples/vision/yoloe/runtime/cpp/run.sh --list-models
bash samples/vision/yoloe/runtime/cpp/run.sh --target x5 --variant 11s --dry-run
bash samples/vision/yoloe/runtime/cpp/run.sh --target s100p --variant 26n --dry-run
```

Dry-run 必须显式指定目标板卡，`executed`、`downloaded`、`runtime_metadata_verified` 始终为 false。S11 整型输出需先完成本地浮点转换。

在具备匹配 SDK 和 C++ 依赖的 X5 上，已发布的 11s/m/l BIN 无法通过本入口的
输出绑定，运行这些制品请使用 Python 运行时（`python3
samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s`）。
以下是使用本地 FLOAT32 NHWC 模型的步骤。
先执行转换流程并保留记录，使用转换记录中的预期摘要。将下面两个
占位符换为真实制品路径及其 64 位十六进制 SHA-256，并使用匹配的 target 与
variant：

```sh
bash samples/vision/yoloe/runtime/cpp/run.sh --target s100p --variant 26n \
  --model-path /path/to/converted-float.hbm \
  --local-float-sha256 REPLACE_WITH_EXPECTED_64_HEX_SHA256 \
  --build --output outputs/yoloe_cpp_s100p_26n_run1
```

传入转换后的模型及其 SHA-256，并选择匹配的 target 和 variant。模型的十个输出张量须满足 FLOAT32 NHWC 契约。S 浮点输出 HBM 按[转换流程](../../conversion/README_cn.md)准备；在匹配板卡上使用 `--build` 构建原生程序。

`--build` 配置 Release 构建，生成 `runtime/cpp/build/<target>/yoloe_demo`；不传则使用该位置的现有程序。自行构建时传 `--binary /absolute/path/yoloe_demo`，不能同时传 `--build`。在匹配的 SDK 环境中可显式配置依赖位置：

```sh
cmake -S samples/vision/yoloe/runtime/cpp -B /tmp/yoloe-board-cli \
  -DYOLOE_BUILD_CLI=ON -DCMAKE_BUILD_TYPE=Release \
  -DYOLOE_DNN_INCLUDE_DIR=/path/to/sdk/include \
  -DYOLOE_DNN_LIBRARY=/path/to/sdk/lib/libdnn.so
cmake --build /tmp/yoloe-board-cli --parallel 2
```

UCP 环境若无法发现匹配的 `libhbucp`，还需提供 `YOLOE_UCP_LIBRARY`；随后在选定的运行命令中使用 `--binary /tmp/yoloe-board-cli/yoloe_demo`。正常启动器在构建前核验身份和输入。缺少厂商依赖会显式失败；请安装匹配的厂商 SDK 头文件和库。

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

原生程序还要求显式提供 `--target`、`--variant`、`--model-path`、`--model-sha256`、`--test-img`、`--label-file`、`--output`，通常由启动器传入。原生 `--model-sha256` 是核验后的字节摘要，不是发布制品选择器。单独执行程序的 `--help` 可查看参数。未提供 CPU/BPU 核数或调度优先级参数，SDK 适配器使用默认调度契约。

## 输出及失败记录

```text
outputs/yoloe_cpp_x5_11s_run1/
  launch-report.json
  configure.stdout.log / configure.stderr.log   # only with --build
  build.stdout.log / build.stderr.log           # when configuration succeeds
  native.stdout.log / native.stderr.log
  result/
    report.json
    annotated.png
    masks/000000.png ...
```

`launch-report.json` 记录发布引用、本地/发布模型类别、预期及观察摘要、生效选项、可执行程序摘要、精确子进程 argv/cwd、UTC 时间、退出码及结果文件摘要。stdout/stderr 保留原始字节，包括非 UTF-8 输出。清单没有校验值时，`publisher_checksum_verified` 保持 false，字节身份由报告中的预期/观察摘要记录。自行转换模型所对应的发布 ID 仅命名架构参考。

原生 `report.json` 使用 `rdk-model-zoo/yoloe-native-run/v1` schema，包含 target/variant、模型/图片/词表摘要、图像形状、生效配置及对齐的实例。每个实例记录从 0 起的类别 ID、固定标签、分数、原图 `[x1,y1,x2,y2]` 框及 ROI 掩码路径/形状。PNG 存储值为 0/255，内存掩码为 0/1；零面积实例保留精确的空轴和 `mask: null`，不写空 PNG。`annotated.png` 是展示叠图，不是评估掩码。

X5 E11/v8 的 Python 和 C++ 均返回整图掩码（`mask_layout=full`）。在 160×160 上按浮点框裁剪 sigmoid 概率，双线性缩放至 640×640，去除填充后再双线性缩放至原图，严格以 `> 0.5` 判定前景。S E11/v8 和原生 E26 仍使用 ROI。X5 的 64 通道 DFL 模型保留十路 FLOAT32 输出，单路占 153.12 MiB。仅提供单路实测结果。两套输出约占 306.24 MiB，320 MiB CMA/ION 池仅余约 13.76 MiB 供模型与运行时缓冲使用。当前配置不支持双路。

运行成功后读取 `report.json` 和结果文件。构建、推理或结果检查失败时，输出目录保存已有日志和失败记录；创建目录前发生的错误打印到终端。重试时选择新输出路径。原生校验错误退出码为 2；启动器保留原生正退出码，信号终止映射为 2。

## 模块与模型契约

| 模块 | 职责 |
| --- | --- |
| `launcher.py`、`run.sh` | 发布制品选择、显式构建、进程日志和运行记录 |
| `src/main.cpp` | CLI 编排：预检门 → 输入 → 以 model/config/gate 构造 `YOLOE` → `predict` → 保存结果 |
| `src/cli.cpp`、`inc/cli.hpp` | 严格参数解析、图片/标签逐字节读取、全新输出目录策略及报告/掩码写入 |
| `src/detect.cpp`、`inc/detect.hpp` | 单一单元承载完整 YOLOE 模型：几何、NV12 准备、`bind_heads` 角色绑定、E11/E26 解码、掩码还原、板卡/模型/词表预检、`preprocess`/`infer`/`postprocess`/`predict` 阶段及板端 DNN 适配器（以 `YOLOE_HAS_SDK` 编译） |

浮点读取复用 Ultralytics 的共享词汇头 `inc/yolo.hpp`：`nhwc_float_plan` 要求未量化 FLOAT32、batch=1 的 NHWC、有效物理行/单元步长及足够的内存分配，`copy_float_output` 去除物理填充并拒绝非有限值。`bind_heads` 按唯一形状绑定十个逻辑输出角色；数据类型、步长和分配要求由这两个工具强制执行，模型家族与词表身份由下文的显式选择规则核验。

| 角色 | stride 8 / 16 / 32 对应形状 |
| --- | --- |
| 类别 logits | `[1,80,80,4585]` / `[1,40,40,4585]` / `[1,20,20,4585]` |
| E11 DFL 框 | 相同空间形状，64 通道 |
| E26 直接 LTRB 框 | 相同空间形状，4 通道 |
| 掩码系数 | 相同空间形状，32 通道 |
| Prototype | 单个 `[1,160,160,32]` 张量 |

调用者明确选择 E11（框通道 64）或 E26（框通道 4）；家族不符、缺失/重复角色、错误词表宽度及额外输出均拒绝。SDK 管理复用 Ultralytics 共享 DNN 后端（`inc/backend.hpp` + `src/backend.cpp`）提供的 `PackedModelOwner`、`Nv12Input`、`TaskOutputs` 及跨栈可移植的同步推理；YOLOE 语义角色在分配前校验。S100 和 S100P 的 26 系列发布版支持对称 SCALE 量化。SDK 适配层按物理步长读取 INT32 检测头及 INT8 原型，校验标量或逐通道尺度并还原为浮点数。

<a id="dependencies"></a>
## 依赖

准备 C++17 编译器、CMake 3.20+ 和 OpenCV C++ core/imgproc/imgcodecs 开发库。将 `OpenCV_DIR` 指向已安装的 OpenCV CMake 包目录。板端推理还需要目标板卡的 DNN SDK；使用 UCP 头文件时同时链接 `libhbucp`。

<a id="build"></a>
## 构建应用库

从仓库根目录构建可供应用链接的核心静态库：

```bash
cmake -S samples/vision/yoloe/runtime/cpp -B /tmp/yoloe-stage-core
cmake --build /tmp/yoloe-stage-core --parallel 4
```

产物为 `libyoloe_core.a`。通过 CMake `add_subdirectory` 加入本目录并链接 `yoloe_core`；头文件与 OpenCV 依赖会传递给应用。板端推理使用下文的 `YOLOE_BUILD_SDK=ON` 构建，或上方 `YOLOE_BUILD_CLI=ON` 可执行程序构建。

<a id="run"></a>
## 运行

按上方命令运行匹配的发布版或本地浮点模型。运行后读取输出目录中的报告、图片和掩码。

<a id="parameters"></a>
## 候选解码

`decode_e11` 接受相同语义排列，但框为 64 通道，复用 Ultralytics 数值稳定的 16-bin DFL 期望及 sigmoid。默认分数 0.25、分类 NMS IoU 0.7；分数范围为 `(0,1)`，NMS 为 `[0,1]`。每 anchor 保留一个类别，不套用 E26 候选上限。NMS 过程中系数随候选一起保留。

E11 边界：分数**大于等于**阈值时接受；同类框仅在 IoU **大于** NMS 阈值时抑制（Python NMS 还会抑制 IoU 恰好相等的情况，两种语言在该边界上可能不同）。原生结果按类别升序、分数降序排列；分数精确相等时优先较低的 scale/anchor 索引。解码前校验全部张量的精确长度和有限值，包括候选数学暂不使用的 prototype。

`decode_e26` 输入十个紧凑、有限值浮点向量，语义顺序为各 stride 的类别/框/系数，最后为 prototype。读取前检查每个向量的精确长度。默认分数阈值 0.25、最多 300 个候选、每 anchor 仅保留一个类别；合法阈值为 `(0,1)`，候选上限范围为 `1..8400`。

筛选采用静态 Top-K：候选按分数排序，精确平局依次优先较小的 scale、anchor、类别，多标签扩展按已选 anchor 排名和类别打破平局。原始阈值比较使用严格大于。框处于 640×640 模型画布，分数通过 sigmoid，掩码系数按实例对齐。本模块不执行 IoU NMS、几何恢复、掩码生成或反量化；框解码产生非有限值时拒绝，包括有限距离乘 stride 后溢出的情况。当前多标签扩展内存与已选 anchor 数乘 4585 成正比，大候选上限的开销明显高于默认值。

`prepare_bgr` 返回拥有独立存储的 640×640 BGR 像素和显式几何。E11 letterbox 截断缩放尺寸、填充 127，可选 stretch 使用最近邻；E26 letterbox 使用 ties-to-even 舍入、填充 114，拒绝 stretch。两种 letterbox 均使用线性插值，极窄图片的缩放尺寸至少为 1。框还原采用实际水平/垂直缩放比例，使用实际缩放尺寸还原坐标。

`restore_e26_masks` 组合 prototype logits 与系数并检查结果有限值，线性插值到 640×640，按零阈值二值化并在模型坐标裁剪，去除记录的填充，再用最近邻恢复原图尺寸，最后复制裁剪且向零取整后的 ROI。返回独立的浮点框及取值 0/1 的 `CV_8UC1` 掩码，保留空/退化实例位置。反向或非有限框、非法几何、错误 prototype 长度、非有限系数/prototype、数值溢出均失败。不执行 sigmoid、NMS、形态学或反量化。

`restore_e11_masks` 实现 S11 ROI 协议：将模型框裁至实际图片内容，按 prototype 尺度向零取整边界，组合原始 prototype 值与系数，以严格大于 0.5 二值化，对二值裁剪区执行 Lanczos4 缩放，可选 5×5 矩形开运算（库默认 `do_morph=false`）。Python 和 C++ 均将非零像素归一为 1，输出严格二值 `uint8 {0, 1}`（`CV_8UC1`）。退化 ROI 的宽或高可为零。X5 DFL 在概率图上裁剪并还原全图掩码，E26 则插值 logits 后返回 ROI 掩码。

<a id="interface-lifecycle"></a>
## 接口与生命周期

`YOLOE` 独占一个 `std::unique_ptr<Runner>`。构造时验证配置和后端协议，构造失败也会释放传入后端。原生构造函数 `YOLOE(SdkModel, Config, SdkPreflight)` 自行创建并持有板端适配器；注入推理执行器的构造函数供自定义后端与测试使用。后端必须返回十个独立拥有存储的紧凑语义 FLOAT32 向量，并在推理前完成硬件/制品身份与 SDK 元数据校验；基类接口本身不承担这些校验。`SdkRunner` 实现下述低层 SDK 边界。

`preprocess` 返回独立紧凑 Y 平面（409600 字节）、交错 UV 平面（204800 字节）和实际几何；`infer` 恰好调用推理执行器一次，返回独立原始输出并携带对应几何；`postprocess` 返回框/分数/类别/掩码对齐的 `Instance`。不同 task 的 prepared/raw 批次不能串用，即便协议相同也会拒绝；不用自行缓存上一张图的几何。原始输出跨后续调用仍有效，结果掩码不借用 SDK 缓冲。每个推理线程分别创建一个模型实例。

下面的函数展示嵌入 API 的用法；应用提供匹配的后端：

```cpp
#include "detect.hpp"
yoloe::Result process_image(yoloe::Config config,
                            std::unique_ptr<yoloe::Runner> backend,
                            const cv::Mat& image) {
    yoloe::YOLOE task(config, std::move(backend));
    auto prepared = task.preprocess(image);
    auto raw = task.infer(prepared);
    return task.postprocess(raw);
    // task.predict(image) composes the same three operations.
}
```

配置默认 E11、score 0.25、NMS 未设置（E11 解析为 0.7）、形态学关闭、letterbox、max_det 300、single_label true。E11 拒绝仅属于 E26 的参数覆盖；E26 拒绝显式 NMS、形态学或 stretch。仅在后端匹配时设置 `config.protocol = yoloe::Protocol::E26`。这些是库默认值；demo CLI 在参数缺省时应用自身的默认值。

解码/几何函数提供纯接口，不管理 SDK 资源。`bind_heads` 返回输出索引，不保留引用。`decode_e11` 和 `decode_e26` 仅在调用期间借用十个输入向量，返回拥有独立框、分数和系数的检测结果；返回后调用方可释放输入张量。内部指针视图不逃逸。OpenCV 结果矩阵拥有引用计数管理的独立存储，不与调用方图片/prototype 别名；需要像素时应保留返回对象。参数非法时抛出 `std::invalid_argument`，内存分配失败可能向外传播。不加载模型、不隐式选择硬件，也不保存跨调用的图片几何状态。

## SDK 后端库

`SdkRunner(SdkModel, SdkPreflight)` 持有一个模型及其输入输出分配。
`SdkModel` 包含 `path`、`target`、`variant`；允许 X5 E11s/m/l、S100
E11s/E26n/s/m/l/x、S100P E26n/s/m/l/x，且必须与编译使用的 SDK 栈一致。
它检查非空模型文件、唯一具名模型、目标对应的 640×640 NV12 输入，以及十个
经 SDK 适配层还原的有限 FLOAT32 NHWC 输出角色。物理输出顺序可以不同，返回向量始终遵循
上面的语义顺序，不暴露 SDK 缓冲区。析构顺序为输出、输入、模型；构造失败也会
释放已获取资源。推理直接上传 Y/UV、清理输入 cache、提交/等待/释放任务，随后
使输出 cache 可读并复制输出；不做解码或绘图。

**预检回调必填，没有默认值。** 应用提供 `void(const SdkModel&)`，核验实际
板卡、选定的发布制品或自编译浮点 SHA-256，以及词表/转换来源。回调先于任何
SDK 调用执行，抛异常即停止构造。内置 `make_preflight(expected_model_sha256, label_path)` 已提供本机身份和字节核验；
启动器先选择发布制品或本地浮点文件，再将核验后的摘要传给可执行程序。

调用 `make_preflight(expected_model_sha256, label_path)`，传入已准备模型的 64 位 SHA-256 和固定顺序的 PF 词表。它检查本机板卡、模型文件和摘要，以及词表。`SdkRunner` 检查目标、变体、SDK 栈和张量协议。本地转换时需先按转换指南准备兼容的浮点输出 HBM，并保存转换记录。

第二个完整 API 示例展示带预检的原生路径；task 自行构造并持有板端适配器：

```cpp
#include "detect.hpp"
yoloe::Result process_sdk_image(const cv::Mat& image, yoloe::SdkModel model,
                                const std::string& expected_model_sha256,
                                const std::string& label_path) {
    yoloe::Config config;
    config.protocol = model.variant.rfind("26", 0) == 0 ? yoloe::Protocol::E26
                                                        : yoloe::Protocol::E11;
    yoloe::YOLOE task(model, config,
                      yoloe::make_preflight(expected_model_sha256, label_path));
    return task.predict(image);
}
```

在安装了匹配板端 SDK 的环境中构建后端库：

```sh
cmake -S samples/vision/yoloe/runtime/cpp -B /tmp/yoloe-board-lib \
  -DYOLOE_BUILD_SDK=ON
cmake --build /tmp/yoloe-board-lib --parallel 4
```

产物为 `libyoloe_core.a` 和 `libyoloe_sdk.a`，不含可执行程序。通过 CMake
`add_subdirectory` 集成时将应用链接到 `yoloe_sdk`。自动查找失败时，将
`YOLOE_DNN_INCLUDE_DIR` 指向包含 `dnn/hb_dnn.h` 的目录，
`YOLOE_DNN_LIBRARY` 指向匹配的 DNN 库；UCP 头还要求 `YOLOE_UCP_LIBRARY`。
同时暴露 hbSys/UCP 头会拒绝构建。使用厂商 SDK 头文件；仍需 OpenCV
开发文件，缺省主机构建保持 `YOLOE_BUILD_SDK=OFF`。

<a id="results-interpretation"></a>
## 部署与结果使用

使用所选板卡 SDK 和 OpenCV 构建原生入口，按[转换指南](../../conversion/README_cn.md)准备浮点输出模型，再以匹配的 profile 和固定 4585 类词表运行启动器。

每次运行保留运行记录：`result/report.json`（schema `rdk-model-zoo/yoloe-native-run/v1`）列出对齐实例——从 0 起的类别 ID、固定标签、分数、原图 `[x1,y1,x2,y2]` 框及掩码路径；`launch-report.json` 记录所选发布引用、预期/观察摘要、精确 argv/cwd 和退出码。`annotated.png` 是展示叠图；后续处理请使用存储的掩码和报告字段。

PNG 存储值为 0/255，内存掩码为 0/1。数据集级精度来自[评估器](../../evaluator/README_cn.md)流程。

### 本地转换验证

可通过 Python 入口指定 `--target`、`--variant`、`--model-path` 和 `--local-float-sha256` 验证四板的 v8s/m/l、11s/m/l、26n/s/m/l/x 免提示模型。需要十个浮点输出头。原生 C++ 命令行使用 `--local-float` 与 `--model-sha256`。未收录的组合没有发布资产 ID，不能据此视为已支持。实际执行仍校验板卡、文件摘要与张量。

### 板端吞吐量

在 Linux 板端直接运行原生程序。保持模型、词表、输入图和校验参数一致，每次指定新的输出目录。先加 `--pipeline-streams 1 --runtime-source-sha256 HEX64`，再改为 2 流。HEX64 填写编译用源码清单的 SHA-256 小写值。程序通过 `/proc/self/exe` 计算自身摘要。

测速模式输出 `benchmark.json`，关闭渲染。各流独占 SDK 上下文，每轮预热 20 帧，计时 200 帧，共三轮。吞吐量按所有流共用的实际时间计算。单帧延迟包含 BGR 预处理、同步推理和掩码恢复，排除文件读写及可视化。所有 PF 报告包含 `score_threshold`、`resize_type` 和 `max_det`。E11/v8 在 NMS 后最多保留 300 个框，报告包含 `nms_threshold`。E26 省略该字段。

E26 的 benchmark.json 记录实际配置的 `max_det`。进行 COCO 限框测速时，单路和双路都使用 `--score-thres 0.001 --max-det 100`，全量精度评测另行记录。

### X5 本地 INT16 分类头

仅对本地 YOLOE-11/v8 PF 的 s、m、l 规格启用。转换时在原有命令上加
`--target x5 --local-graph --x5-int16-cls --compile`，并用
`--validation-images` 指定独立的验证集。本次 11l、v8s、v8m、v8l 各用 32 张校准图，
11s、11m 各用 64 张。配方使用 O1 和两个编译任务。11l、v8s、v8l
使用自动校准，其余规格使用 max 校准（分位数 0.99999）。编译后用 `hb_model_modifier` 仅移除
`cls_8`、`cls_16`、`cls_32` 的反量化节点，使用生成的
`*_cls_int16.bin` 及其 SHA-256，勿混用中间文件的摘要。

Python 使用 `--local-float-sha256`，C++ 使用 `--local-float --model-sha256`
传入本地模型摘要。仅当三个分类头均为对称、单尺度 INT16 且其余七个头为
FP32 时，才启用此混合输出路径。输入使用全范围 NV12。运行时按真实步长读取
有效通道，在 CPU 上恢复浮点 logits。编译成功后仍需验证板端元数据、双路内存和
完整数据集精度。此选项不会注册发布模型。
