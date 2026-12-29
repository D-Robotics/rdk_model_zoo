[English](README.md) | 简体中文

# YOLOv5 原生 C++ 运行时

- `src/main.cpp` 构造模型并调用 `predict`。`inc/cli.hpp` 和 `src/cli.cpp` 负责参数解析、张量导出和渲染。
- `inc/detect.hpp` 和 `src/detect.cpp` 定义检测模型。张量校验、解码和 S 系列反量化无需 SDK。编译宏选择 X5 HB-DNN 或 S UCP 后端。
- `src/segment.cpp` 通过私有的 `src/backend.hpp` 和 `src/backend.cpp` 执行分割推理。`src/segment_cli.cpp` 输出掩码，基准测试使用 `src/benchmark.hpp`。
- `launcher.py` 通过 `samples.vision.yolov5.runtime.python.cli` 解析发布清单。原生程序从 SDK 元数据读取张量布局。

<a id="overview"></a>
## C++ 推理

通过 X5 HB-DNN 或 S UCP 适配器运行 YOLOv5 检测。程序准备 NV12 输入、解码三个检测头并保存标注图片。

<a id="directory"></a>
## 目录结构

```text
cpp/
├── inc/  # detect.hpp、segment.hpp（模型）、cli.hpp（CLI）
├── src/  # main.cpp、cli.cpp、detect.cpp、segment.cpp、segment_cli.cpp
│         # backend.hpp, backend.cpp, benchmark.hpp
├── CMakeLists.txt  # 显式目标构建
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── launcher.py  # Python 脚本
└── run.sh  # 运行示例
```

<a id="supported-boards"></a>
## 支持板卡

| 板卡 | 制品 | SDK 与输入 |
| --- | --- | --- |
| X5 | 已发布的 640×640 `.bin` 变体 | X5 DNN SDK，紧凑 NV12 |
| S100 | `x-672` `.hbm` | S100 UCP/DNN SDK，拆分 NV12 |
| S600 | `x-672` `.hbm` | S600 UCP/DNN SDK，拆分 NV12 |

上表列出检测制品。[实例分割](#segment-v7) 还支持 S100P，使用 640×640 分离 NV12 输入的 HBM 和 S100P UCP/DNN SDK。在对应板卡上运行启动器，精度与性能测量见[评估指南](../../evaluator/README_cn.md)。

每个后端只为一个目标编译，生成的二进制会拒绝与其编译身份不一致的
`--target`（见[接口与资源生命周期](#interface-lifecycle)），因为 S600 与其余
S 目标的 alignment 宏不同。

<a id="dependencies"></a>
## 依赖

- CMake ≥ 3.16 与 C++17 编译器。
- OpenCV 开发头文件与库。
- Horizon DNN 头文件位于 `/usr/hobot/include`、库位于 `/usr/hobot/lib`；
  S 目标额外链接 `hbucp`。
- `utils/c_utils` 中的共享 C++ 辅助脚本（`preprocess`、`postprocess`、`nn_math`），
  由 CMake 目标以相对路径引用。
- launcher 不安装软件包、不下载模型、不读板卡身份：`--help`、`--list-models`、
  `--dry-run` 无需 SDK 即可运行。

<a id="build"></a>
## 构建

用 `-DRDK_TARGET=x5` 指定目标，也可选择 `s100`、`s100p` 或 `s600`。下方命令使用兼容参数 `YOLOV5_TARGET`。同时设置两个变量时取值须相同。配置阶段拒绝 `auto` 和未知目标，无需读取 `/sys/class/boardinfo`。

```bash
# cwd: 仓库根目录
cmake -S samples/vision/yolov5/runtime/cpp -B samples/vision/yolov5/runtime/cpp/build/x5 -DYOLOV5_TARGET=x5
cmake --build samples/vision/yolov5/runtime/cpp/build/x5 --parallel

cmake -S samples/vision/yolov5/runtime/cpp -B samples/vision/yolov5/runtime/cpp/build/s100 -DYOLOV5_TARGET=s100
cmake --build samples/vision/yolov5/runtime/cpp/build/s100 --parallel
```

一个 `src/detect.cpp` 服务所有目标：所选后端由编译期宏选择；CMake 同时定义
SoC 对齐宏（`SOC_S600` / `SOC_S100` / `SOC_S100P`）与运行时用于拒绝不匹配
`--target` 的 `YOLOV5_TARGET_NAME`。产物为该构建目录下的 `yolov5_cpp`。

<a id="run"></a>
## 运行

前置条件：由 [`model/download.sh`](../../model/README.md) 准备模型资产，并通过
launcher 的身份检查。

```bash
# cwd: 仓库根目录
# 不接触板卡与 SDK，仅查看解析出的发布事实
samples/vision/yolov5/runtime/cpp/run.sh --dry-run --target x5

# 真实运行：精确 asset id + 外部路径，需在与目标一致的板卡上执行
samples/vision/yolov5/runtime/cpp/run.sh --target x5 \
  --asset-id x5:yolov5:yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin \
  --model-path /absolute/yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin \
  --test-img /absolute/bus.jpg --dump-dir /tmp/yolov5-x5-dump

# S split-NV12 构建
samples/vision/yolov5/runtime/cpp/run.sh --target s100 \
  --asset-id s:yolov5:s100/yolov5x_672x672_nv12.hbm \
  --dump-dir /tmp/yolov5-s100-dump
```

`--list-models --target <t>` 打印该目标的已发布资产。外部 `--model-path` 必须与
manifests 中精确的 `--asset-id` 一起给出。预期产物为 `result.jpg`（或
`--output <file>`）；给出 `--dump-dir` 时另有 `manifest.json` 与每个张量的原始
文件。

<a id="segment-v7"></a>
### YOLOv5 v7 实例分割

X5、S100、S100P、S600 使用 640×640 分割协议，按[模型说明](../../model/README_cn.md#segment-preparation)下载或[自行转换](../../conversion/README_cn.md)
`model/<target>/yolov5n-seg.bin`（X5）或 `yolov5n-seg.hbm`（S 系列）。

```bash
samples/vision/yolov5/runtime/cpp/run.sh --task segment --target x5 --dry-run
samples/vision/yolov5/runtime/cpp/run.sh --task segment --target s100 --variant n-v7.0 --model-path /absolute/yolov5n-seg.hbm --test-img /absolute/bus.jpg
```

- 选择 `--task segment`（别名 `seg`）和 `--variant {n,s,m,l,x}-v7.0`（默认 `n-v7.0`）。自定义分割模型只需指定 `--model-path`。`--asset-id` 用于已发布的检测制品。
- 使用 `--resize-type 1`（letterbox）、priority 0 和 BPU 核 -1。置信度与 NMS 阈值默认为 0.25 和 0.45，`--max-det` 默认为 100。
- `--dump-dir` 保存 `instances.json` 和每个实例的二值 ROI PNG。`--no-save` 跳过图片和掩码输出。

`YoloV5Segment.predict` 串联三个阶段。

1. `preprocess` 将 uint8 BGR 转换为 640×640 NV12，采用居中 letterbox，填充值为 114。
2. `infer` 按形状绑定 float32 NHWC 输出。三个锚框检测头的方格边长分别为 80、40、20，通道数均为 351。原型张量为 160×160×32。
3. `postprocess` 返回原图 XYXY 边框、类别 ID、分数和 uint8 二值 ROI 掩码。CLI 默认保存掩码叠加图。

使用单路或双路基准测试，采集三个阶段与端到端延迟、聚合吞吐量。

```bash
samples/vision/yolov5/runtime/cpp/run.sh --task segment --target s100 --benchmark --pipeline-streams 2 --warmup 20 --runs 200 --rounds 3 --benchmark-json /tmp/benchmark.json --no-save
```

`--opencv-threads` 默认 0（所有在线 CPU）。`--no-save` 跳过图片与实例
dump；显式指定的 benchmark JSON 仍会写入。

<a id="parameters"></a>
## 参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--task` | `detect` | `detect`、`segment`（别名 `seg`） |
| `--max-det` | `100` | 分割实例上限 |
| `--resize-type` | `1` | Letterbox |
| `--no-save` | 关闭 | 跳过结果图片及分割实例 dump |
| `--benchmark` | 关闭 | 分割基准测试 |
| `--warmup` / `--runs` / `--rounds` | 20 / 200 / 3 | 每路预热帧、计时帧、轮数 |
| `--pipeline-streams` | 1 | 一路或两路独立推理 |
| `--opencv-threads` | 0 | 0 为所有在线 CPU |
| `--benchmark-json` / `--json-path` | 无 | 显式 benchmark JSON 路径 |
| `--target` | `auto` | `x5`、`s100`、`s100p` 或 `s600`；`auto` 由 launcher 按板卡身份解析 |
| `--variant` | X5 `s-v2.0`，S `x-672` | 资产变体；默认值按板卡如中列所示 |
| `--asset-id` | 省略 | 检测与 `--model-path` 成对出现；分割使用手动制品 |
| `--model-path` | 清单解析路径 | 模型文件；分割接受独立路径 |
| `--test-img` | 样例测试数据 | BGR 输入图像 |
| `--label-file` | 无 | 每行一个类别标签，用于渲染 |
| `--output` | `result.jpg` | 渲染输出图像 |
| `--dump-dir` | 无 | 机器可比证据 dump 目录 |
| `--score-thres` | `0.25` | 置信度阈值，`[0,1]` 内有限值 |
| `--nms-thres` | `0.45` | NMS IoU 阈值，`[0,1]` 内有限值 |
| `--priority` | `0` | 调度优先级；S 生效，X5 拒绝 |
| `--bpu-core` | `-1` | BPU core（`-1` 为运行时默认）；S 生效，X5 拒绝 |

<a id="interface-lifecycle"></a>
## 接口与资源生命周期

`inc/detect.hpp` 中的 `yolov5::Yolov5` 构造函数检查编译目标和调度参数，随后加载运行时。若初始化失败，RAII 会释放已获取的资源。CLI 加载图像，通过 `Input` 传入调用方持有的 BGR 缓冲区和原图尺寸。

| 方法 | 数据与所有权 |
| --- | --- |
| `preprocess` | 将 `Input` 转换为独立持有的 NV12 `Prepared` 数据，无需调用 SDK。 |
| `infer` | 在分配 SDK 内存或拷贝前校验平面长度及原图尺寸，要求尺寸为正。只上传本次传入的数据。 |
| `postprocess` | 解码传入的输出。 |
| `predict` | 串联三个阶段，返回含本次 `Result` 和 `RunEvidence` 的 `Prediction`。后续预测不会覆盖它。 |

`main` 将返回值交给 CLI 渲染和导出。各阶段独立持有数据，调用方可以保留多次预测结果。

**X5 检测**

- 单模型使用紧凑的 packed NV12 输入 `[1,3,640,640]`。三个原生 F32 NHWC 检测头的量化类型为 `NONE`，步长为 8/16/32。
- 扁平缓冲区要求对齐形状与有效形状一致。后端拒绝带填充的布局，检查缓冲区能否容纳 NV12 帧和每个头的 `height*width*channels` 个 float。导出清单记录 `alignedShape`、`stride` 和 `alignedByteSize`。

**S 系列检测**

- 单模型包含分离的 `Y[1,672,672,1]` 和 `UV[1,336,336,2]` 输入及三个检测头。SDK 用 `stride[]` 和 `alignedByteSize` 描述存储布局，不上报 `alignedShape`。
- 读取前检查原生数据类型、描述符长度和字节偏移。元素 `(h,w,c)` 的起始偏移为 `(h*W + w)*stride[2] + c*stride[3]`。
- `stride[2]` 必须容纳单个像素的全部通道。S100 的 255 通道模型允许 `stride[2]=1024`，相邻像素不能重叠。`stride[1]` 必须等于 `width*stride[2]`。计算时检查溢出并确保最后访问的字节在分配范围内。
- 模型私有反量化器会广播长度为 1 的 scale 和 zero-point。共享 `c_utils` 的 `dequantizeTensorS32` 按 `scale_data[c]` 读取，需要逐通道存储。
- 原始张量保留完整的 `alignedByteSize` 范围，清单记录步长和完整的 scale、zero-point 数组，以便比对带填充的数据。

- 所有权：两个后端都只释放真正分配成功的资源，部分失败的分配不会变成盲目
  free。X5 通过 RAII lease 释放 task 与缓存；S 的 guard 跳过 `sysMem` 从未赋值
  的张量。
- 编译期构建身份（`YOLOV5_TARGET_NAME`）必须与 `--target` 一致，因此按某一种 S
  对齐编译的二进制不能当作另一个目标运行。

Python 与 C++ Runtime 的行为区别：

- **X5 默认变体。** 原生 launcher 在既未给 `--variant` 也未给 `--asset-id` 时
  默认 `s-v2.0` 制品；Python 运行时默认 `n-v7.0`。
- **NMS。** X5 执行按类 `cv::dnn::NMSBoxes`：score 必须严格大于
  `--score-thres`，每类最多保留 `top_k = 300` 个框。S 执行 `nms_bboxes`：等于
  `--score-thres` 的 score 保留，且无每类上限。
- **预处理。** 两个原生后端均使用 letterbox。Python 的 `x-672` 默认使用 letterbox，X5 和 640×640 转换检测模型默认直接拉伸。
- **调度。** S adapter 应用调用方的 `--priority`/`--bpu-core`。`--bpu-core`
  是核**索引**（`-1` = 任意，`0..3`），并显式转换为 SDK 的 backend 位掩码
  （`HB_UCP_BPU_CORE_0..3 = 1ULL<<0..3`，`HB_UCP_BPU_CORE_ANY = 1ULL<<7`）；
  超出 `-1..3` 的索引被拒绝，原始索引绝不会直接赋给 backend 字段。X5 没有
  经验证的 HB-DNN 映射，因此仅接受默认值。
- **非有限 score。** 解码器丢弃非有限置信度。

<a id="results-interpretation"></a>
## 结果解读

- 退出码 `0` 表示运行完成；`2` 表示被拒绝或失败。失败时若给出 `--dump-dir`，仍
  会写出带 `return_code` 与 `error` 的清单，使失败可追溯。
- 比对检测结果时，请将 `manifest.json` 与张量文件一起保存，并使用[板端评估器](../../evaluator/README_cn.md#command)。

| 导出条目 | 内容 |
| --- | --- |
| 身份 | `target`、`build_target`、`asset_id`、`model_path`、`image_path`、`binary_path` 和各文件的 SHA-256。 |
| 运行信息 | 实际参数、UTC 时间戳、`argv`、`cwd` 和 `return_code`。 |
| 张量元数据 | 形状、数据类型、量化类型、scale 长度、完整的 scale 和 zero-point 数组、`quantizeAxis`、`alignedByteSize`、`stride[]` 和 `alignedShape`（未上报时为 null）。 |
| `input/` | X5 提交的紧凑 NV12 或 S 上传的 Y/UV 逐行有效字节，不含未初始化的填充。 |
| `raw/` | X5 的原生 F32 检测头，或 S 的完整分配范围（含像素填充）。后者按清单步长读取。 |
| `transformed/` | X5 与原始 F32 头相同，S 为反量化后的浮点数据。 |

各阶段的每个张量单独存储，原始数据和变换结果分别保留。每条记录包含形状、字节数、文件名和 SHA-256。
