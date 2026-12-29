[English](README.md) | 简体中文

# C++ 推理

<a id="overview"></a>
## 概览

用 `hand::HandPipeline` 从 BGR 图像中提取每只手的 21 个关键点，可用于手势识别、XR/AR 交互和机器人遥操作。

`PalmDetector` 定位带方向的手部区域。`HandLandmark` 逐个处理摆正的裁剪图，预测二维像素坐标、相对深度和左右手。

- **模型来源**：[MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- **C++**：支持 RDK X5、S100、S100P、S600
- **Python**：同四款板卡可用 [Python 运行时](../python/README_cn.md)

<a id="directory"></a>
## 目录结构

- `inc/pipeline.hpp` 和 `src/pipeline.cpp` 定义接口并实现两阶段推理。
- `src/backend.hpp` 通过 `backend_x5.cpp` 或 `backend_s.cpp` 绑定 SDK 张量。
- `inc/cli.hpp`、`src/cli.cpp` 和 `src/main.cpp` 处理参数、读图和 JSON 输出。
- `run.sh` 启动 `HAND_LANDMARK_BIN` 指定的程序，默认使用本目录下的 `build/hand_landmark`。

<a id="supported-boards"></a>
## 板卡

按构建目标[下载双模型](../../model/README_cn.md)或[自行编译](../../conversion/README_cn.md)。下表路径相对于 `$O`。

| 目标 | OE / march | 手掌 | 关键点 | 运行时 |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="dependencies"></a>
## 依赖

需要 CMake ≥ 3.16、C++17、OpenCV 4 开发包与 `SDK_ROOT/include` 和 `SDK_ROOT/lib` 中的 SDK。X5 链接 libdnn，S 系列另需 libhbucp。

<a id="build"></a>
## 构建

从仓库根目录构建。每款板卡单独设置 `RDK_TARGET` 和构建目录。X5 通过 `HAND_X5` 宏选择 HB-DNN。

主机离线测试请另建构建目录，配置时追加 `-DHAND_FAKE_SDK=ON`。编译后进入该目录执行 `ctest --output-on-failure`。

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
cmake -S "$S/runtime/cpp" -B "$O/build/x5" -DRDK_TARGET=x5 -DSDK_ROOT=/usr/hobot
cmake --build "$O/build/x5" -j2
export HAND_LANDMARK_BIN="$O/build/x5/hand_landmark"
```

<a id="run"></a>
## 运行

在 X5 板端仓库根目录[下载双模型](../../model/README_cn.md)和样图。

使用[自编译模型](../../conversion/README_cn.md)时直接传入模型和图像路径。S 系列请替换目标名称及两个 `.hbm` 文件路径。

- 完整图像需指定 `--image` 和两个模型路径。
- 输入已摆正的单手裁剪图时，用 `--skip-palm` 代替 `--palm-model FILE`。

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
export HAND_LANDMARK_BIN="$O/build/x5/hand_landmark"
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
bash "$S/runtime/cpp/run.sh" --list-models
bash "$S/runtime/cpp/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result"
bash "$S/runtime/cpp/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result" --no-save --hand-thres 0.7
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 自动探测或指定 x5、s100、s100p、s600 |
| `--palm-model` | path | `null` | 检测模型路径 |
| `--landmark-model` | path | `null` | 关键点模型路径 |
| `--image` | path | `null` | JPEG 或 PNG |
| `--score-thres` | float | `0.5` | 最低手掌分数 |
| `--nms-thres` | float | `0.3` | 超过该 IoU 时抑制 |
| `--hand-thres` | float | `0.5` | 最低存在概率 |
| `--max-hands` | int | `2` | 正整数候选上限 |
| `--output-dir` | path | `outputs` | JSON 目录 |
| `--skip-palm` | flag | `false` | 直接使用已摆正的裁剪图 |
| `--no-save` | flag | `false` | 仅打印 |
| `--list-models` | flag | `false` | 列出支持的模型组合 |
| `--dry-run` | flag | `false` | 预览参数，不加载 SDK |

选项与值以空格分隔。目标须与构建选项和实际板卡一致。

<a id="interface-lifecycle"></a>
## 接口与生命周期

`hand::HandPipeline(palm_path, landmark_path)` 加载双模型。手掌路径为空时只运行关键点回归。

传入 `CV_8UC3` BGR 图像，串行调用 `predict(image, hand::Config{})`。

两阶段均提供 `preprocess`、`infer`、`postprocess` 和 `predict`。返回向量拥有独立存储。对象析构或发生异常时由 RAII 释放缓冲区与模型。

1. 原图按连续比例缩放至 192×192，空白处补黑。SSD 在步长 8、16 的网格上每格分别放 2、6 个锚点。
2. 对分数做 sigmoid，按稳定降序执行贪心 NMS。先取最多 `--max-hands` 个候选，再按存在概率筛选。
3. 由手腕指向中指掌指关节的向量计算顺时针弧度 `θ = atan2(dx, −dy)`。沿此方向移动半个框高，裁剪边长取框长边的 2.6 倍。
4. 用仿射逆映射和双线性插值采样 224×224 区域，越界补黑。用同一矩阵将 21 对 XY 映射回原图。

NV12 动态行距在 S100/S100P 按 32 字节对齐，在 S600 按 64 字节对齐。S600 的关键点图每行 224 字节，补零后占 256 字节。

<a id="results-interpretation"></a>
## 输出

推理成功后退出码为 0，终端打印 JSON 数组。默认文件为 `outputs/hands.json`，上例保存到 `$O/result/hands.json`。

| 字段 | 含义 |
| --- | --- |
| `hand_flag` | 手部存在概率 |
| `handedness` | 右手概率 |
| `label` | `handedness ≥ 0.5` 时为 `Right`，否则为 `Left` |
| `landmarks` | 按[骨架索引](../../README_cn.md#expected-results)排列的 21 组浮点 XYZ |

XY 是以原图左上角为原点的像素坐标。Z 是按 ROI 边长除以 224 缩放的相对深度，越小越靠近相机。

标签遵循 MediaPipe 镜像自拍约定。非镜像图像若需对应实际左右手，请交换标签。

空数组表示没有手通过阈值筛选。出错时返回非零退出码。
