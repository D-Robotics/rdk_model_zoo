[English](README.md) | 简体中文

# C++ 推理

<a id="overview"></a>
## 概览

本样例使用 [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) 定位手掌，再对每个裁剪区域估计 21 个关键点与左右手。两个网络在同一流水线中执行。

<a id="directory"></a>
## 目录结构

`inc/pipeline.hpp` 定义接口，`src/pipeline.cpp` 实现几何，`src/backend*` 绑定 SDK 张量，`inc/cli.hpp`、`src/cli.cpp` 与 `src/main.cpp` 实现命令行，`run.sh` 将参数转发至 `${HAND_LANDMARK_BIN:-<dir>/build/hand_landmark}`。

<a id="supported-boards"></a>
## 板卡

默认双模型可从 OSS 下载或自行编译。以下路径相对于 `$O`。校准使用同一张双手图的 12 张增强图校准 Palm，用两个裁剪区域校准 Landmark。未提供可公开的全量精度结论。部署前请参考[配对评测协议](../../evaluator/README_cn.md)。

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

通过 `model/download.py` 下载默认双模型（见[下载说明](../../model/README_cn.md)），或按[转换指南](../../conversion/README_cn.md)自行编译并放到 `$O/x5`。S 系列替换为对应板卡及两个 HBM 路径。以下命令从仓库根目录执行。每次构建显式指定 `RDK_TARGET`，X5 定义 `HAND_X5`。主机单测在配置时追加 `-DHAND_FAKE_SDK=ON`，构建后运行 CTest。

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
cmake -S "$S/runtime/cpp" -B "$O/build/x5" -DRDK_TARGET=x5 -DSDK_ROOT=/usr/hobot
cmake --build "$O/build/x5" -j2
export HAND_LANDMARK_BIN="$O/build/x5/hand_landmark"
```

<a id="run"></a>
## 运行

可按[下载说明](../../model/README_cn.md)获取双模型。须显式传入模型路径和图像。无参数时会提示缺少输入或无法识别板卡。只测第二阶段时传入已摆正的手部裁剪图，省略 `--palm-model` 并添加 `--skip-palm`。

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
export HAND_LANDMARK_BIN="$O/build/x5/hand_landmark"
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
bash "$S/runtime/cpp/run.sh" --list-models
bash "$S/runtime/cpp/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result"
bash "$S/runtime/cpp/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result" --no-save --hand-thres 0.7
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

`hand::HandPipeline(palm_path, landmark_path)` 通过 RAII 管理两个会话，空手掌路径跳过检测。使用 CV_8UC3 串行调用 `predict(image, hand::Config{})`。每阶段提供 preprocess、infer、postprocess 和 predict，返回向量拥有独立存储。析构和异常回退时释放缓冲区与模型。

192×192 等比例缩放采用连续尺度与黑边。SSD 在步长 8 和 16 的每个网格分别放 2 和 6 个锚点。经 sigmoid 与稳定排序的贪心 NMS 后，用手腕指向中指掌指关节的向量计算 θ = atan2(dx, −dy)。中心沿此方向偏移半个框高，边长取长边的 2.6 倍。仿射逆映射以双线性插值和黑边采样 224×224。先按分数取最多 `--max-hands` 个候选，再过滤存在概率。

NV12 动态行距在 S100/S100P 按 32 字节对齐，在 S600 按 64 字节对齐。S600 的关键点图每行 224 字节，补零后占 256 字节。

<a id="results-interpretation"></a>
## 输出

成功退出码为 0，打印 JSON 数组并默认保存到 `outputs/hands.json`。每只手含存在概率 `hand_flag`、右手概率 `handedness`、标签 `label`（≥ 0.5 为 Right，否则为 Left）与 `landmarks`（21 组 XYZ）。XY 是以原图左上角为原点的像素坐标，Z 为按 ROI 边长 / 224 缩放的相对深度，越小越靠近相机。标签沿用 MediaPipe 镜像自拍约定，非镜像相机若需要解剖学左右手应交换标签。空数组表示没有通过阈值的手，错误返回非零。
