[English](README.md) | 简体中文

# XFeat C++ 运行时

<a id="overview"></a>
## 概述

`xfeat::XFeat::predict` 从一张 BGR 图像中提取稀疏关键点和 64 维描述子。将两帧的结果传给 `xfeat::match`，即可找到重叠区域的对应点，用于视觉里程计、定位、视觉 SLAM 或图像拼接。

轻量卷积网络在板端实时检测稀疏关键点并生成描述子，CPU 用互最近邻（MNN）筛选匹配对，再用 RANSAC 估计从第一帧到第二帧的平面单应矩阵。

- **平台**　RDK X5、S100、S100P、S600 均提供 Python 和 C++ 接口。
- **来源**　VeRLab [XFeat 仓库](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) · [CVPR 2024 论文](https://arxiv.org/abs/2404.19174)

<a id="directory"></a>
## 目录

- `inc/matching.hpp` 声明模型接口，`src/matching.cpp` 管理 SDK 资源并解码特征。
- `inc/cli.hpp`、`src/main.cpp` 和 `src/cli.cpp` 负责参数解析、读图和结果输出。
- `CMakeLists.txt` 构建 `xfeat`，`run.sh` 将参数转发至 `${XFEAT_BIN:-<dir>/build/xfeat}`。

<a id="supported-boards"></a>
## 适用板卡

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="dependencies"></a>
## 依赖

- **构建工具**　CMake ≥3.16、C++17 和 OpenCV 4.6 开发包。单应矩阵估计依赖 OpenCV 4 的 `calib3d` 或 OpenCV 5 的 `geometry`。
- **板端 SDK**　X5 使用 DNN 1.24.5，S 系列使用 DNN/UCP 3.13.6。
- **SDK 路径**　如安装位置不同，配置 CMake 时覆盖 `SDK_INCLUDE=/usr/include` 和 `SDK_LIB=/usr/hobot/lib`。

<a id="build"></a>
## 构建

从仓库根目录为各 `RDK_TARGET` 分别构建。X5 启用 `XFEAT_X5`，S 系列使用 UCP。

```bash
export D="$HOME/xfeat-work"
cmake -S samples/vision/xfeat/runtime/cpp -B "$D/build-s100" -DRDK_TARGET=s100 -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/build-s100" -j2
export XFEAT_BIN="$D/build-s100/xfeat"
```

<a id="run"></a>
## 运行

在仓库根目录使用下载或本地编译的 [S100 模型](../../model/README_cn.md)，省略 `--image1` 时提取单图特征。

```bash
export D="$HOME/xfeat-work"
export XFEAT_BIN="$D/build-s100/xfeat"
bash samples/vision/xfeat/model/download.sh --target s100 --output-dir "$D/models"
MODEL="$D/models/xfeat_s100.hbm"
IMG=datasets/coco/assets/bus.jpg
bash samples/vision/xfeat/runtime/cpp/run.sh --target s100 --model-path "$MODEL" --image0 "$IMG" --image1 "$IMG" --output-dir "$D/pair"
bash samples/vision/xfeat/runtime/cpp/run.sh --model-path "$MODEL" --image0 "$IMG" --output-dir "$D/single"
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | auto、x5、s100、s100p、s600 |
| `--model-path` | path | `null` | 必填，本地 BIN 或 HBM |
| `--image0` | path | `null` | 必填，参考图 |
| `--image1` | path | `null` | 可选，第二视图 |
| `--max-kpts` | int | `1024` | 每图保留点数，1–307200 |
| `--min-cossim` | float | `0.82` | 余弦下限，范围 [-1,1] |
| `--ransac-thresh` | float | `3.0` | 目标图重投影容差，正像素值 |
| `--output-dir` | path | `outputs` | 输出目录 |
| `--no-save` | bool | `false` | 仅打印 |
| `--list-models` | bool | `false` | 列出支持的制品 |
| `--dry-run` | bool | `false` | 检查参数，不执行推理 |

<a id="interface-lifecycle"></a>
## 接口与生命周期

每个工作线程创建一个 `xfeat::XFeat` 实例。析构时释放 SDK 缓冲区和模型，返回的 `Result` 仍有效。将两份结果传给 `xfeat::match` 即可匹配。

`predict` 依次调用三个阶段。

1. `preprocess` 将 uint8 BGR 图像 `[H,W,3]` 直接缩放至 640×480，按通道求均值后对灰度图做标准化，并保留原图宽高。

   `Prepared` 持有独立的字节矩阵。X5 为 460800 字节的 packed NV12，S 系列为 480×640 的 Y 和 240×640 的交错 UV。

2. `infer` 复制并按需反量化为 float32。`Heads` 按特征、关键点、可靠性顺序存储 `[1,C,60,80]`，将 C×60 展平为行，C 依次为 64、65、1。

3. `postprocess` 解码后返回独立的 float32 数据，包括关键点 `[N,2]`、得分 `[N]` 和描述子 `[N,64]`。

解码步骤如下。

- 对每个网格的 65 个通道做 softmax，去掉背景通道，将其余 64 个概率展开为 8×8 像素。
- 保留概率 ≥0.05 的 3×3 局部极大值。按概率乘双线性采样的可靠性排序，得分从高到低，同分时按 y、x 升序。
- 将 `(p+0.5)/8−0.5` 限制在网格边界内，双线性采样描述子并做 L2 归一化。按宽高比例分别把 x、y 还原到原图。

MNN 同分时取最小索引。两图点数上限相同时，匹配时间随 `--max-kpts` 呈平方增长。

C++ 在 AArch64 使用 NEON 计算 4×8 分块的描述子点积，同时更新双向最近邻。每个候选按通道顺序以双精度累加，其他主机使用相同顺序的可移植实现。

<a id="results-interpretation"></a>
## 结果

推理成功时退出码为 0，终端打印含 `model_sha256` 的 JSON。默认将以下文件写入 `--output-dir` 指定的目录，使用 `--no-save` 时仅打印结果。

- **单图**　`features.json` 包含原图像素坐标 `keypoints`、可靠性加权得分 `scores` 和 64 维 `descriptors`。
- **双图**　`matches.json` 用 `indices` 标识两图中的特征索引。`points0` 和 `points1` 给出对应点在各自原图中的坐标，`cosines` 给出描述子余弦相似度。
- **几何验证**　`match_count` 是匹配对数，`inliers` 标记各对是否为内点，`inlier_count` 是内点数。`matches.png` 用绿色画出内点连线，红色画出外点连线。

`homography` 是从第一张图到第二张图的 3×3 单应矩阵。匹配不足 4 对或拟合失败时，矩阵为 `null`，所有匹配对仍保留。
