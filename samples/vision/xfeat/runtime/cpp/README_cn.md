[English](README.md) | 简体中文

# XFeat C++ 运行时

<a id="overview"></a>
## 概述

[VerLab XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) 为 SLAM 与视觉里程计提取稀疏的 64 维描述子。对重叠视图进行互最近邻匹配，用 RANSAC 估计平面单应矩阵。[CVPR 2024 论文](https://arxiv.org/abs/2404.19174)。

<a id="directory"></a>
## 目录

`inc/matching.hpp` 声明接口，`src/matching.cpp` 管理 SDK 和解码，`inc/cli.hpp`、`src/main.cpp` 与 `src/cli.cpp` 处理参数和输出，`CMakeLists.txt` 构建 `xfeat`，`run.sh` 将参数转发至 `${XFEAT_BIN:-<dir>/build/xfeat}`。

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

板端使用 CMake ≥3.16、C++17、OpenCV 4.6 开发包和 X5 DNN 1.24.5 或 S DNN/UCP 3.13.6。SDK 路径不同时覆盖 `SDK_INCLUDE=/usr/include` 和 `SDK_LIB=/usr/hobot/lib`。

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

每线程构造一个 `xfeat::XFeat`，析构释放全部缓冲和模型。`Prepared` 持有独立字节矩阵，UV 展平为 240×640，`Heads` 将 C×60 展平为行。`Result` 在析构后仍有效，两个结果传给 `xfeat::match`。

输入 HWC BGR uint8。`preprocess` 缩放至 640×480，对通道均值图做标准化，返回 packed NV12（460800 字节）或 Y [1,480,640,1] 与 UV [1,240,320,2] 及原图宽高。`infer` 复制并按需反量化为 float32 NCHW [1,C,60,80]，feats、keypoints、reliability 的 C 分别为 64、65、1。`postprocess` 对 65 通道做 softmax，丢弃背景通道，展开 8×8 单元，保留概率 ≥0.05 的 3×3 局部极大值。按概率乘双线性采样可靠性降序排列，同分按 y、x 升序。描述子按 (p+0.5)/8−0.5 截断至网格边界后双线性采样并 L2 归一化。坐标直接按宽高比例还原。返回独立 float32 数组 [N,2]、[N] 和 [N,64]。`predict` 串联三阶段。MNN 同分取最小索引。

C++ 在 AArch64 使用 NEON 计算 4×8 分块的描述子点积，同时更新双向最近邻。每个候选按通道顺序以双精度累加，其他主机使用相同顺序的可移植实现。

<a id="results-interpretation"></a>
## 结果

退出码 0 时打印含模型 SHA-256 的 JSON。单图写入 `features.json`，包括原图像素坐标 `keypoints`、可靠性加权 `scores` 和 64 维 `descriptors`。双图写入 `matches.json`，包括 `indices`、`cosines`、`points0`、`points1`、`match_count`、`inliers`、`inlier_count` 和从 image0 到 image1 的 3×3 `homography`。不足四对匹配或拟合失败时矩阵为 null。`matches.png` 中绿色为内点，红色为外点。
