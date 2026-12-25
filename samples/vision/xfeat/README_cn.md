[English](README.md) | 简体中文

# XFeat 稀疏特征与匹配

<a id="overview"></a>
## 概述

[VerLab XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) 为 SLAM 与视觉里程计提取稀疏的 64 维描述子。对重叠视图进行互最近邻匹配，用 RANSAC 估计平面单应矩阵。[CVPR 2024 论文](https://arxiv.org/abs/2404.19174)。

<a id="directory"></a>
## 目录

板端运行 `runtime/`，主机执行 `conversion/`，两端通过 `evaluator/` 配对评测。`tests/` 使用 SDK 替身，`model/` 提供制品下载与校验，`test_data/` 说明示例输入，`UPSTREAM_NOTICE.md` 记录上游许可。

<a id="support-matrix"></a>
## 支持矩阵

四个平台的模型均可从 OSS 下载并校验 SHA-256（640×480 CNN）。

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="prerequisites"></a>
## 环境前提

使用带板端专用 `hbm_runtime` 的兼容 RDK OS 镜像，X5 配套 DNN 1.24.5，S 系列配套 DNN/UCP 3.13.6。使用 Python 3.10+、NumPy 1.23+、OpenCV 4.6+ 与 PyYAML（`model/download.sh` 依赖）。主机为 OE 与中间产物预留数 GB 空间，每张校准图需约 3.69 MB。MNN 时间开销随点数上限呈平方增长（X5 OE 1.2.8 / S OE 3.7.0）。

<a id="quickstart"></a>
## S100 快速体验

在 S100 上从仓库根目录下载模型和两张示例图。其他板卡的文件名见上表。

```bash
export D="$HOME/xfeat-work"
bash samples/vision/xfeat/model/download.sh --target s100 --output-dir "$D/s100/compiled" --with-images
MODEL="$D/s100/compiled/xfeat_s100.hbm"
bash samples/vision/xfeat/runtime/python/run.sh --target s100 --model-path "$MODEL" --image0 "$D/s100/compiled/ref.png" --image1 "$D/s100/compiled/tgt.png" --output-dir "$D/pair"
```

<a id="expected-results"></a>
## 预期结果

退出码 0 时打印含模型 SHA-256 的 JSON。单图写入 `features.json`，包括原图像素坐标 `keypoints`、可靠性加权 `scores` 和 64 维 `descriptors`。双图写入 `matches.json`，包括 `indices`、`cosines`、`points0`、`points1`、`match_count`、`inliers`、`inlier_count` 和从 image0 到 image1 的 3×3 `homography`。不足四对匹配或拟合失败时矩阵为 null。`matches.png` 中绿色为内点，红色为外点。可在 `$D/pair/matches.json` 中核对匹配和内点数。

实测单图稀疏特征提取。Runtime 由 `hrt_model_exec perf` 测量，每种并发度 1000 帧。C++ 从内存 BGR 到关键点和描述子，每路预热 20 帧、计时 500 帧，使用全部在线 CPU 线程。两路按共同墙钟时间计算总吞吐。均不含双图匹配。

| Target | Runtime FPS ×1 | Runtime FPS ×2 | C++ FPS ×1 | C++ FPS ×2 |
|---|---:|---:|---:|---:|
| x5 | 124.82 | 160.24 | 12.05 | 23.16 |
| s100 | 747.33 | 956.97 | 51.07 | 94.17 |
| s100p | 988.53 | 1313.06 | 66.74 | 123.69 |
| s600 | 793.35 | 1332.68 | 66.18 | 124.95 |

<a id="entry-points"></a>
## 入口索引

- [model](model/README_cn.md) — 已校验下载与哈希
- [conversion](conversion/README_cn.md) — 导出与编译
- [runtime/python](runtime/python/README_cn.md) — Python 接口
- [runtime/cpp](runtime/cpp/README_cn.md) — 原生接口
- [evaluator](evaluator/README_cn.md) — HPatches 指标
- [tests](tests/README_cn.md) — 主机检查
- [test_data](test_data/README_cn.md) — 示例图像

<a id="license"></a>
## 许可

仓库代码遵循[顶层许可](../../../LICENSE)。XFeat 代码和权重见 [Apache-2.0 上游声明](UPSTREAM_NOTICE.md)。
