[English](README.md) | 简体中文

# XFeat 稀疏特征与匹配

<a id="overview"></a>
## 算法与来源

XFeat 在两张有重叠区域的图像中找出同一场景点。机器人可用这些对应点做视觉 SLAM、视觉里程计和定位，也可用它们对齐图像并完成拼接。

为在边缘设备上实时提取局部特征，XFeat 用轻量卷积网络检测稀疏关键点，为每个点生成 64 维描述子。互最近邻（MNN）匹配只保留两边都选中对方的点对，随后用 RANSAC 估计平面单应矩阵。

- **支持板卡**　RDK X5、S100、S100P、S600
- **推理接口**　Python 和 C++ 均支持单图提取和双图匹配
- **算法来源**　VeRLab [XFeat 官方仓库](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) · [CVPR 2024 论文](https://arxiv.org/abs/2404.19174)

<a id="directory"></a>
## 目录

```text
xfeat/
├── model/               # 模型下载与 SHA-256 校验
├── runtime/
│   ├── python/          # Python 板端推理与匹配
│   └── cpp/             # C++ 源码、构建与运行入口
├── conversion/          # 主机导出、校准与编译
├── evaluator/           # 板端采集、主机评测与性能数据
├── test_data/           # 示例图像来源与用法
├── tests/               # 使用 SDK 替身的主机测试
└── UPSTREAM_NOTICE.md   # 上游许可
```

<a id="support-matrix"></a>
## 支持矩阵

四款模型均接收 640×480 的 NV12 图像。下载脚本从 OSS 获取模型并校验 SHA-256。

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="prerequisites"></a>
## 环境前提

- **板端**　使用带 `hbm_runtime` 的 RDK OS 镜像。X5 配套 DNN 1.24.5，S 系列配套 DNN/UCP 3.13.6。
- **Python**　使用 Python 3.10+、NumPy 1.23+ 和 OpenCV 4.6+。下载脚本 `model/download.sh` 还需 PyYAML。
- **C++**　使用 C++17、CMake ≥3.16 和 OpenCV 4.6 开发包。
- **自行编译**　主机使用 X5 OE 1.2.8 或 S OE 3.7.0。为工具链和中间文件预留数 GB 空间，每张校准图另需约 3.69 MB。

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

命令成功后退出码为 0，终端打印含模型 SHA-256 的 JSON。在 `$D/pair/` 中查看以下文件。

- `matches.png` 将两图并排显示，绿色连线表示 RANSAC 内点，红色连线表示外点。
- `matches.json` 中的 `match_count` 是匹配对数，`inlier_count` 是内点数。至少需要 4 对匹配才能估计从第一张图到第二张图的单应矩阵，拟合失败时 `homography` 为 `null`。

省略 `--image1` 可提取单图特征，`features.json` 中包含原图关键点坐标、得分和 64 维描述子。

各板卡的单图提取吞吐量和 HPatches 匹配精度见[评测参考结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口索引

- [model](model/README_cn.md) — 已校验下载与哈希
- [conversion](conversion/README_cn.md) — 导出与编译
- [runtime/python](runtime/python/README_cn.md) — Python 接口
- [runtime/cpp](runtime/cpp/README_cn.md) — 原生接口
- [evaluator](evaluator/README_cn.md) — HPatches 指标与吞吐量
- [tests](tests/README_cn.md) — 主机检查
- [test_data](test_data/README_cn.md) — 示例图像

<a id="license"></a>
## 许可

仓库代码遵循[顶层许可](../../../LICENSE)。XFeat 代码和权重见 [Apache-2.0 上游声明](UPSTREAM_NOTICE.md)。
