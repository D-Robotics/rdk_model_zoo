[English](README.md) | 简体中文

# XFeat（稀疏局部特征提取与匹配）

<a id="overview"></a>
## 算法与来源

**稀疏局部特征提取与图像匹配** 用于在两张存在重叠视角的图像间寻找对应场景点，是移动机器人视觉 SLAM、视觉里程计、重定位与图像拼接等几何视觉任务的核心前端模块。

XFeat 采用面向边缘设备设计的轻量化卷积网络，单次前向即可同时预测稀疏关键点位置、可靠性得分与 64 维紧凑描述子；双图匹配阶段结合互最近邻（MNN）筛选可靠点对，并通过 RANSAC 估计平面单应矩阵。

- **双工作模式**：Python 与 C++ 均支持单图特征提取与双图特征匹配（含单应矩阵估计）。
- **支持平台与语言**：覆盖 RDK X5 / S100 / S100P / S600 全系列 BPU 推理，提供 Python 与 C++ 双语言实现。
- **官方来源**：VeRLab [XFeat 官方仓库](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) · [CVPR 2024 论文](https://arxiv.org/abs/2404.19174)

<a id="directory"></a>
## 目录结构

```text
xfeat/
├── model/               # 模型下载与 SHA-256 校验
├── runtime/
│   ├── python/          # Python 板端推理与双图匹配
│   └── cpp/             # C++ 源码、CMake 构建与启动脚本
├── conversion/          # 主机 ONNX 导出、校准与 OE 编译
├── evaluator/           # HPatches 精度评测与板端吞吐基准
├── test_data/           # 示例图像来源与用法
├── tests/               # 模拟 SDK 主机回归测试
└── UPSTREAM_NOTICE.md   # 上游 Apache-2.0 声明
```

<a id="support-matrix"></a>
## 支持矩阵

四款板卡均接收 640×480 NV12 输入，下载脚本从公网 OSS 拉取制品并自动校验 SHA-256。

| 板卡 | march | opset | NV12 输入 | Python / C++ 制品 |
| --- | --- | --- | --- | --- |
| `x5` | bayes-e | 11 | packed | `xfeat_x5.bin` |
| `s100` | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| `s100p` | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| `s600` | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="prerequisites"></a>
## 环境前提

- **板卡与系统**：带 `hbm_runtime` 的 RDK OS 镜像（X5 配套 DNN 1.24.5，S 系列配套 DNN/UCP 3.13.6）。
- **Python 依赖**：Python 3.10+、NumPy 1.23+、OpenCV 4.6+，下载脚本额外依赖 PyYAML。
- **C++ 依赖**：C++17、CMake ≥ 3.16 与 OpenCV 4.6 开发包（支持 `calib3d` 或 OpenCV 5 `geometry`）。
- **自行编译**：主机 X5 OE 1.2.8 或 S 系列 OE 3.7.0（为工具链与中间产物预留数 GB 磁盘，每张校准图约 3.69 MB）。

<a id="quickstart"></a>
## 快速体验

在 RDK S100 的仓库根目录下载模型与两张示例图并运行双图匹配（切换板卡时对应替换 `--target` 与模型文件名）：

```bash
export D="$HOME/xfeat-work"

# 1. 下载模型与示例图并校验 SHA-256
bash samples/vision/xfeat/model/download.sh --target s100 --output-dir "$D/s100/compiled" --with-images

# 2. 运行 Python 双图特征匹配
MODEL="$D/s100/compiled/xfeat_s100.hbm"
bash samples/vision/xfeat/runtime/python/run.sh --target s100 --model-path "$MODEL" \
  --image0 "$D/s100/compiled/ref.png" --image1 "$D/s100/compiled/tgt.png" --output-dir "$D/pair"
```

<a id="expected-results"></a>
## 预期结果

运行成功后退出码为 0，终端输出含模型 SHA-256 的 JSON，并在 `$D/pair/` 生成以下结果：

- `matches.png`：两张图像并排匹配可视化图，绿色连线为 RANSAC 内点，红色连线为外点。
- `matches.json`：记录总匹配对数 `match_count`、内点数 `inlier_count` 及从第一张图到第二张图的单应矩阵 `homography`（不足 4 对或拟合失败时为 `null`）。

省略 `--image1` 可切换为单图提取模式，在 `features.json` 输出原图关键点坐标、得分与 64 维描述子。

各板卡的[单图提取吞吐量与 HPatches 匹配精度](evaluator/README_cn.md#reference-results)见评测说明。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md) —— 模型与示例图下载及 SHA-256 校验。
- [Python 推理](runtime/python/README_cn.md) —— CLI 参数、单图提取与双图匹配 API。
- [C++ 推理](runtime/cpp/README_cn.md) —— CMake 构建、运行与 C++ 接口。
- [模型转换](conversion/README_cn.md) —— ONNX 导出、校准数据与 OE 量化编译。
- [评测](evaluator/README_cn.md) —— HPatches 指标、板端吞吐基准与完整参考表。
- [示例输入](test_data/README_cn.md) 与 [主机测试](tests/README_cn.md) —— 样图来源与离线模拟 SDK 回归检查。

<a id="license"></a>
## 许可说明

仓库适配代码遵循[顶层 Apache-2.0 许可](../../../LICENSE)。XFeat 上游代码与权重见 [Apache-2.0 上游声明](UPSTREAM_NOTICE.md)。
