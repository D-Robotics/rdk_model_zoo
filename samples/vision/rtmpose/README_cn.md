[English](README.md) | 简体中文

# RTMPose（自顶向下二维姿态估计）

<a id="overview"></a>
## 算法与来源

RTMPose 用自顶向下的方法估计二维人体姿态。将行人检测器输出的人体框逐个传给模型，即可获取关节位置，用于动作识别、健身指导和人机交互。

CSPNeXt 骨干网络提取框内特征，SimCC 预测头分别对横、纵坐标做一维分类。人体模型无需生成二维热力图，就能快速、准确地定位 COCO 的 17 个关键点。

- **模型**　人体 `body-17`（默认）、手部 `hand-21`、全身 `wholebody-133`
- **板卡**　RDK X5、S100、S100P、S600
- **语言**　Python 和 C++
- **官方来源**　[OpenMMLab MMPose v1.3.2](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose)

<a id="directory"></a>
## 目录结构

```text
rtmpose/
├── model/           # 板端模型与下载脚本
├── runtime/python/  # Python 命令行入口和 RTMPose 类
├── runtime/cpp/     # C++ 接口、CMake 构建和启动脚本
├── conversion/      # 权重、ONNX 导出和 OE 编译
├── evaluator/       # 精度评测与板端测速
├── test_data/       # 样图和示例框坐标
├── tests/           # 主机回归测试和板端测速源码
└── NOTICE           # OpenMMLab 版权声明
```

<a id="support-matrix"></a>
## 支持矩阵

四款板卡均可通过 Python 和 C++ 运行以下三种模型。S 系列可[下载 HBM](model/README_cn.md)，X5 需[本地编译 BIN](conversion/README_cn.md)。

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="prerequisites"></a>
## 环境前提

- **系统**　使用配有 X5 DNN 1.24.5 或 S 系列 UCP/DNN 3.13.6 的 RDK OS 镜像。
- **Python 3.10**　需要 NumPy 1.23、OpenCV 4.6、板端 `hbm_runtime` 和 PyYAML（`python3 -m pip install PyYAML`）。
- **本地编译**　使用 X5 OE 1.2.8 或 S 系列 OE 3.7.0。依赖、模型和校准图片需预留数 GB 磁盘，内存需求随裁剪图数量增加。

<a id="quickstart"></a>
## 快速体验

在 RDK S100 板端的仓库根目录下载 `body-17`，对公交车左侧的人进行推理。使用 S100P 或 S600 时，将 `TARGET` 改为 `s100p` 或 `s600`。

```bash
export D="$HOME/rtmpose-work" TARGET=s100
bash samples/vision/rtmpose/model/download.sh --target "$TARGET" --variant body-17 \
  --output-dir "$D/models"
bash samples/vision/rtmpose/runtime/python/run.sh --target "$TARGET" --variant body-17 \
  --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 \
  --model-path "$D/models/rtmpose_body_17_${TARGET}.hbm" --output-dir "$D/results"
```

X5 用户请按[转换指南](conversion/README_cn.md#toolchain-targets)导出、校准和编译模型，再用相同的样图和框运行。

<a id="expected-results"></a>
## 预期结果

运行成功时退出码为 0，终端打印 `1 × 17 × 3` 的 JSON 数组。每个关键点包含原图像素坐标和分数 `[x, y, score]`。打开 `$D/results/pose.png`，查看左侧人物身上的黄色标记。

各板卡和模型的精度与吞吐量见[评测结果](evaluator/README_cn.md#reference-results)。

<a id="entry-points"></a>
## 入口索引

- [模型准备](model/README_cn.md)与[模型转换](conversion/README_cn.md)介绍下载、校验和本地编译。
- [Python](runtime/python/README_cn.md) 与 [C++](runtime/cpp/README_cn.md) 提供命令行参数和模型接口说明。
- [示例输入](test_data/README_cn.md)、[评测指南](evaluator/README_cn.md)和[主机测试](tests/README_cn.md)介绍选框、评测指标和回归测试。

<a id="license"></a>
## 许可

代码使用仓库 [Apache-2.0](../../../LICENSE)，上游声明见 [NOTICE](NOTICE)。再分发前需单独核对权重与训练数据条款。
