[English](README.md) | 简体中文

# SDDF 开放词汇伪装目标检测

<a id="overview"></a>
## 概述

SDDF 比较文字描述在局部区域与整幅图像中的响应，寻找和背景融为一体的目标。X5 版本在导出时固定 OVCOD-D 的 87 类文本特征，更换词表后需重新导出和编译。

[SDDF](https://github.com/Zh1fen/SDDF) · [SDDF-RDKX5](https://github.com/Zh1fen/SDDF-RDKX5) · [CVPR 2026](https://arxiv.org/abs/2603.26109)

<a id="directory"></a>
## 目录结构

`model/` 准备模型，`runtime/python/` 和 `runtime/cpp/` 运行推理，`conversion/` 负责量化编译，`evaluator/` 测精度和速度。`test_data/` 存放猫头鹰样图与类别表，`tests/` 提供离线测试。

<a id="support-matrix"></a>
## 支持矩阵

| 型号 | 平台 | Python / C++ | INT8 + INT16 |
| --- | --- | --- | --- |
| SDDF-S | X5 | ✓ / ✓ | s · mixed |
| SDDF-M | X5 | ✓ / ✓ | m · mixed |
| SDDF-L | X5 | ✓ / ✓ | l · mixed |

<a id="prerequisites"></a>
## 前置条件

使用 RDK X5、RDK OS 3.5 或更高版本及系统 Python 3.10。准备板载 `hbm_runtime`、OpenCV、NumPy 和 PyYAML。以下命令均从仓库根目录执行。

<a id="quickstart"></a>
## 快速开始

下载并校验 SDDF-S 混合精度模型，检测岩石旁的猫头鹰。

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant s
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant s
```

要体验 M 或 L，选择对应的一组命令。

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant m
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant m

bash samples/vision/sddf/model/download.sh --target x5 --variant l
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant l
```

开发机可以只检查输入处理，无需模型和 BPU。

```bash
python3 samples/vision/sddf/runtime/python/main.py --dry-run --target x5
```

<a id="expected-results"></a>
## 预期结果

查看 `sddf-results/result.jpg` 和 `sddf-results/detections.json`。下图为 RDK X5 上 SDDF-S 混合精度 BIN 的检测结果。

默认只画框和类别名。重叠框按分数从高到低筛选，跨类别 NMS 的 IoU 阈值为 0.5，一张图最多显示 20 个目标。JSON 保留分类别 NMS 后的全部结果和原始分数。

在推理命令后加 `--show-score` 可查看原始 sigmoid 分数的百分比。默认阈值为 0.001，杂框较多时可用 `--threshold 0.01`。

![SDDF-S 在 RDK X5 上检测猫头鹰](test_data/inference.jpg)

<a id="entry-points"></a>
## 使用入口

[下载模型](model/README_cn.md) · [Python 推理](runtime/python/README_cn.md) · [C++ 推理](runtime/cpp/README_cn.md) · [量化编译](conversion/README_cn.md) · [精度和速度评测](evaluator/README_cn.md) · [训练到部署指南](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.zh-CN.md)

<a id="license"></a>
## 许可证

Model Zoo 适配层遵循仓库的 [Apache-2.0](../../../LICENSE) 许可。SDDF 上游及独立获取的[部署脚本](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/LICENSE) 使用 GPL-3.0。[SDDF 权重](https://huggingface.co/Zhan1fen/SDDF)采用 [GPL-3.0-only](https://www.gnu.org/licenses/gpl-3.0.html)。样图沿用 OVCOD-D 的许可。
