[English](README.md) | 简体中文

# 示例输入

<a id="overview"></a>
## 输入文件

本目录提供内置 OVCOD-D 猫头鹰伪装目标样图（`owl.jpg`）、87 类词表（`classes.json`）以及 RDK X5 上的 SDDF-S 实测检测效果图（`inference.jpg`）。

| 文件 | 说明 |
| --- | --- |
| `owl.jpg` | 默认伪装目标测试样图（OVCOD-D） |
| `classes.json` | 87 类 OVCOD-D 类别名称（索引 `0..86`） |
| `inference.jpg` | RDK X5 上的 SDDF-S 实测检测结果预览 |

测试自定义场景时，通过 `--image <路径>` 传入任意 OpenCV 可解码的图像文件即可。
