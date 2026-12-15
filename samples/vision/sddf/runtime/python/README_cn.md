[English](README.md) | 简体中文

# SDDF Python 推理

<a id="overview"></a>
## 概述

每张图执行一次 X5 计算图，连续推理时复用同一个会话。

<a id="directory"></a>
## 目录结构

`main.py` 组织推理流程，`cli.py` 选择模型并绘图，`detect.py` 实现推理类，`run.sh` 转发参数。

<a id="environment"></a>
## 环境

RDK X5，RDK OS ≥ 3.5，Python 3.10，NumPy、OpenCV、PyYAML 及板载 `hbm_runtime`。先[准备 BIN](../../model/README_cn.md)。

<a id="usage"></a>
## 运行方法

从仓库根目录运行。第二条命令需要先下载 M，并将 owl.jpg 换成自己的图片。

```bash
python3 samples/vision/sddf/runtime/python/main.py
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant m --image owl.jpg --output out
python3 samples/vision/sddf/runtime/python/main.py --list-models
```

<a id="parameters"></a>
## 参数

| Parameter | Type | Default | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `x5` | 板卡 |
| `--variant` | str | `s` | 尺寸 s、m、l |
| `--model` | Path | `None` | 优先使用自编译 BIN |
| `--image` | Path | `None` | 默认猫头鹰样图 |
| `--threshold` | float | `0.001` | 原始分数阈值，取值 (0, 1) |
| `--show-score` | flag | false | 在图上显示原始分数的百分比 |
| `--output` | Path | `sddf-results` | 保存目录 |
| `--list-models` | bool | `false` | 列出模型并退出 |
| `--dry-run` | bool | `false` | 仅在主机上检查预处理 |

<a id="results"></a>
## 结果

`detections.json` 记录从零开始的 `cls`、`label`、原始 `score` 和像素坐标 `xyxy`。`result.jpg` 额外执行阈值 0.5 的跨类别 NMS，最多绘制 20 个框。

<a id="integration-example"></a>
## Python 调用

```python
import cv2
from samples.vision.sddf.runtime.python.detect import SDDFDetector

detector = SDDFDetector("samples/vision/sddf/model/sddf-s-sf-glu-bpu.bin")
image = cv2.imread("samples/vision/sddf/test_data/owl.jpg")
print(detector.predict(image)[:1])
```

<a id="stage-io"></a>
## 阶段接口

`preprocess` 将 BGR 等比缩放后居中填充到 640 × 640，填充值 114，转为全范围 BT.601 NV12。`infer` 在步幅 8、16、32 输出 87 通道类别和 64 通道 DFL。`postprocess` 解码距离、还原原图坐标，按类执行阈值为 0.7 的 NMS。`predict` 串联三个阶段。

<a id="troubleshooting"></a>
## 常见问题

用 `--dry-run` 排查图片读取问题，用 `--list-models` 核对文件名。实际推理使用板卡系统 Python。
