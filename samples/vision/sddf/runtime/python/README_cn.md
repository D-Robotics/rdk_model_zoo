[English](README.md) | 简体中文

# SDDF Python 推理

<a id="overview"></a>
## 概述

`SDDFDetector` 接收单张 BGR 图像，返回类别、分数和原图坐标框。连续处理多张图时，复用同一实例即可只加载一次 X5 模型。

<a id="directory"></a>
## 目录结构

- [main.py](main.py) 执行所选运行模式，[run.sh](run.sh) 转发命令行参数。
- [cli.py](cli.py) 选择模型、读取图像并保存结果。
- [detect.py](detect.py) 实现预处理、BPU 推理与检测框解码。

<a id="environment"></a>
## 环境

使用 RDK X5、RDK OS ≥ 3.5.0、系统 Python 3.10 和板载 `hbm_runtime`。在仓库根目录安装依赖并[下载 S 模型](../../model/README_cn.md)。

```bash
sudo apt install python3-numpy python3-opencv python3-yaml
bash samples/vision/sddf/model/download.sh --target x5 --variant s
```

<a id="usage"></a>
## 运行方法

从仓库根目录运行猫头鹰样图。后两条命令也可在装有 OpenCV 和 NumPy 的开发机上执行。

```bash
python3 samples/vision/sddf/runtime/python/main.py
python3 samples/vision/sddf/runtime/python/main.py --list-models
bash samples/vision/sddf/runtime/python/run.sh --dry-run
```

如需用 M 模型检测自己的图片，将 `owl.jpg` 换成实际路径。

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant m
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant m --image owl.jpg --output out
```

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `x5` | RDK X5 |
| `--variant` | str | `s` | 模型尺寸（`s`、`m`、`l`） |
| `--model` | Path | `None` | 优先加载指定的本地 BIN |
| `--image` | Path | `None` | 输入图像，默认使用 `test_data/owl.jpg` |
| `--threshold` | float | `0.001` | 阈值取 (0, 1)，保留高于阈值的 sigmoid 分数 |
| `--show-score` | flag | `false` | 在图中显示分数百分比 |
| `--output` | Path | `sddf-results` | 结果目录 |
| `--list-models` | flag | `false` | 列出模型文件和校验值后退出 |
| `--dry-run` | flag | `false` | 仅解码图像并打包 NV12 |

<a id="results"></a>
## 结果

单图推理成功后退出码为 0，在 `--output` 目录生成两个文件。

- `detections.json` 保存每个保留框的类别 ID（`cls`，0–86）、类别名 `label`、原始 sigmoid 分数 `score` 和原图像素坐标 `xyxy`。
- `result.jpg` 额外执行跨类别 NMS（IoU 0.5），最多绘制 20 个框。用 `--show-score` 显示百分比，或用 `--threshold 0.01` 过滤低分框。

<a id="integration-example"></a>
## Python 调用

下载 S 模型后，在仓库根目录运行示例。第二次推理按阶段调用，便于查看中间张量。

```python
import cv2
from samples.vision.sddf.runtime.python.detect import SDDFDetector

detector = SDDFDetector("samples/vision/sddf/model/sddf-s-sf-glu-bpu.bin")
image = cv2.imread("samples/vision/sddf/test_data/owl.jpg")
print(detector.predict(image)[:1])

nv12, geometry = detector.preprocess(image)
heads = detector.infer(nv12)
print(detector.postprocess(heads, geometry)[:1])
```

<a id="stage-io"></a>
## 阶段接口

### 1. `preprocess`

- 将 uint8 BGR 图像 `(H, W, 3)` 等比缩放后居中填充至 640 × 640，填充值为 114。
- 返回全范围 BT.601 NV12（uint8，`(614400,)`）及像素几何参数 `(W, H, resized_width, resized_height, left, top)`。

### 2. `infer`

- 将 NV12 绑定到 `images`。步幅 `S = 8, 16, 32` 各输出 float32 的 `logits_S`（87 通道）和 `dist_S`（64 通道）。
- 形状为 `(1, C, N, N)` 或 `(1, N, N, C)`，其中 `N = 640 // S`。

### 3. `postprocess`

- 按每边 16 个区间解码 DFL 距离，还原原图坐标并执行分类别 NMS（IoU 0.7）。
- 最多返回 300 个含 `cls`、`score`、`xyxy`（左、上、右、下）的字典，无目标时返回 `[]`。命令行保存时补充 `label`。

<a id="troubleshooting"></a>
## 常见问题

- 模型缺失或校验失败时，用 `--list-models` 核对文件名，下载对应尺寸的 BIN。
- 图片读取失败时，用 `--dry-run --image owl.jpg` 检查实际路径。成功时输出 `614400 bytes | 87 classes`。
- 板卡识别或 SDK 加载失败时，确认使用 X5 板载系统 Python 运行推理。
