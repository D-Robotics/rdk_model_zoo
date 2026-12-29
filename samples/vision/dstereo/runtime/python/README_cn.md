[English](README.md) | 简体中文

# DStereo Python 推理

<a id="overview"></a>
## Python 推理概述

本目录提供 DStereo 在 RDK X5、S100、S600 上的 Python 推理实现，从已极线校正的左右目图像计算原图分辨率视差，并在提供相机标定时输出米制深度图。核心类 [`DStereoEstimator`](depth.py) 遵循 `preprocess → infer → postprocess` 三阶段接口。

<a id="directory"></a>
## 目录结构

```text
python/
├── README.md     # 英文说明
├── README_cn.md  # 中文说明
├── main.py       # 命令行入口：解析参数、读图、predict、保存结果
├── cli.py        # 参数解析、模型矩阵选择、伪彩色渲染与文件落盘
├── depth.py      # DStereoEstimator：NV12 前处理、BPU 推理与视差/深度解码
└── run.sh        # 自动配置 PYTHONPATH 并转发参数到 main.py
```

<a id="environment"></a>
## 环境

- **板卡与系统**：RDK X5（RDK OS ≥ 3.5.0）、RDK S100（Ubuntu 22.04 + hobot-dnn 4.0.5）或 RDK S600（RDK OS V5.1.0）；不支持 S100P。
- **Python 依赖**：系统 Python 3.10、NumPy、OpenCV。
- **板端运行时**：推理需板端镜像自带的 `hbm_runtime`；开发机上的 `--list-models` 与 `--dry-run` 不依赖板端 SDK。

<a id="usage"></a>
## 使用方法

先按 [模型准备](../../model/README_cn.md) 下载匹配模型，再在仓库根目录执行：

```bash
# 1. 自动识别当前板卡与默认版本（x5 -> v2.7，s100/s600 -> v3.1）
python3 samples/vision/dstereo/runtime/python/main.py

# 2. 显式指定平台、版本与相机标定参数（生成视差 + 米制深度）
python3 samples/vision/dstereo/runtime/python/main.py \
  --target s100 --variant v3.1 \
  --output-dir dstereo-results \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# 预期：退出码 0，结果保存至 dstereo-results/
```

快捷启动与开发机预览：

```bash
# 使用 run.sh 转发相同参数
bash samples/vision/dstereo/runtime/python/run.sh --target s100 --variant v3.1

# 在无板卡开发机上查看模型矩阵或预检路径
python3 samples/vision/dstereo/runtime/python/main.py --list-models
python3 samples/vision/dstereo/runtime/python/main.py --target s100 --variant v3.1 --dry-run
```

<a id="parameters"></a>
## 参数说明

下表与 [`cli.py`](cli.py) 中的 `build_parser()` 完全一致：

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 目标板卡：`auto`、`x5`、`s100`、`s600` |
| `--variant` | str | `auto` | 模型版本：`auto`、`v2.4`、`v2.7`、`v3.1`（`auto` 映射 `x5→v2.7`、`s100/s600→v3.1`） |
| `--model` | Path | `null` | 显式模型路径；留空时按矩阵解析 `samples/vision/dstereo/model/<filename>` |
| `--left` | Path | `samples/vision/dstereo/test_data/left.png` | 已校正左目图像（uint8 BGR） |
| `--right` | Path | `samples/vision/dstereo/test_data/right.png` | 已校正右目图像（尺寸须与左图一致） |
| `--output-dir` | Path | `dstereo-results` | 结果输出目录（不存在时自动创建） |
| `--fx` | float | `null` | 原图像素焦距（正数），需与 `--baseline` 成对传入 |
| `--baseline` | float | `null` | 双目基线（米，正数），需与 `--fx` 成对传入 |
| `--vis-max-disp` | float | `null` | 伪彩色视差上限（像素）；留空则取当前帧最大值 |
| `--dry-run` | flag | `false` | 仅打印解析后的 JSON 配置，不执行推理 |
| `--list-models` | flag | `false` | 打印支持的 5 组模型矩阵 JSON 并退出 |

<a id="results"></a>
## 输出结果

运行成功后，在 `--output-dir` 下生成以下原图分辨率文件：

| 文件 | 格式与含义 |
| --- | --- |
| `disparity.npy` | float32 `(H, W)` 原图像素视差，无效或负值像素为 `0` |
| `disparity_color.png` | Turbo 伪彩色预览图，视差 `<= 0` 显示为黑色 |
| `depth_m.npy` | 可选 float32 `(H, W)` 米制深度（`fx * baseline / disparity`） |
| `depth_mm.png` | 可选 uint16 毫米深度图，裁剪范围 `0..65535` mm（65.535 m） |
| `report.json` | 目标平台、版本、标定参数、模型 SHA-256 与 L2M 环境变量记录 |

完整板端延迟基准与 Python–C++ 数值一致性数据见 [`evaluator/README_cn.md`](../../evaluator/README_cn.md#reference-results)。

<a id="integration-example"></a>
## 集成示例

运行前请先下载模型文件；以下标定参数对应随仓 1280×720 样图（[`test_data/source.json`](../../test_data/source.json)）：

```python
from pathlib import Path
import cv2

from samples.vision.dstereo.runtime.python.depth import DStereoEstimator

model_path = Path("samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm")
left = cv2.imread("samples/vision/dstereo/test_data/left.png", cv2.IMREAD_COLOR)
right = cv2.imread("samples/vision/dstereo/test_data/right.png", cv2.IMREAD_COLOR)

estimator = DStereoEstimator(model_path, target="s100", variant="v3.1")
try:
    disparity, depth = estimator.predict(
        left, right, fx=507.53142614849384, baseline=0.06554171017544054
    )
finally:
    estimator.close()

print(disparity.shape, depth.shape if depth is not None else None)
```

建议在同一线程内复用 `DStereoEstimator` 实例并在退出时调用 `close()`；多线程并发请为每个线程创建独立实例。

<a id="stage-io"></a>
## 三阶段 I/O

| 阶段 | 输入 | 输出 | 核心处理 |
| --- | --- | --- | --- |
| `preprocess(left, right)` | 一致尺寸的 uint8 BGR `(H, W, 3)` 左右图 | `(tensors, (W, H))` | `INTER_LINEAR` 缩放至模型输入尺寸并打包为 NV12（X5 为 2 个打包输入，S 系列为 4 个拆分 Y/UV 输入） |
| `infer(tensors)` | 物理输入张量字典 | 语义输出字典（深拷贝） | 执行 BPU 推理并校验输出 shape/dtype/stride；忽略 `initdisp`/`initspx` 等辅助输出 |
| `postprocess(outputs, size, fx, baseline)` | 原始输出、原图尺寸、可选标定 | `(disparity, depth)` float32 `(H, W)` | 整数头按 SCALE 反量化；`v2.4`/`v2.7` 做 9 通道凸上采样融合，`v3.1` 直接取 `disp_pred`；负值置 0 并缩放回原图尺度 |
| `predict(left, right, fx, baseline)` | 左右 BGR 图与可选标定 | `(disparity, depth)` | 校验标定参数并顺序执行以上三个阶段 |

各变体输出头契约：

- **X5 `v2.7`**：`disp` `(1, 9, 88, 160)` int32（逐通道 SCALE）+ `spx` `(1, 9, 352, 640)` int16（SCALE）。
- **S100 / S600 `v2.4`**：`disp` `(1, 9, 104, 160)` + `spx` `(1, 9, 416, 640)`（float32）。
- **S100 / S600 `v3.1`**：单个 float32 `disp_pred`（S100 `(1, 320, 576)`，S600 `(1, 352, 640)`）。

<a id="troubleshooting"></a>
## 常见问题

| 现象 | 原因 | 处理方式 |
| --- | --- | --- |
| `Local board mismatch` / `Target mismatch` | `--target` 与当前板卡身份不一致 | 改用匹配当前板卡的 `--target` 或在对应板卡运行 |
| `Unsupported DStereo combination` | 所选平台/版本组合不在支持矩阵中 | 参见 [支持矩阵](../../README_cn.md#support-matrix) 选择 5 组受支持组合 |
| `Provide finite positive fx and baseline together` | 只传了 `--fx` 或 `--baseline` 之一，或值非正数 | 成对传入有限正数，或两者同时省略 |
| `Wrong model extension` | 模型后缀与目标平台格式不符 | X5 使用 `.bin`，S100/S600 使用 `.hbm` |
| `FileNotFoundError` | 尚未下载模型文件 | 先执行 `bash samples/vision/dstereo/model/download.sh --target <target> --variant <variant>` |
| `Expected matching nonempty uint8 BGR images` | 左右图尺寸不一致或解码失败 | 确认传入有效的等分辨率已校正 BGR 图像 |
