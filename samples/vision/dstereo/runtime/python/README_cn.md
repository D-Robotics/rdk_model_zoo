[English](README.md) | 简体中文

# Python 运行 — DStereo

<a id="overview"></a>
## Python 推理

在 RDK X5、S100 与 S600 上，从已校正的左右目图像估计原图分辨率的视差，并可选择输出米制深度。[`DStereoEstimator`](depth.py) 为选定的 target/variant 持有经过校验的 SDK 会话，并提供可读的 `preprocess → infer → postprocess` 链路。在已实测的 S600 `v3.1` 环境中，运行时不会改动 `HB_DNN_USER_DEFINED_L2M_SIZES`，该变量未设置时仍可正常运行，不强制要求手工配置 L2M；`report.json` 会记录实际捕获的环境变量值。

<a id="directory"></a>
## 目录结构

```text
python/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── cli.py  # 参数解析、模型选择、着色与结果写入
├── depth.py  # DStereoEstimator、张量绑定、融合与深度换算
├── main.py  # 命令行入口：解析、读图、推理与保存
└── run.sh  # 将仓库根目录加入 PYTHONPATH 的启动脚本
```

[`main.py`](main.py) 保持轻薄：解析参数、读取左右目 BGR 图像、构造 [`DStereoEstimator`](depth.py)、调用 `predict`，并在 `finally` 中关闭估计器。[`cli.py`](cli.py) 负责参数解析、模型解析、标定校验、Turbo 预览以及 NPY/PNG/JSON 写入。

<a id="environment"></a>
## 环境

- 板卡：RDK X5（RDK OS ≥ 3.5.0；实测 `x5-8g`，Ubuntu 22.04.5，hobot-dnn 3.0.4 / DNN Runtime 1.24.5）、RDK S100（实测 Ubuntu 22.04.5，hobot-dnn 4.0.5 / DNN Runtime 3.13.6）或 RDK S600（实测 `s600-64g`，RDK OS V5.1.0，hobot-dnn 5.1.0 / DNN Runtime 3.13.6）。不支持 RDK S100P。
- Python：系统 Python 3.10；运行时依赖为 NumPy 与 OpenCV。模型下载脚本使用 Python 标准库与仓库公共工具。
- 在目标板卡上使用系统镜像提供的 `hbm_runtime` 执行推理；`hbm_runtime` 仅存在于板端镜像，由公共运行时模块惰性导入。主机上的列表与 dry-run 不需要板端 SDK。

<a id="usage"></a>
## 使用

在仓库根目录先准备匹配制品（见[模型准备](../../model/README_cn.md)），然后使用零额外参数或显式选择运行：

```bash
# cwd：仓库根目录
python3 samples/vision/dstereo/runtime/python/main.py
# 输出：退出码 0；按检测到的板卡与其 auto 版本（x5 -> v2.7，s100/s600 -> v3.1）
# 写入 dstereo-results/

# cwd：仓库根目录
python3 samples/vision/dstereo/runtime/python/main.py --target s100 --variant v3.1 \
  --output-dir dstereo-results \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# 输出：退出码 0；写入 disparity.npy、disparity_color.png、depth_m.npy、depth_mm.png、report.json
```

`--variant auto`（默认）在 X5 上解析为 `v2.7`，在 S100/S600 上解析为 `v3.1`。`--fx` 与 `--baseline` 为可选参数，必须同时提供且均为有限正数；省略时只写视差结果。默认输入为内置已校正左右图。在无板卡、无制品的主机上，可不加载 SDK 检查矩阵与选择：

```bash
# cwd：仓库根目录
python3 samples/vision/dstereo/runtime/python/main.py --list-models
python3 samples/vision/dstereo/runtime/python/main.py --target s100 --variant v3.1 --dry-run
# 输出：JSON 矩阵或解析后的选择；退出码 0，不加载 SDK
```

便捷脚本 `bash samples/vision/dstereo/runtime/python/run.sh <args>` 会设置指向仓库根目录的 `PYTHONPATH`，并将全部参数转发给 `main.py`。

<a id="parameters"></a>
## 参数

下表全部参数由 [`cli.py`](cli.py) 的 `build_parser` 定义，默认值与 parser 逐字一致。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | str | `auto` | 执行板卡：`auto`、`x5`、`s100` 或 `s600`；执行时必须与本机板卡身份一致 |
| `--variant` | str | `auto` | 计算图版本：`auto`、`v2.4`、`v2.7` 或 `v3.1`；`auto` 将 `x5` 映射为 `v2.7`，将 `s100`/`s600` 映射为 `v3.1` |
| `--model` | Path | `null` | 编译后的 BIN 或 HBM；省略时解析为 `samples/vision/dstereo/model/<所选文件名>`，扩展名必须匹配矩阵格式 |
| `--left` | Path | `samples/vision/dstereo/test_data/left.png` | 已校正左目图像，按 uint8 BGR 读取 |
| `--right` | Path | `samples/vision/dstereo/test_data/right.png` | 与左目几何一致的已校正右目图像 |
| `--output-dir` | Path | `dstereo-results` | 结果文件目录；不存在时创建 |
| `--fx` | float | `null` | 原图坐标系下的校正焦距（像素）；必须与 `--baseline` 同时提供 |
| `--baseline` | float | `null` | 双目基线（米）；必须与 `--fx` 同时提供 |
| `--vis-max-disp` | float | `null` | 视差彩色显示的正数最大值（原图像素）；默认取当前帧最大值 |
| `--dry-run` | flag | `false` | 仅解析选择并打印 JSON 元数据，不推理 |
| `--list-models` | flag | `false` | 打印受支持矩阵 JSON 并退出 |

`x5 + v2.4`、`x5 + v3.1`、`s100/s600 + v2.7`、`v3.2`、`s100p` 及未知 target/variant 会在选择阶段报错。模型扩展名必须与所选矩阵行一致（X5 为 `.bin`，S100/S600 为 `.hbm`）。

<a id="results"></a>
## 结果

CLI 在 `--output-dir` 下写入以下文件：

| 文件 | 格式与含义 |
| --- | --- |
| `disparity.npy` | float32 `(H, W)` 原图像素视差；无效或负值像素为 `0` |
| `disparity_color.png` | 正视差的 Turbo 彩色预览；视差 `<= 0` 的像素为黑色 |
| `depth_m.npy` | 同时提供 `--fx` 与 `--baseline` 时的可选 float32 `(H, W)` 深度（米） |
| `depth_mm.png` | 可选 uint16 深度（毫米），裁剪到 `0..65535` |
| `report.json` | 包含 `target`、`variant`、`fx`、`baseline`、模型 `sha256` 与实际捕获的 `HB_DNN_USER_DEFINED_L2M_SIZES` |

`depth_m` 在视差为正处按 `fx * baseline / disparity` 计算，其余位置为 `0`。极小的正视差会产生非常大的深度长尾：`depth_m.npy` 保留原始 float32 数值，而 `depth_mm.png` 裁剪到 `0..65535` mm（65.535 m）。视差与深度均使用原图校正几何，而不是模型输出分辨率。本 CLI 不执行延迟或精度测量。

<a id="integration-example"></a>
## 集成示例

前置：已按 [model/README_cn.md](../../model/README_cn.md) 准备制品，可导入 OpenCV 与 NumPy，并运行在匹配所选 target 的板卡上。下方标定常量与内置 1280×720 测试图对应的 [`test_data/source.json`](../../test_data/source.json) 一致。

```python
from pathlib import Path

import cv2

from samples.vision.dstereo.runtime.python.depth import DStereoEstimator

model_path = Path("samples/vision/dstereo/model/S100_DStereoV3.1.0_320x576_mix.hbm")
left_path = Path("samples/vision/dstereo/test_data/left.png")
right_path = Path("samples/vision/dstereo/test_data/right.png")
fx = 507.53142614849384
baseline = 0.06554171017544054

left = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
right = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
if left is None or right is None:
    raise FileNotFoundError(f"Could not read {left_path} or {right_path}")

estimator = DStereoEstimator(model_path, target="s100", variant="v3.1")
try:
    disparity, depth = estimator.predict(left, right, fx=fx, baseline=baseline)
finally:
    estimator.close()

print(disparity.shape, depth.shape if depth is not None else None)
```

同一板卡与模型连续推理时复用同一个估计器，结束时关闭。对同一估计器的并发调用需由调用方串行化，或为每个工作线程创建独立估计器。

<a id="stage-io"></a>
## 三阶段 I/O

- `preprocess(left, right)`：尺寸一致的非空 uint8 BGR `H×W×3` 图像 → `(tensors, size)`，其中 `size` 为原图 `(width, height)`。两幅图像按矩阵 `input_size` 用 OpenCV `INTER_LINEAR` 拉伸缩放并转换为 NV12 uint8 平面。5 个制品均使用 NV12 输入：X5 `v2.7`（`640×352`）接收每目一个打包张量的双输入 `infra1`、`infra2`；S100/S600 `v2.4`（`640×416`）接收 4 个拆分 Y/UV 输入 `infra1_y`、`infra1_uv`、`infra2_y`、`infra2_uv`；S100/S600 `v3.1`（S100 `504×280`，S600 `560×308`）接收 4 个拆分 Y/UV 输入 `img1_y`、`img1_uv`、`img2_y`、`img2_uv`。拆分输入为 Y `(1, H, W, 1)` 与交错 UV `(1, H/2, W/2, 2)`。张量名称、shape、dtype 与量化元数据均与 SDK 计算图校验。
- `infer(tensors)`：具名物理张量映射 → 以语义输出名为键的独立原始数组字典。X5 `v2.7` 返回 `disp` `(1, 9, 88, 160)`（int32，逐通道 SCALE 元数据）与 `spx` `(1, 9, 352, 640)`（int16，SCALE 元数据）。S100/S600 `v2.4` 返回 `disp` `(1, 9, 104, 160)` 与 `spx` `(1, 9, 416, 640)`，均为未量化 float32；S100 的 `initdisp` 与 `initspx` 辅助输出由运行时忽略。S100/S600 `v3.1` 返回单个未量化 float32 `disp_pred` 平面，S100 为 `(1, 320, 576)`，S600 为 `(1, 352, 640)`。整数输出在此保留量化后的原始值，在 `postprocess` 中反量化；float32 输出本身未量化。使用前会校验输出步幅与容量；非语义头的辅助输出不会返回。
- `postprocess(outputs, size, fx=None, baseline=None)`：原始输出 + 原图尺寸 + 可选标定 → 原图尺寸的 float32 `(disparity, depth)`。整数输出按其校验后的 SCALE 元数据反量化。`v2.4` 与 `v2.7` 都用九通道加权凸上采样（`numpy.einsum`）融合 9 个粗分辨率候选视差与全分辨率权重；`v3.1` 直接使用单个 `disp_pred` 平面。负视差先截断为 0，再线性插值到原图尺寸，并按 `source_width / plane_width` 缩放视差。深度在视差为正处为 `fx * baseline / disparity`，否则为 `0`；未提供标定时 `depth` 为 `None`。
- `predict(left, right, fx=None, baseline=None)`：校验标定参数对，并依次组合一次 `preprocess → infer → postprocess`。

<a id="troubleshooting"></a>
## 故障排查

| 现象 | 原因 | 处置 |
| --- | --- | --- |
| `Local board mismatch`、`Target mismatch: requested s100, detected x5.` 或 `Local execution requires recognized board identity; an explicit target is not hardware evidence.` | 未从真实板卡解析 target，或与检测到的板卡不一致 | 在匹配的板卡上运行，或选择正确 `--target` |
| `Unsupported DStereo combination s100p v2.7` | 不支持的 target 或组合（`x5 + v2.4`、`x5 + v3.1`、`s100/s600 + v2.7`、`s100p`、`v3.2`） | 使用[支持矩阵](../../README_cn.md#support-matrix)中的 5 组组合之一 |
| `Provide finite positive fx and baseline together` 或 `error: Invalid visualization range` | 只提供了 `--fx`/`--baseline` 之一、标定值非有限/非正，或 `--vis-max-disp` 非正 | 同时提供有限正数，或两者都省略；传入正数 `--vis-max-disp` |
| `Expected matching nonempty uint8 BGR images` | 左右图尺寸不一致或不是三通道 uint8 | 使用几何一致的已校正左右图 |
| `Wrong model extension` | `--model` 后缀与所选制品格式不符 | X5 使用 `.bin`，S100/S600 使用 `.hbm` |
| 抛出 `FileNotFoundError` 并打印模型路径 | 制品尚未准备 | 按[模型准备](../../model/README_cn.md)执行 `bash samples/vision/dstereo/model/download.sh --target <target> --variant <variant>`，或用 `--model` 指定已有文件 |
| `Unexpected output names or shapes`、`Missing or ambiguous input ...` 或 `Expected packed X5 or split S NV12 inputs` | 制品元数据与所选矩阵行不匹配 | 核对 target/variant 组合以及编译计算图是否符合 `variants.json`，并校验制品 SHA-256 |
| `download.sh` 报 `error: SHA-256 mismatch for ...` 或 `error: Size mismatch for ...` | 下载不完整、文件损坏或制品与发布的记录不一致 | 删除文件后重新下载（或使用 `--force`），并与[模型准备](../../model/README_cn.md)中的摘要核对 |
| `download.sh` 报 `error: Unsupported target 's100p' ...` 或 `error: Unsupported DStereo combination ...` | 选择了不支持的 target/variant | 选择 5 组受支持组合之一 |
| `report.json` 中的 `HB_DNN_USER_DEFINED_L2M_SIZES` 与默认不同 | 调用方显式设置了该环境变量；运行时不会自动设置 | 使用已验证的默认配置时清除该变量，或在部署环境中记录有意的覆盖值 |
