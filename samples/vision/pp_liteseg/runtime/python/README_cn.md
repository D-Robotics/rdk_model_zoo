[English](README.md) | 简体中文

# PP-LiteSeg Python 运行时

<a id="overview"></a>
## Python 推理

使用 PP-LiteSeg 生成 Cityscapes 19 类分割图。

<a id="directory"></a>
## 目录结构

```text
python/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── cli.py  # 参数、模型选择与结果交付
├── main.py  # 命令行入口：构造模型并调用 predict
├── pp_liteseg.py  # 模型初始化与推理阶段
└── run.sh  # 运行示例
```

`main.py` 构造模型并调用 `predict`；`cli.py` 负责参数、模型选择及图片/报告保存；任务文件包含模型阶段，通用图片读取调用 `utils.py_utils.image.read_bgr_image`。

从 [main.py](main.py) 开始：入口构造 `PPLiteSegSegmenter` 并调用 `predict`。[pp_liteseg.py](pp_liteseg.py) 实现模型初始化及推理阶段；[cli.py](cli.py) 负责参数、模型选择和结果交付。模型初始化会加载 Runtime，应用可复用同一个实例执行多次预测。

<a id="environment"></a>
## 环境

RDK X5 OS 3.5.0+、Python 3.10+、板端提供的 hbm_runtime。在仓库根执行 `python3 -m pip install numpy opencv-python PyYAML` 安装通用依赖；不要安装来源不明的同名 SDK 包。主机 help/list/dry-run 不需要 SDK 或模型。

<a id="usage"></a>
## 使用

```bash
# cwd: repository root; prepare explicitly, then run on RDK X5
bash samples/vision/pp_liteseg/model/download.sh --target x5
python3 samples/vision/pp_liteseg/runtime/python/main.py
# Host-only inspection, no SDK/model/download required:
python3 samples/vision/pp_liteseg/runtime/python/main.py --dry-run --target x5
```

```bash
# cwd: repository root; custom paths, same explicitly prepared asset
python3 samples/vision/pp_liteseg/runtime/python/main.py --target x5 --test-img samples/vision/pp_liteseg/test_data/test.jpg --output outputs/pp_liteseg/custom.png --alpha 0.4
```

成功返回 0，校验或加载错误返回 2。run.sh 转发相同参数并将 cwd 设为仓库根；推理不触发下载。

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | choice | `auto` | auto 解析为 x5，实际执行检查板身份 |
| `--variant` | str | `null` | 选择精确转换规格；省略时保留原有默认模型。 |
| `--asset-id` | str | `None` | 精确发布身份 |
| `--model-path` | Path | `None` | 默认使用所选清单的 BIN/HBM，外部路径须提供 asset-id |
| `--test-img` | Path | `samples/vision/pp_liteseg/test_data/street.png` | 按示例位置解析的绝对默认路径 |
| `--output` | Path | `outputs/pp_liteseg/result.jpg` | 三面板图像 |
| `--mask-save-path` | Path | `outputs/pp_liteseg/labels.npy` | int32 类别数组，必须使用.npy 扩展名 |
| `--report-path` | Path | `outputs/pp_liteseg/result.json` | JSON 记录 |
| `--alpha` | float | `0.55` | 叠加权重，范围 [0,1] |
| `--input-width` | int | `1024` | 固定编译宽度 |
| `--input-height` | int | `512` | 固定编译高度 |
| `--priority` | int | `None` | 0..255；省略则保留 SDK 默认值 |
| `--bpu-cores` | int list | `None` | 非负 SDK 核心索引；省略则保留默认值 |
| `--list-models` | flag | `false` | 仅列出清单 |
| `--dry-run` | flag | `false` | 仅解析选择，与 list-models 互斥 |

`--help` / `-h` 打印帮助。输出路径相对于 cwd，已有输出会被替换。dry-run 检查选择和 CLI 配置，不校验制品字节、实际元数据或板端兼容性。

<a id="results"></a>
## 结果

- **可视化输出**：3078×548 图像包含原图、叠加图与分割图三个 1024×512 面板、分隔条及 36 像素标题栏；`labels.npy` 保存 512×1024 `int32` 类别图（0..18）。
- **JSON 报告字段**：记录 `target`、`asset_id`、`model_path`、`input_path`、`publisher_sha256`、`runtime_version`、`metadata`、`class_ids`、`class_names`、`mask_shape`、`output_shape`、`output` 和 `mask_save_path`（不含置信度、原图尺寸掩码、延迟或 mIoU）。

<a id="integration-example"></a>
## 集成示例

```python
# cwd: repository root; on X5 after explicit model preparation
import cv2
from samples.vision.pp_liteseg.runtime.python.cli import resolve_selection, SAMPLE_DIR
from samples.vision.pp_liteseg.runtime.python.pp_liteseg import PPLiteSegSegmenter

image = cv2.imread(str(SAMPLE_DIR / "test_data/street.png"))
selection = resolve_selection("x5")
task = PPLiteSegSegmenter(selection)
prepared = task.preprocess(image)
raw = task.infer(prepared.tensors)
mask = task.postprocess(raw)
mask_again = task.predict(image)
print(mask.shape, mask.dtype)  # (512, 1024), int32
```

模型类初始化 Runtime，并实现预处理、推理、后处理和 `predict`。并发处理时为每个工作线程创建独立模型实例。

<a id="stage-io"></a>
## 阶段 I/O

- **`preprocess`**：接收非空 HWC BGR `uint8`，以 `INTER_LINEAR` 拉伸至 1024×512；X5 打包为连续 NV12 `uint8 (768,1024)`，S 系列转为归一化 RGB `float32 (1,3,512,1024)`，并在上下文中记录原图尺寸。
- **`infer`**：X5 原样返回 `int32 (1,512,1024,1)` 类别图，S 系列返回 19 类 `float32` logits。
- **`postprocess`**：X5 校验类别 0..18 并返回独立内存的 `int32 (512,1024)`；S 系列沿类别轴执行一次 argmax，不恢复原图尺寸。
- **元数据校验**：X5 绑定接受 NV12 逻辑 NCHW/NHWC 或物理 packed 元数据，拒绝 logits、错误 dtype 或不匹配尺寸。

<a id="troubleshooting"></a>
## 故障排查

缺少 BIN：先显式准备。缺少 SDK：使用 X5 板端镜像，在匹配板卡上运行推理。S 系列无制品，不能回退至 X5。输出元数据不匹配：检查实际部署图，不要给已经解码的类别图再加 argmax。保持 1024×512 几何。图片缺失：使用随附的 street.png，不是 street.jpg。外部文件须提供精确 asset-id，并独立保留文件来参考记录。

## S100 / S100P / S600 logits 版本

- **权重与输入**：`stdc1-cityscapes-1024x512-logits-int16-cpuptq-o1-20261104` 基于 PaddleSeg 官方 STDC1 Cityscapes 权重，输入为归一化 RGB `float32` NCHW `(1,3,512,1024)`（`RGB/255`，均值 `0.5`，标准差 `0.5`）。
- **输出与选择**：HBM 输出 19 类浮点 logits，Python 运行时执行一次 CPU argmax；须显式指定 `--variant` 或精确 `--asset-id`。现有 X5 默认行为保持不变。

```bash
python3 samples/vision/pp_liteseg/model/download.py --target s100 --variant stdc1-cityscapes-1024x512-logits-int16-cpuptq-o1-20261104
python3 samples/vision/pp_liteseg/runtime/python/main.py --target s100 --variant stdc1-cityscapes-1024x512-logits-int16-cpuptq-o1-20261104 --test-img /path/to/street.png
```

指定外部 `--model-path` 前，先通过 `--list-models` 获取精确资产 ID。S100P、S600 使用各自 target 和 HBM。板端功能、Cityscapes 精度、Runtime 1/2 并发、C++ 1/2 流仍未实测；编译器估算和源模型主机校验属于转换证据。详见 `conversion/converted_targets_20261103.json` 与 `conversion/source_export_20261104.json`。
