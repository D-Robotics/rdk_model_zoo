[English](README.md) | 简体中文

# MobileSAM Python Runtime

<a id="overview"></a>
## Python 推理

运行 MobileSAM 编码器与方框提示解码器，生成图片分割掩码。

<a id="directory"></a>
## 目录结构

```text
python/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── cli.py  # 参数、模型选择与结果交付
├── main.py  # 命令行入口：构造模型并调用 predict
├── pipeline.py  # 模型初始化与推理阶段
└── run.sh  # 运行示例
```

从 [main.py](main.py) 开始：入口构造 `MobileSAMPipeline.from_models` 并调用 `predict`。[pipeline.py](pipeline.py) 实现模型初始化及推理阶段；[cli.py](cli.py) 负责参数、模型选择和结果交付。模型初始化会加载 Runtime，应用可复用同一个实例执行多次预测。

<a id="environment"></a>
## 环境

使用 Python 3.10+、NumPy、OpenCV 和 PyYAML，以及目标板镜像提供的 `hbm_runtime`。`--list-models` 和显式目标板卡的 `--dry-run` 只解析清单与张量契约，不构造 SDK。

板端 SDK 应由匹配的系统镜像提供，不从无关主机环境安装 `hbm_runtime`。在仓库根目录检查必要依赖：

```bash
# cwd: 所选板卡上的仓库根目录
python3 -c "import numpy, cv2, yaml, hbm_runtime; print('runtime dependencies available')"
```

在板端 SDK 使用的 Python 环境安装依赖（`python3 -m pip install numpy opencv-python PyYAML`）。为编码器和解码器同时驻留预留内存。

<a id="usage"></a>
## 使用

在仓库根目录为检测到的板卡准备默认模型对，然后运行：

```bash
# cwd：仓库根目录；前置：默认模型对和匹配的板端 runtime
python3 samples/vision/mobile_sam/runtime/python/main.py
# 预期：退出码 0、stdout 有 JSON，并在指定路径生成 overlay 与二值 mask
```

完整指定模型对、box 和输出位置的 S100 命令如下：

```bash
python3 samples/vision/mobile_sam/runtime/python/main.py \
  --target s100 \
  --encoder-asset-id s:mobile_sam:nash-e/mobile_sam_image_encoder_norm_512x512_nashe.hbm \
  --decoder-asset-id s:mobile_sam:nash-e/mobile_sam_decoder_512_nashe.hbm \
  --encoder-model-path samples/vision/mobile_sam/model/nash-e/mobile_sam_image_encoder_norm_512x512_nashe.hbm \
  --decoder-model-path samples/vision/mobile_sam/model/nash-e/mobile_sam_decoder_512_nashe.hbm \
  --test-img samples/vision/mobile_sam/test_data/dogs.jpg \
  --img-save-path /absolute/mobile-overlay.jpg \
  --mask-save-path /absolute/mobile-mask.png \
  --box 185,120,380,445 --priority 0 --bpu-cores 0
```

`run.sh` 仅委托此 CLI，不会下载。box 使用缩放后 `512x512` 图像坐标。自定义模型路径必须配对对应的精确清单 asset ID。

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `--target` | choice | `auto` | `x5`、`s100`、`s100p` 或 `s600` |
| `--variant` | str | `published` | 原有模型使用 published；转换模型选择精确规格。 |
| `--encoder-asset-id` | string | `null` | 精确编码器清单 reference |
| `--decoder-asset-id` | string | `null` | 精确解码器清单 reference |
| `--encoder-model-path` | path | `null` | 外部编码器路径，必须有编码器 ID |
| `--decoder-model-path` | path | `null` | 外部解码器路径，必须有解码器 ID |
| `--test-img` | path | samples/vision/mobile_sam/test_data/dogs.jpg | BGR 输入图像 |
| `--img-save-path` | path | samples/vision/mobile_sam/test_data/mobile_sam_full_mask_result.jpg | 叠加图输出 |
| `--mask-save-path` | path | samples/vision/mobile_sam/test_data/mobile_sam_binary_mask_result.png | 二值掩码输出 |
| `--box` | `x1,y1,x2,y2` | `[185.0, 120.0, 380.0, 445.0]` | 512 图像坐标中的有序 box |
| `--priority` | integer | `0` | 运行时优先级 |
| `--bpu-cores` | integers | `null` | S 系列 core；省略时为 `[0]`；X5 拒绝此参数 |
| `--list-models` | flag | false | 不加载 SDK，仅列清单制品 |
| `--dry-run` | flag | false | 不加载 SDK，仅解析模型对和张量契约 |

<a id="results"></a>
## 结果

CLI 以 JSON 输出目标板卡、encoder/decoder asset ID、输入路径、掩码输出路径、选中掩码 index 和 IoU，并写入叠加图与 `512x512` 二值掩码。结果掩码和低分辨率掩码是 pipeline 结果的独立副本。

<a id="integration-example"></a>
## 集成示例

下面完整示例假设已准备 S100 模型对，并在安装 `hbm_runtime` 的板端执行：

```python
from pathlib import Path
import cv2

root = Path.cwd()
from samples.vision.mobile_sam.runtime.python.cli import resolve_selection
from samples.vision.mobile_sam.runtime.python.pipeline import MobileSAMPipeline

selection = resolve_selection("s100")
pipeline = MobileSAMPipeline.from_models(selection)
pipeline.set_scheduling_params(priority=0, bpu_cores=[0])
image = cv2.imread(str(root / "samples/vision/mobile_sam/test_data/dogs.jpg"), cv2.IMREAD_COLOR)
if image is None:
    raise FileNotFoundError("test_data/dogs.jpg")
result = pipeline.predict(image, box=(185, 120, 380, 445))
assert result["mask"].shape == (512, 512)
```

<a id="stage-io"></a>
## 阶段 I/O

在 [pipeline.py](pipeline.py) 中，`predict(image, box=...)` 先调用 `encode_image`，再调用 `decode_masks`。如果某一步失败，流程立即停止，`StageError` 会指出出错的阶段。

**`MobileSAMEncoder`**

1. `preprocess` 校验 BGR HWC 图像，将其转为 RGB 并缩放至 512x512，再用 float32 按 ImageNet 均值和标准差归一化各 RGB 通道。返回值包含内存连续的 NCHW 张量和不可变的图像尺寸信息。
2. `infer` 运行编码器，按模型元数据校验原生嵌入特征。
3. `postprocess` 将嵌入特征复制为独立的 float32 数组。

**`MobileSAMDecoder`**

1. `preprocess` 复制嵌入特征并记录本次调用的输入信息。提示框使用缩放至 512x512 后的图像坐标。框张量的形状取决于模型元数据，S 系列为 `[1,4]`，X5 为 `[1,4]` 或 `[1,4,1,1]`。
2. `infer` 按原生数据类型返回 `low_res_masks` 和 `iou_predictions`。
3. `postprocess` 将两个输出复制为 float32 数组，选出预测 IoU 最高的候选掩码，用双线性插值将其 logits 缩放到 `512x512`。满足 logits `> 0` 的像素构成前景。

运行时从模型元数据读取张量名称和输出尺寸。

| 绑定输出 | X5 | S100 / S100P / S600 |
| --- | --- | --- |
| Encoder 嵌入特征 | `[1,256,32,32]` | `[1,256,32,32]` |
| Decoder masks | `[1,3,128,128]` | `[1,3,H,W]`；正数 H/W 从实际元数据读取 |
| Decoder IoU | `[1,3,1,1]` | 按实际元数据为 `[1,3]` 或 `[1,3,1,1]` |

原生输出必须与模型元数据完全一致，支持 `float16`、`float32`、`int8`、`uint8`、`int16` 和 `int32`。两个阶段都将输出转换为 float32，不做反量化。

- `mask` 是独立的布尔数组，形状为 `[512,512]`。PNG 中的 0 表示 false，255 表示 true。
- `iou` 是模型预测的掩码质量分数（float）。测量数据集精度需要真实标注的掩码。
- `mask_index` 是选中掩码的索引（整数 0–2）。
- `low_res_masks` 保存全部三个候选掩码的 logits，形状为 `[1,3,H,W]`，类型为 float32，数据独立存储。

并发推理时，请为每个线程单独创建模型实例。

<a id="troubleshooting"></a>
## 故障排查

- 模型缺失：执行显式模型准备命令并确认两个路径。
- 自定义路径被拒绝：提供对应阶段的精确 asset ID。
- X5 core 错误：省略 `--bpu-cores`，X5 不支持此选择。
- box 无效：传入四个有限、递增且位于 `[0,512]` 的坐标。
- 形状不匹配：检查 `--dry-run` 和运行时元数据，不从文件名猜尺寸。
- 板卡身份或 SDK 错误：确认目标板卡与匹配的 `hbm_runtime` 镜像。

CLI 参数声明（含 box 解析）、model-free 的 `--list-models`/`--dry-run` 模式、图像读取与 overlay/mask 写入位于 [cli.py](cli.py)；`main.py` 负责解析、构造 pipeline 并调用 `predict`。
