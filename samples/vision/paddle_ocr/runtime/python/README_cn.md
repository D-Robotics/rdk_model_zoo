[English](README.md) | 简体中文

# PaddleOCR Python 运行时

<a id="overview"></a>
## Python 推理

使用两阶段 PaddleOCR 流水线检测文字区域并识别文本。

<a id="directory"></a>
## 目录结构

```text
python/
├── backend.py        # 校验张量，首次推理时加载 SDK 和模型
├── cli.py            # 解析参数、选择模型、展示结果
├── contracts.py      # 模型对、张量规格和词典
├── main.py           # 创建 OCRPipeline 并调用 predict
├── ocr.py            # 检测、裁剪、识别和 CTC 解码
├── preprocess_v3.py  # S 系列 PP-OCRv3 共用的 BGR 预处理
└── run.sh            # 转发命令行参数
```

<a id="environment"></a>
## 环境

- 板卡镜像需提供与目标板匹配的 `hbm_runtime`。X5 使用 `.bin`，S 系列使用 `.hbm`。
- 使用 Python 3.10 或更高版本。主机预览只需 PyYAML。板端推理还需要 NumPy、OpenCV 和用于轮廓扩张的 pyclipper。
- 按[模型准备](../../model/README_cn.md#preparation)下载配套模型。下文命令均在仓库根目录执行。

若 Python 环境缺少依赖，可执行以下命令。

```bash
python3 -m pip install numpy opencv-python PyYAML pyclipper
```

<a id="usage"></a>
## 用法

检查模式（无需 SDK 与模型；成功：退出码 0）：

```bash
python3 samples/vision/paddle_ocr/runtime/python/main.py --help
python3 samples/vision/paddle_ocr/runtime/python/main.py --list-models --target auto
python3 samples/vision/paddle_ocr/runtime/python/main.py --dry-run --target x5
```

按[模型准备](../../model/README_cn.md#preparation)将默认模型下载到示例目录后，在板卡上运行 `bash samples/vision/paddle_ocr/runtime/python/run.sh` 即可自动选择目标和测试图。

若已将 X5 模型下载到 `/tmp/rdk-models`，以下命令会输出并保存 JSON。

```bash
python3 samples/vision/paddle_ocr/runtime/python/main.py \
  --target x5 \
  --det-asset-id x5:paddleocr:en_PP-OCRv3_det_640x640_nv12.bin \
  --rec-asset-id x5:paddleocr:en_PP-OCRv3_rec_48x320_rgb.bin \
  --det-model-path /tmp/rdk-models/en_PP-OCRv3_det_640x640_nv12.bin \
  --rec-model-path /tmp/rdk-models/en_PP-OCRv3_rec_48x320_rgb.bin \
  --test-img samples/vision/paddle_ocr/test_data/x5/paddleocr_test.jpg \
  --output-format json \
  --json-output /tmp/paddleocr-x5.json
```

完整 S100 推理（目标板卡、引用、路径、测试图作为一个整体一起切换）：

```bash
python3 samples/vision/paddle_ocr/runtime/python/main.py \
  --target s100 \
  --det-asset-id s:paddle_ocr:s100/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm \
  --rec-asset-id s:paddle_ocr:s100/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm \
  --det-model-path /opt/hobot/model/s100/basic/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm \
  --rec-model-path /opt/hobot/model/s100/basic/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm \
  --test-img samples/vision/paddle_ocr/test_data/s100/gt_2322.jpg \
  --output-format json
```

自定义路径需要同时指定两个模型 ID 和两个文件路径。入口会检查板卡与模型元数据。即使 SDK 元数据带有量化描述符，运行时也直接使用 float32 输出。

<a id="parameters"></a>
## 参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--target` | choice | auto | 执行目标：`auto`、`x5`、`s100`、`s100p`、`s600`；真实执行要求与探测硬件精确匹配 |
| `--det-asset-id` | string | null | 检测器完整引用 `group:sample:filename`，来自 `--list-models` |
| `--rec-asset-id` | string | null | 同一模型对的识别器完整引用 |
| `--det-model-path` | string | null | 本地检测模型，默认使用 `model/` 下的清单路径 |
| `--rec-model-path` | string | null | 已存在的本地识别器制品；须与检测器路径成对提供 |
| `--vocabulary-path` | string | null | 可选的 S100 词典替换；仅在命中记录摘要时接受 |
| `--test-img` | string | null | BGR 输入图像；缺省时使用所解析模型对的测试图 |
| `--output-format` | choice | text | `text` 或 `json` 结果渲染 |
| `--json-output` | string | null | 同时把 JSON 推理结果写入该路径 |
| `--priority` | int | 0 | 运行时调度优先级（0-255） |
| `--bpu-cores` | int list | [0] | 运行时 BPU 核心索引 |
| `--model-dir` | string | null | 显式 `--prepare` 操作的目标目录 |
| `--list-models` | flag | false | 无 SDK、OpenCV、pyclipper 列出清单支撑的模型对 |
| `--dry-run` | flag | false | 解析模型对并打印静态契约，不加载模型 |
| `--prepare` | flag | false | 显式取回所选清单资产到本地路径 |

`--list-models`、`--dry-run`、`--prepare` 互斥。

<a id="results"></a>
## 结果

文本模式逐行打印识别结果及其四边形框。JSON 包含 `target`、`image_shape`、`detector_asset`、`recognizer_asset` 和按检测顺序对齐的 `boxes`、`texts`。`--json-output` 可将相同内容写入文件。

框坐标使用原图像素。检测结果为空时跳过识别，返回两个空列表。参见[示例输出](../../README_cn.md#expected-results)。

<a id="integration-example"></a>
## 集成示例

按模型指南准备 S100 PP-OCRv6 模型对后，在 S100 板卡的仓库根目录运行以下示例。

```python
import cv2

from samples.vision.paddle_ocr.runtime.python.cli import resolve_pair
from samples.vision.paddle_ocr.runtime.python.ocr import OCRPipeline

pair = resolve_pair("s100")
pipeline = OCRPipeline.from_models(pair, priority=0, bpu_cores=[0])
image = cv2.imread("samples/vision/paddle_ocr/test_data/s100/gt_2322.jpg")
result = pipeline.predict(image)
print(result.texts)
```

`OCRPipeline.from_models` 创建两个可复用的阶段实例。各阶段首次推理时才加载模型、校验元数据并设置调度参数。

<a id="stage-io"></a>
## 阶段 I/O

如需查看中间结果，可将上例中从 `result =` 开始的两行替换为以下代码。

```python
detector = pipeline.detector
recognizer = pipeline.recognizer
prepared = detector.preprocess(image)
scores = detector.infer(prepared)
regions = detector.postprocess(scores, prepared.image)
for crop in regions.crops:
    inputs = recognizer.preprocess(crop)
    outputs = recognizer.infer(inputs)
    print(recognizer.postprocess(outputs))
```

| 方法 | 输入 | 输出 |
| --- | --- | --- |
| `detector.preprocess` | BGR uint8 图像 | 原图和 640×640 输入张量，格式见下文 |
| `detector.infer` | `DetectionInput` | F32 分数图 `[1,1,640,640]` |
| `detector.postprocess` | 分数图和本次调用的原图 | 按 `0.5` 阈值提取轮廓，返回原图坐标框及校正后的裁剪图 |
| `recognizer.preprocess` | 单张 BGR 裁剪图 | F32 NCHW `[1,3,48,320]` |
| `recognizer.infer` | 识别输入张量 | X5 为 `[1,40,97,1]`，S 系列 v3 为 `[1,40,97]`，v6 为 `[1,40,18710]` |
| `recognizer.postprocess` | F32 序列分数 | CTC 贪心解码得到的字符串 |

- X5 检测器使用 packed NV12 `[1,960,640,1]`，S100 v6 使用分离的 Y `[1,640,640,1]` 和 UV `[1,320,320,2]`。两者的识别输入均为 RGB `[0,1]`。
- S 系列 v3 使用归一化 BGR。检测输入为 F32 `[1,3,640,640]`，识别输入按比例缩放到高 48，归一化到 `[-1,1]` 后在右侧补零。

两个阶段均可调用 `predict` 完成上述三步。检测器保留本次调用的原图引用，裁剪前请勿修改图像。返回的框和裁剪图可独立保存。

<a id="troubleshooting"></a>
## 故障排查

- **模型不匹配**。用 `--list-models` 核对同一组 ID，再用 `--dry-run` 检查路径和张量规格。
- **缺少模型**。运行 [download.sh](../../model/download.sh) 下载所选模型对。
- **缺少 pyclipper**。在板卡 Python 环境执行 `python3 -m pip install pyclipper`。
- **识别乱码**。PP-OCRv3 使用固定英文字符表，PP-OCRv6 使用随仓词典。识别失败时错误信息包含裁剪序号。
