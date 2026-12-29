[English](README.md) | 简体中文

# YOLOv5 Python 运行时

<a id="overview"></a>
## Python 推理

按 X5 或 S 模型协议运行 YOLOv5 目标检测。`YOLOv5Task` 加载所选 Runtime，提供完整的前处理、推理与后处理流程。

- Python 检测默认在 X5 使用 `n-v7.0`，在 S100/S600 使用 `x-672`。S100P 需显式指定转换规格。
- `s-v2.0-native-20261102` 和 `n-v7.0-native-20261102` 各有独立的文件名与清单条目。两者均用最近邻插值直接拉伸至 640×640，输出三个 NHWC float32 检测头。
- S 系列转换模型使用 Python，直接读取 float32 输出，无需反量化。C++ 检测器使用 672×672 输入与 S32 输出。

YOLOv5 v7.0 实例分割使用独立的 `YOLOv5Segmentation` 类，可适配 X5、S100、S100P、S600。n/s/m/l/x 五个分割规格均可按[模型说明](../../model/README_cn.md#segment-preparation)下载。

<a id="directory"></a>
## 目录结构

```text
python/
├── spec.py  # 模型选择、锚框与步长
├── cli.py  # 参数、列表/dry-run 与结果渲染
├── detection.py  # 张量契约、Runner、解码数学与模型阶段
├── segmentation.py  # v7.0 anchor 与 prototype 掩码流程
├── main.py  # 命令行入口：构造模型并调用 predict
└── run.sh  # 定位 Python 入口并转发参数
```

<a id="environment"></a>
## 环境

- 主机需要 Python 3、NumPy 和 OpenCV；板端还需要匹配的 `hbm_runtime`。S 后处理使用元数据中的量化描述，CPU 检查还需要示例列出的依赖。
- `--help`、`--list-models` 和显式目标板卡的 `--dry-run` 不加载 SDK、不下载模型、不读取板卡身份。
- X5 绑定一个 packed uint8 NV12 张量 `(640*640*3/2,)`；S 的 `x-672` 绑定 Y `(1,672,672,1)` 与 UV `(1,336,336,2)`。

<a id="usage"></a>
## 使用

在仓库根目录按 `model/README_cn.md` 显式准备模型后运行：

```bash
python3 -m samples.vision.yolov5.runtime.python.main --target x5 --variant n-v7.0
```

命令写出 `samples/vision/yolov5/test_data/result_unified.jpg`，打印检测 JSON 数组，退出码 `0` 表示成功。自定义 S 命令如下：

```bash
python3 -m samples.vision.yolov5.runtime.python.main \
  --target s100 --variant x-672 \
  --asset-id s:yolov5:s100/yolov5x_672x672_nv12.hbm \
  --model-path samples/vision/yolov5/model/s100/yolov5x_672x672_nv12.hbm \
  --test-img samples/vision/yolov5/test_data/kite.jpg
```

`bash samples/vision/yolov5/runtime/python/run.sh --target x5 --variant n-v7.0` 等价。S 命令需要准备模型并在可识别 S100 板端执行。两个示例都可在准备好的板卡上按原样运行。

<a id="segmentation-usage"></a>
## 实例分割

按照[模型准备](../../model/README_cn.md)，将 X5 制品放入 `model/<target>/yolov5n-seg.bin`，S 系列放入 `model/<target>/yolov5n-seg.hbm`；其他尺寸将 n 替换为 s、m、l 或 x。在仓库根目录运行：

```bash
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target x5 --variant n-v7.0 --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target x5 --variant n-v7.0
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target s100 --variant n-v7.0 --model-path samples/vision/yolov5/model/s100/yolov5n-seg.hbm
```

- `--list-models --task segment` 列出四板五种规格的下载地址和路径；自定义制品通过 `--model-path` 指定，无需 asset ID。
- 各板均采用 640×640 居中 letterbox、填充值 114。X5 使用 packed NV12；S 使用 Y `(1,640,640,1)` 与 UV `(1,320,320,2)` 分离平面。
- 三个 packed head 为 NHWC `(1,80,80,351)`、`(1,40,40,351)`、`(1,20,20,351)`，prototype 为 `(1,160,160,32)`。X5 输出元数据可能包含额外单例轴。
- 整数输出需有效的 SCALE 元数据，并在解码前转换为 F32。
- 显式指定 `--model-path` 时，`--dry-run` 将模型来源标记为 `manual`。

<a id="parameters"></a>
## 参数

| option | type | default | 说明 |
|---|---|---|---|
| `--task` | choice | `detect` | `detect`、`segment`（别名 `seg`） |
| `--max-det` | int | `null` | 仅分割；有效默认 100，正整数实例上限 |
| `--no-save` | flag | `false` | 不写出可视化结果图 |
| `--target` | choice | `auto` | `auto`、`x5`、`s100`、`s100p`、`s600`；执行仍需有支持制品 |
| `--variant` | string | `null` | 检测：X5 有效默认 `n-v7.0`，S 有效默认 `x-672`；分割：`n-v7.0`、`s-v7.0`、`m-v7.0`、`l-v7.0`、`x-v7.0`（默认 `n-v7.0`） |
| `--asset-id` | string | `null` | 自定义路径的精确清单引用 |
| `--model-path` | path | `null` | 已存在模型；检测需匹配 asset ID，分割手动准备模型路径 |
| `--test-img` | path | `null` | X5 有效路径 `test_data/bus.jpg`，S 有效路径 `test_data/kite.jpg` |
| `--label-file` | path | `samples/vision/yolov5/test_data/coco_classes.names` | 可视化标签 |
| `--img-save-path` | path | `samples/vision/yolov5/test_data/result_unified.jpg` | 带框输出图 |
| `--score-thres` | float | `0.25` | `[0,1]` 置信度阈值 |
| `--nms-thres` | float | `0.45` | `[0,1]` IoU 阈值 |
| `--resize-type` | int choice | `null` | 检测：X5 有效 `0` 拉伸，S 有效 `1` letterbox；分割：仅 `1` letterbox |
| `--classes-num` | int choice | `80` | 发布契约固定 80 类 |
| `--anchors` | comma float list | `[10, 13, 16, 30, 33, 23, 30, 61, 62, 45, 59, 119, 116, 90, 156, 198, 373, 326]` | 9 组 anchor |
| `--strides` | comma int list | `[8, 16, 32]` | 三个输出 stride |
| `--priority` | int | `0` | 0..255 调度优先级 |
| `--bpu-cores` | int list | `[0]` | 非负 BPU 核编号 |
| `--list-models` | flag | `false` | 不加载 SDK，打印检测清单或分割下载地址和路径 |
| `--dry-run` | flag | `false` | 需显式目标板卡，输出选择/协议，不加载 SDK |

`--list-models` 与 `--dry-run` 互斥。用户或运行时错误返回 `2`。

<a id="results"></a>
## 结果

- CLI 打印 `boxes`、`scores`、`class_ids`，并保存到 `--img-save-path`。
- `YOLOv5Task.infer`原样返回原生输出，不做反量化或 reshape；`postprocess`在需要时按 S 元数据反量化，然后完成 sigmoid/anchor 解码、阈值和 NMS、几何逆变换。
- X5 将 XYXY 框传给 OpenCV `NMSBoxes`，该接口按 XYWH 解释。S 使用按类 XYXY NMS，因此两种目标的结果可能不同。

实例分割打印检测数组及各实例的 `mask_shapes` 与 `mask_pixels`，将掩码叠加于原图并保存。单个合成实例的示例输出：

```json
{"boxes": [[92.0, 69.0, 108.0, 99.0]], "scores": [0.25], "class_ids": [7], "mask_shapes": [[30, 16]], "mask_pixels": [480]}
```

<a id="integration-example"></a>
## 集成示例

准备匹配模型且板卡身份已识别后，下面示例定义所有变量，并将显式阶段与 `predict` 对照：

```python
from pathlib import Path
import cv2
import numpy as np
from samples.vision.yolov5.runtime.python.cli import resolve_selection
from samples.vision.yolov5.runtime.python.detection import YOLOv5Task

target = "x5"
variant = "n-v7.0"
asset_id = "x5:yolov5:yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin"
model_path = Path("samples/vision/yolov5/model/yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin")
image_path = Path("samples/vision/yolov5/test_data/bus.jpg")
image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
if image is None:
    raise FileNotFoundError(image_path)
selection = resolve_selection(target, variant=variant, asset_id=asset_id, model_path=model_path)
task = YOLOv5Task(selection, score_thres=0.25, nms_thres=0.45)
task.set_scheduling_params(priority=0, bpu_cores=[0])
prepared = task.preprocess(image)
native_outputs = task.infer(prepared.tensors)
explicit_result = task.postprocess(native_outputs, prepared.context)
composed_result = task.predict(image)
for key in ("boxes", "scores", "class_ids"):
    assert np.array_equal(getattr(explicit_result, key), getattr(composed_result, key))
print(explicit_result.boxes, explicit_result.scores, explicit_result.class_ids)
```

手动准备分割制品后，运行：

```python
from samples.vision.yolov5.runtime.python.segmentation import YOLOv5Segmentation
task = YOLOv5Segmentation("samples/vision/yolov5/model/x5/yolov5n-seg.bin", target="x5")
prepared = task.preprocess(image)
native_outputs = task.infer(prepared.tensors)
result = task.postprocess(native_outputs, prepared.context)
assert np.array_equal(result.boxes, task.predict(image).boxes)
print(result.boxes, result.scores, result.class_ids, [mask.shape for mask in result.masks])
```

<a id="stage-io"></a>
## 三阶段 I/O

- `preprocess(image, resize_type=None)`接受 HWC uint8 BGR，返回 `PreparedInput(tensors, context)`；转换为目标 NV12，并把原图高宽和缩放模式放入不可变上下文。
- `infer(tensors)`校验名称、形状、数据类型和有限值，返回原生输出，不解码、反量化、reshape 或修改。
- `postprocess(outputs, context, score_thres=None, nms_thres=None)`消费匹配上下文，返回自有内存的 `DetectionResult(boxes, scores, class_ids)`。
- `predict` 串联同样的阶段；上下文按调用隔离，显式 0 阈值不会被替换。

分割也按照同样阶段执行：`preprocess` 返回具名物理 NV12 张量与不可变图像几何上下文，`infer` 校验并返回自有内存原生数组，`postprocess` 对整数输出应用 SCALE 反量化、解码、按类 NMS，返回自有内存的 `SegmentationResult(boxes, scores, class_ids, masks)`。每个掩码为 uint8 的 0/1 数组，尺寸与原图框整数截断后的 ROI 一致。`predict` 串联三阶段；空结果保留数组的 shape 并返回空掩码列表。

<a id="troubleshooting"></a>
## 故障排查

- 检测自定义路径缺少精确匹配的 `--asset-id` 会被拒绝。
- 历史检测 X5 `--variant` 必须是 9 个发布 tag 之一；S100/S600 只接受 `x-672`。
- 错误的原生输出 shape/dtype/量化元数据会在推理前拒绝，不按名字猜布局。
- X5 与 S 的输入容器和缩放默认值不同，不能交叉使用 packed X5 张量与 split S 张量。
