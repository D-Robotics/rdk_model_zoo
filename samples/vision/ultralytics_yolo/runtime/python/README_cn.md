[English](README.md) | 简体中文

# Python 运行时

<a id="overview"></a>
## Python 推理

运行 Ultralytics 检测、分割、姿态、分类与旋转框模型。`main.py` 取得模型类与配置，构造 `Model(config)` 并调用 `predict`；各任务文件包含对应的前处理、推理与解码。

<a id="directory"></a>
## 目录结构

```text
python/
├── backend.py  # 共享张量绑定、Runner 与运行时 metadata
├── classify.py  # 分类任务与 Softmax/Top-K 解码
├── cli.py  # 平台、发布资产、任务分发、列表与结果展示
├── detect.py  # 检测任务（DFL / YOLOv10 / YOLO26）与解码、共享几何
├── main.py  # 命令行入口：构造模型并调用 predict
├── obb.py  # 旋转框任务与旋转 NMS 解码
├── pose.py  # 姿态任务与关键点解码
├── rdk_bundle.py  # X5 Ultralytics format="rdk" 导出目录加载与可选 tail.onnx 解码
├── run.sh  # 定位 Python 入口并转发参数
└── segment.py  # 分割任务与掩码解码
```

<a id="environment"></a>
## 板端准备

将与板卡目标一致的编译制品复制到板端或下载到 Manifest 指定位置。X5 绑定
一个 packed NV12 输入；S 系列绑定命名的 NHWC Y、UV 输入。推理前运行时
读取模型元数据并检查 batch、尺寸、类型和输出协议；文件名后缀不能代替
元数据检查。

缺少默认模型时，入口会在板端下载默认模型；显式传入 `--model-path`
时绝不下载。主机上想只检查路径而不加载 `hbm_runtime`，可传显式
`--platform` 后使用 `--dry-run` 或 `--list-models`；`--download` 只准备
Manifest 制品然后退出。

板端系统镜像需要 Python 3、NumPy、OpenCV、SciPy 以及匹配的
`hbm_runtime`。解析 `metadata.yaml`（包括主机 `--dry-run` 校验与在 RDK X5
板端运行 Ultralytics RDK bundle）需要 **PyYAML**。模型文件和测试图片必须
可由当前用户读取。推理前准备与所选板卡和变体匹配的模型。

在 RDK X5 上通过 `--model-path <model>_rdk_model/` 运行 Ultralytics 官方
`format="rdk"` 导出目录时，`detect`/`seg`/`pose`/`obb` 另需 `onnxruntime`
（CPU）以执行 `tail.onnx`，`cls` 无需 `onnxruntime`。

<a id="usage"></a>
## 最短检测命令

在匹配的板卡上从仓库根目录运行：

```bash
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform x5 --family yolov8 --task detect \
  --test-img samples/vision/ultralytics_yolo/test_data/bus.jpg \
  --img-save-path /tmp/yolov8n-x5-detect.jpg
```

S100/S100P/S600 使用对应的 `--platform`。如果使用自己准备的制品，显式
传入路径：

```bash
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform s600 --family yolo11 --task detect \
  --model-path /models/yolo11n_nashp_640x640_nv12.hbm \
  --test-img /data/image.jpg --img-save-path /tmp/yolo-s600.jpg
```

便捷脚本在任务名后接受同样的参数，例如
`bash samples/vision/ultralytics_yolo/runtime/python/run.sh detect --platform s100`。不传平台时它会从
`/sys/class/boardinfo` 检测板卡；主机上的列表、下载和 dry-run 可显式选
目标。真正推理若板卡未知或目标不匹配，会在加载模型前停止。

以下为其他任务及默认入口示例。无参数时自动检测板卡，运行 yolo11 默认尺度检测，默认图片是 bus.jpg。OBB 需自行提供航拍图片；在对应板卡上运行各行，不要在一块板上混跑所有目标。

```bash
python samples/vision/ultralytics_yolo/runtime/python/main.py
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform x5 --family yolo11 --task seg --img-save-path /tmp/yolo-seg.jpg
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform s100 --family yolov8 --task pose --img-save-path /tmp/yolo-pose.jpg
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform s600 --family yolo26 --task cls \
  --test-img samples/vision/ultralytics_yolo/test_data/zebra_cls.jpg --topk 5
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform x5 --family yolo26 --task obb \
  --test-img /data/aerial.jpg --img-save-path /tmp/yolo-obb.jpg
```

## 任务和模型选择

`--family`、`--model-size` 选择 Manifest 中的组合；省略尺寸使用该家族和
平台的默认值。`--asset-id` 接受 `--list-models` 打印的精确
`group:sample:filename` 引用。`--model-path` 直接选择本地制品，不会下载。
对于自定义单文件 `.bin` 或 `.hbm`，如果无法从文件名识别模型系列，默认回退至
`yolo11`。建议显式传入 `--family`，以选择与模型匹配的解码协议。
对于 Ultralytics RDK bundle 目录（`--model-path <model>_rdk_model/`），
任务与解码模式由 `metadata.yaml` 决定，不依赖 `--family`。

常见任务名是 `detect`、`seg`、`pose`、`cls`、`obb`，但需以所选家族是否
发布该任务为准。YOLOv8/YOLO11 检测使用三层 DFL logits（`reg=16`）；
YOLO26 检测使用 stride 8/16/32 的直接 LTRB，因此有独立绑定和解码器。
不能把 YOLO26 制品交给 DFL 解码器，也不能根据输出序号猜协议。

已注册的模型系列与解码协议：

| 系列 | 任务 | 解码器 |
|---|---|---|
| `yolo26` | detect, seg, pose, cls, obb | direct-LTRB |
| `yolov5u` | detect | DFL |
| `yolov8` | detect, seg, pose, cls | DFL |
| `yolov9` | detect, seg | 分割支持 DFL 或直接 LTRB，S600 仅支持直接 LTRB |
| `yolov10` | detect | DFL；S 系列走 NMS-free 解码 |
| `yolo11` | detect, seg, pose, cls | DFL（默认系列） |
| `yolo12` | detect | DFL |
| `yolov13` | detect | DFL |

<a id="parameters"></a>
## 命令行参数

默认值列为解析器原值，`null` 表示随后按平台、任务或制品解析，并不表示该功能禁用。

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `--platform` / `--target` | str | `null` | 自动检测；auto/x5/s100/s100p/s600。准备流程可指定目标，实际推理必须匹配本机。 |
| `--task` | str | `detect` | detect/seg/pose/cls/obb，可用范围取决于系列。RDK bundle 省略此项时从 `metadata.yaml` 推断任务。 |
| `--family` | str | `null` | 对于单文件 `.bin` 或 `.hbm`，从文件名推断模型系列，无法识别时默认回退至 `yolo11`。自定义模型建议显式传入 `--family`。若指定值与文件名识别结果冲突，命令会报错。RDK bundle 目录的任务与解码模式由 `metadata.yaml` 决定，不依赖 `--family`。 |
| `--model-size` | str | `null` | 使用发布清单中的系列/任务默认尺度，见模型说明。 |
| `--direct-ltrb` | flag | `false` | 适用于已发布或自行转换的 YOLOv9c/e 分割模型。 |
| `--model-path` | str | `null` | 本地编译的 `.bin`/`.hbm`，或 RDK X5 上的 Ultralytics `format="rdk"` 导出目录、其中的 `metadata.yaml` 或与其同级的 `<model>.bin`。显式路径不会触发下载。 |
| `--asset-id` | str | `null` | 精确 group:sample:filename 引用，约束清单选择。 |
| `--input-shape` | HxW | `null` | 仅在缺少运行时尺寸元数据时指定 H×W。 |
| `--test-img` | str | `samples/vision/ultralytics_yolo/test_data/bus.jpg` | 由 OpenCV 读取的 BGR 图片。 |
| `--label-file` | str | `null` | 官方发布的默认模型使用内置默认标签：detect/seg 用 COCO，pose 用单一 `person`，cls 用 ImageNet，obb 用 DOTA。显式传入本地单文件 `.bin`/`.hbm` 自定义模型且未提供本项时仅显示类别 ID（pose 绘制仍为分数/关键点，不含类别文字）。Ultralytics RDK bundle 目录未提供本项时自动读取 `metadata.yaml` 中的 `names`；显式传入 `--label-file` 仍优先。给出时标签数必须等于已绑定模型类别数（支持 json 字典/列表与逐行格式）。 |
| `--img-save-path` | str | `result.jpg` | detect/seg/pose/obb 绘制结果，相对调用目录；cls 不写图片。 |
| `--score-thres` | float | `0.25` | 检测置信度过滤，分类不使用。 |
| `--nms-thres` | float | `null` | 随目标/任务解析；X5 检测 0.70，S 检测 0.45；S YOLOv10 检测无 NMS。 |
| `--resize-type` | int | `null` | 0 拉伸、1 letterbox；解析后的默认值见下文。 |
| `--classes-num` | int | `null` | 使用任务配置默认值；只对 detect/seg/obb 按实际模型类别数覆盖。 |
| `--strides` | comma-separated ints | `[8, 16, 32]` | 特征图 stride，输入如 8,16,32。 |
| `--mc` | int | `32` | 分割掩码系数数量；YOLO26 固定 32。 |
| `--angle-sign` | float | `1.0` | OBB 角度乘数。 |
| `--angle-offset` | float | `0.0` | OBB 角度偏移，单位为度。 |
| `--regularize` | int | `1` | OBB 旋转框规范化，0 或 1。 |
| `--reg` | int | `16` | DFL 回归 bin 数；修改此值不能改变 direct-LTRB 图。 |
| `--nkpt` | int | `17` | DFL 系列姿态点数；YOLO26 固定 17。 |
| `--topk` | int | `5` | 分类输出数量。 |
| `--kpt-conf-thres` | float | `0.5` | 姿态绘制的可见性阈值，不是张量绑定参数。 |
| `--priority` | int | `0` | BPU 调度优先级，0–255。 |
| `--bpu-cores` | space-separated ints | `[0]` | 一个或多个核心编号，例如 --bpu-cores 0 1。 |
| `--list-models` | flag | `false` | 打印支持模型及精确引用后退出。 |
| `--dry-run` | flag | `false` | 只解析选择，不下载、不推理。 |
| `--download` | flag | `false` | 准备所选发布模型后退出，不推理。 |

非分类任务默认 letterbox。分类中，YOLO26 全目标默认拉伸；其他系列 X5 默认 letterbox，S 默认拉伸。输入尺寸、类别数及 `--reg`、`--strides`、`--mc` 须与模型输出协议一致。YOLO26 非分类任务拒绝偏离 16/17/32 的 DFL/关键点/mask 覆盖参数。YOLOv13 仅在 X5 发布。

<a id="v9-direct-seg"></a>
### 直接输出边距的 YOLOv9c/e 实例分割

从 Sample 根目录运行。启用 `--direct-ltrb` 后，运行时校验已发布的 c/e 模型，缺失时自动下载。自行转换的兼容模型通过 `--model-path` 指定。该选项默认关闭，沿用已发布的 DFL 解码。直接边距模型固定采用 640 × 640 等比例补边、步长 8/16/32、80 类和 32 个掩码系数。默认置信度 0.25，NMS IoU 为 0.70。主机检查路径时加 `--dry-run`。

```bash
bash runtime/python/run.sh seg --platform s600 --family yolov9 --model-size c --direct-ltrb \
  --test-img test_data/bus.jpg \
  --label-file test_data/coco_classes.names --img-save-path result-seg.jpg
```

<a id="rdk-bundle"></a>
## Ultralytics format="rdk" 导出目录（RDK X5）

在 RDK X5 上，`--model-path` 也接受 Ultralytics 官方 `format="rdk"` 或
Ultralytics Platform 导出目录。仅支持 `--platform x5`，S100/S100P/S600
会明确报错拒绝。支持 `detect`、`seg`、`pose`、`obb`、`cls` 五类任务
（`semantic`/`depth` 不在本 sample 范围）。同时支持原始预测 + 外部 NMS
（新版元数据顶层 `end2end: false` 或旧版 `args.nms: null`）与 NMS-free
end2end 输出（`end2end: true` 或旧版 `args.nms: false`，如 YOLO26）。
`cls` 直接对已 Softmax 的概率取 Top-K（不二次 Softmax），且无需
`onnxruntime`。

解析 `metadata.yaml` 在主机 `--dry-run` 校验与 RDK X5 板端运行 bundle 时
都需要 **PyYAML**。板端运行 bundle 时，`detect`/`seg`/`pose`/`obb` 需
`onnxruntime`（CPU）以执行 `tail.onnx`，`cls` 无需 `onnxruntime`。

将 `<model>_rdk_model/` 目录、其中的 `metadata.yaml` 或与它同级的
`<model>.bin` 传给 `--model-path`。传目录或 `metadata.yaml` 时，目录内必须恰有
一个 `.bin`。显式传入 `.bin` 时只加载指定文件，文件缺失会报错。

省略 `--task` 时，CLI 从 `metadata.yaml` 推断任务（`segment` 对应 `seg`，
`classify` 对应 `cls`）。显式指定的任务与元数据不符时会报错。
单独拷出的 `.bin` 若没有同级 `metadata.yaml`，会走原生 NHWC 绑定路径，
该路径不兼容 Ultralytics RDK 导出格式。

未传 `--label-file` 时自动读取 `metadata.yaml` 中的 `names`；显式传入
`--label-file` 仍优先并校验类别数。导出目录路径与 `--direct-ltrb`、
`--asset-id` 互斥；`--input-shape`、`--classes-num` 若传入不得与
`metadata.yaml` 冲突。

```bash
# 主机干跑校验（仅需 PyYAML，不依赖 hbm_runtime 或 onnxruntime）
python3 samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform x5 \
  --model-path /path/to/yolo26n_rdk_model --dry-run

# 或通过 run.sh 调用（不传位置任务名即可由 metadata.yaml 自动推断 --task）
bash samples/vision/ultralytics_yolo/runtime/python/run.sh \
  --platform x5 \
  --model-path /path/to/yolo26n_rdk_model --dry-run

# 在 RDK X5 板端推理（detect/seg/pose/obb 需要 onnxruntime 以运行 tail.onnx）
python3 samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform x5 \
  --model-path /path/to/yolo26n_rdk_model/yolo26n.bin \
  --test-img samples/vision/ultralytics_yolo/test_data/bus.jpg \
  --img-save-path /tmp/yolo26n-rdk-bundle.jpg
```

库调用可使用 `inspect_rdk_bundle` 在不加载任一运行时的情况下校验本地导出，
并通过 `RdkBundleModel` 与 `RdkBundleConfig` 复用相同的
preprocess/infer/postprocess 阶段并返回原生任务结果。

<a id="results"></a>
## 输出结果

退出码 0 表示命令完成；空检测列表仍可能是有效结果。detect/seg/pose/obb 输出由 `--img-save-path` 指定，CLI 会创建父目录并打印 `[Saved]`；已有同名结果会被覆盖。cls 只打印分类，不写结果图。阶段接口不负责绘制或保存。

| 任务 | `predict` 返回值 | 坐标与含义 |
|---|---|---|
| detect | `DetectionResult(boxes_xyxy, scores, class_ids)`，兼容三元组解包 | `(N,4)` 原图像素框、`(N,)` 置信度与从 0 开始的类别 ID |
| seg | `(boxes, scores, ids, masks)` | 原图像素框及对应实例掩码；保持实例顺序配对 |
| pose | `(boxes, scores, ids, xy, confidence)` | 原图像素框和点坐标；发布姿态模型为 17 点，置信度独立返回 |
| cls | `(class_id, probability)` 列表 | Softmax 后按分数排序的 Top-K，不是原始 logits |
| obb | 字典列表：`rrect`、`score`、`id` | `rrect=(cx,cy,w,h,angle)`；尺寸/中心在原图坐标中，角度为弧度 |

数据集精度与性能测量见 [evaluator](../../evaluator/README_cn.md)。本地文件选择与发布范围见 [model](../../model/README_cn.md)。

<a id="integration-example"></a>
## 库接口

DFL 检测流程在 `detect.py`（`YoloDetect`）。`predict` 接受本地图片路径或 BGR `uint8` 数组，
且不会原地修改数组。在匹配的 S600 板卡上从仓库根目录执行下例，并先将
模型路径替换为本地 YOLO11 检测制品：

```python
from samples.vision.ultralytics_yolo.runtime.python.detect import (
    YoloDetect, YoloDetectConfig)
from samples.vision.ultralytics_yolo.runtime.python.cli import (
    resolve_platform)

profile = resolve_platform("s600")
config = YoloDetectConfig(
    model_path="/models/yolo11n_nashp_640x640_nv12.hbm",
    platform=profile,
)
detector = YoloDetect(config)
result = detector.predict("samples/vision/ultralytics_yolo/test_data/bus.jpg")
boxes, scores, class_ids = result
print(boxes.shape, scores.shape, class_ids.shape)
```

三阶段也可显式驱动——`predict` 恰好按各自 transform 串联这三步：

```python
import cv2
import numpy as np

bgr_image = cv2.imread("samples/vision/ultralytics_yolo/test_data/bus.jpg")
if bgr_image is None:
    raise FileNotFoundError("Cannot read test image")
prepared = detector.preprocess(bgr_image)
raw = detector.infer(prepared)
result = detector.post_process(raw, transform=prepared.transform)
for staged, predicted in zip(result, detector.predict(bgr_image)):
    np.testing.assert_allclose(staged, predicted)
```

`YoloDetect` 支持注入推理执行器，用于接入其他运行时加载器。推理执行器
负责模型执行；图像几何、协议绑定、DFL 解码、按类别 NMS 和坐标还原由共用
任务实现负责。`pre_process` / `forward` / `post_process` 是阶段方法的
别名。`YOLO26Detect` 共用图片准备与 Runtime 流程，使用直接 LTRB 解码。

<a id="stage-io"></a>
## 代码流程

`YoloDetect` 和 `YOLO26Detect` 按 `preprocess` → `infer` → `postprocess` 处理输入。保留每次 `preprocess` 返回的 `transform`，传给对应的 `postprocess`；同一模型实例串行调用。检测、分类、分割、姿态和 OBB 任务均使用这三个方法名；`pre_process`、`forward`、`post_process` 分别为它们的别名。

- `preprocess(图片或路径, image_format="BGR")`（别名 `pre_process`）要求非空 uint8 H×W×3 BGR 或可读的本地图片路径，返回 `PreparedDetection.tensors` 和冻结的 `.transform`。后者包含原图/模型/实际缩放尺寸、整数 padding 与横纵缩放比例。X5 张量为 packed NV12；S 为 Y `(1,H,W,1)` 和 UV `(1,H/2,W/2,2)`，H/W 来自模型元数据。
- `infer(prepared)`（别名 `forward`）只调用一次推理执行器，返回以角色名索引的 `RawOutputs`。绑定的推理执行器校验物理形状、数据类型和有限值，不反量化、不激活、不解码、不改变布局。数组保留 SDK 数据类型并借用 SDK 缓冲区；生命周期规则见下文共享阶段规则。
- `postprocess(raw, transform=prepared.transform)`（别名 `post_process`）进行 sigmoid/DFL 或 LTRB 解码、适用的 NMS 和坐标还原。检测与 DFL 分割/姿态绑定均要求模型直接提供浮点输出；整数或 SCALE 元数据在加载时拒绝，后处理不执行手动反量化。
- `predict(图片或路径)` 串联这些方法并返回自有结果数组。注入推理执行器返回普通语义映射时，数值须已是浮点；物理浮点输出使用绑定后的 raw 容器。

prepared 支持 `[model_name]` 映射访问，`infer`/`forward(prepared)` 会取出
`.tensors`。显式 `post_process(outputs, 原宽, 原高)` 可重建同一几何；同时给宽高和 transform
时必须一致。逐图几何保存在 prepared 对象上。
DFL 分割、姿态、分类和 YOLO26 OBB 的阶段接口与完整例子见下文。

```text
main.py
  -> resolve_target / 平台 Manifest 选择（cli.py 负责列表、dry-run、
     下载准备与结果展示）
  -> cli.prepare_runtime_model -> Model(config) -> model.predict(image)
  -> ModelRunner + ModelBinding（输入/输出契约，共享 SDK 会话）
  -> detect.resize_with_transform + NV12 输入绑定
  -> YoloDetect 或 YOLO26Detect 解码 + NMS
  -> DetectionResult -> cli.present_result -> --img-save-path
```

`backend.py` 按既定形状/类型契约识别输出角色，编译器枚举名称
只是物理名称。`detect.py` 记录实际整数缩放和 padding，使框还原使用
同一个变换。

<a id="stage-rules"></a>
### 所有任务接口共享的规则

下文的任务类（`YoloDetect`、`YOLO26Detect`、`YoloV10Detect`、`YoloSeg`、
`YOLO26Seg`、`YoloPose`、`YOLO26Pose`、`YOLO26OBB`、`YoloCls`）只在模型
协议和结果形状上有差别。以下规则对所有任务类生效：

- **只接受浮点模型输出。** 每个解码器都要求编译模型直接输出未量化的
  FLOAT32 NHWC 张量。加载器会拒绝整数张量、缺失或不完整的 shape/dtype
  元数据、SCALE 量化描述和非有限值。
  任何环节都不做手动反量化；绑定失败时请以未量化任务输出重新导出模型。
- **角色按形状绑定，不按输出顺序。** 每个张量按空间形状和通道数识别。
  歧义布局会被拒绝；接口提供显式角色映射时，自定义类别数请使用角色映射。
- **协议不可互换。** 解码器跟随模型自身的协议——DFL 分布 logits 或直接
  LTRB 距离——从不依据文件名或输出序号。
- **原始数组借用 SDK 缓冲区。** `infer` 返回的数组引用运行时自身存储，
  下一次推理可能覆盖它。请先完成后处理再发起下一次 SDK 调用，或复制需要
  保留的原始数组。`predict` 与 `postprocess` 的结果自有存储，可安全保留。
- **transform 与输出一一配对。** 每次调用自带的缩放/padding 保存在返回的
  `transform` 上；把它传给对应的 `postprocess` 调用，同一模型实例串行
  处理。接口不保存“上一张图片”。
- **数值范围。** 置信度阈值须为 `(0,1)` 内有限值，NMS 阈值须为 `[0,1]` 内
  有限值；阈值严格按传入值使用。
- **空结果是合法结果。** 零检测返回保持文档维度和类型的数组（`N=0`），
  分割返回 `masks=[]`。

检测类任务接口的 `post_process` 还接受显式 `(原宽, 原高)` 参数代替
transform。

<a id="detection-io"></a>
### 检测输入与输出

`YoloDetect`（DFL）与 `YOLO26Detect`（直接 LTRB）共用输入绑定和结果类型，区别只在框张量与解码方式。

输入为 batch 1、正偶数 H×W 的 `uint8` NV12。X5 绑定一个 packed 缓冲区；S100/S100P/S600 绑定命名的 NHWC 输入 `y=(1,H,W,1)` 和 `uv=(1,H/2,W/2,2)`，H/W 取自模型 metadata。检测输出为已是浮点的 NHWC 张量，每个模型 6 个：每个配置的 stride s（默认 8、16、32）各一组 (H/s, W/s) 网格，含一个分类张量和一个框张量。

| 角色 | DFL 系列 | YOLO26 |
|---|---|---|
| `cls_<s>` | `(1,H/s,W/s,C)` 类别 logits，sigmoid 前 | 相同 |
| `box_<s>` | `(1,H/s,W/s,4R)` DFL 分布 logits，R 为 `--reg` bin 数，默认 16 | `(1,H/s,W/s,4)` cell 单位的左/上/右/下直接距离 |

DFL 解码对每条边在 R 个 bin 上做一次 softmax 并取期望 bin 序号；类别分数做一次 sigmoid，取每个格点最大的类别。YOLO26 解码不做 DFL softmax：四个通道是相对 cell 中心的直接距离，类别在 raw-logit 空间选取，只对选中类别做 sigmoid。随后两者都执行所配置的 NMS 策略（none/classwise/agnostic，默认按类别；S 系列 YOLOv10 无 NMS），并把框还原到原图坐标。

公开结果为 `DetectionResult(boxes_xyxy, scores, class_ids)`：`(N,4)` float32 原图 xyxy 像素框、`(N,)` float32 分数、`(N,)` int64 从 0 开始的类别 ID。空检测保留这些维度和类型。

<a id="segmentation-api"></a>
## DFL 分割库接口

YOLOv8/9/11 分割使用 `YoloSeg`；YOLO26 分割采用不同的直接框协议，不适用本例。
在匹配的 S100 板卡上，从仓库根目录执行；先按 [模型说明](../../model/README_cn.md)
准备兼容的本地分割制品，并将例子中的绝对路径换成实际路径。显式设置
本例采用 S 平台默认 `nms_thres=0.45`；需要调整时显式覆盖。

```python
from pathlib import Path
import cv2
import numpy as np
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.segment import YoloSeg, YoloSegConfig

image_path = Path("samples/vision/ultralytics_yolo/test_data/bus.jpg")
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)
segmenter = YoloSeg(YoloSegConfig(
    model_path="/models/yolo11n_seg_nashe_640x640_nv12.hbm",
    platform=resolve_platform("s100"),
    nms_thres=0.45,
))
prepared = segmenter.preprocess(image)
raw = segmenter.infer(prepared)
boxes, scores, ids, masks = segmenter.postprocess(raw, transform=prepared.transform)
expected = segmenter.predict(image)
for staged, predicted in zip((boxes, scores, ids), expected[:3]):
    np.testing.assert_allclose(staged, predicted)
assert len(masks) == len(expected[3])
for staged, predicted in zip(masks, expected[3]):
    np.testing.assert_array_equal(staged, predicted)
print(boxes.shape, scores.shape, ids.shape, [mask.shape for mask in masks])
```

三个方法与检测共用显式 `PreparedDetection`/`RawOutputs` 传输接口，
`YoloSeg(config, runner=...)` 支持注入推理执行器。工厂读取实际输入/输出元数据，
在加载真实 SDK 前核对目标身份；推理不下载模型。`preprocess`（别名 `pre_process`）
接收非空 BGR
uint8 H×W×3；`postprocess`（别名 `post_process`）接收 `prepared.transform`，也支持显式传入的
`(原宽, 原高)` 参数。缺失或冲突的几何会报错。

模型须直接提供浮点输出：stride 8/16/32 的 NHWC 类别 logits
`(1,H/s,W/s,C)`、DFL 框
logits `(1,H/s,W/s,64)`、系数 `(1,H/s,W/s,32)`，以及 stride-4 原型
`(1,H/4,W/4,32)` 或 `(1,32,H/4,W/4)`；要求发布模型所用的方形输入。
按形状或显式声明的 `DFLSegmentationContract(output_roles=...)` 绑定角色，
不依赖输出枚举顺序。后处理只转换 NCHW 原型布局，不做反量化。

返回 `(boxes, scores, ids, masks)`：自有 float32 `(N,4)` xyxy 原图框，裁至
`[0,width]`/`[0,height]`；float32 `(N,)` 概率；int64 `(N,)` 类别 ID；N 个
bool **ROI 掩码**，不是全图掩码。每个掩码高宽为
`max(int(y2)-int(y1),0)` × `max(int(x2)-int(x1),0)`。空结果保留数组维度/类型，
`masks=[]`；退化 ROI 保留每个为零的轴，不人为补成 1 像素，始终与对应框配对。
掩码解码与 YOLO26 相同：系数与原型相乘，执行 sigmoid，把概率双线性
放大到模型尺寸，按模型坐标框裁剪，去掉实际 padding，缩放到原图，再以 `>0.5`
二值化，最后取框 ROI。先插值再二值化可保持掩码边缘平滑，不做形态学开运算。
C++ 示例先在模型分辨率二值化并裁剪 ROI；此解码先去掉 letterbox padding，
把概率缩放到原图后再二值化。返回的掩码是逐框 ROI。
几何按实际整数缩放/padding 还原，letterbox padding 不会进入掩码。

<a id="pose-api"></a>
## DFL 姿态库接口

YOLOv8/11 姿态使用同一套三阶段接口。以下从仓库根目录在匹配的 S100 板卡执行，
模型必须先按 model 目录说明准备到本地，再替换示例绝对路径。省略 NMS 时采用平台
默认值（S 为 0.45、X5 为 0.70）。YOLO26 姿态使用直接框协议，不适用此 DFL 示例。

```python
from pathlib import Path
import cv2
import numpy as np
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.pose import YoloPose, YoloPoseConfig

image_path = Path("samples/vision/ultralytics_yolo/test_data/bus.jpg")
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)
pose = YoloPose(YoloPoseConfig(
    model_path="/models/yolo11n_pose_nashe_640x640_nv12.hbm",
    platform=resolve_platform("s100"),
))
prepared = pose.preprocess(image)
raw = pose.infer(prepared)
result = pose.postprocess(raw, transform=prepared.transform)
for staged, predicted in zip(result, pose.predict(image)):
    np.testing.assert_allclose(staged, predicted)
boxes, scores, class_ids, keypoints_xy, visibility = result
visible = visibility[..., 0] >= 0.5
print(boxes.shape, keypoints_xy.shape, visibility.shape, visible.sum())
```

`YoloPose(config, runner=...)` 可注入运行器。输入与 raw 缓冲区生命周期遵循
共享阶段规则；`post_process(raw, 原宽, 原高)`（`postprocess` 的别名）也可用，
缺失或冲突的几何会报错。
9 个模型输出为 stride 8/16/32 的 NHWC `(1,H/s,W/s,1)` 类别 logits、
`(1,H/s,W/s,64)` DFL 框与 `(1,H/s,W/s,51)` 关键点（17 组 x/y/logit）。
要求方形输入、16 个 DFL bin 和 17 个 COCO 点。

结果为五元组：float32 `(N,4)` 原图框、float32 `(N,)` 检测概率、int64 `(N,)`
类别 ID（person=0）、float32 `(N,17,2)` 原图点坐标、float32 `(N,17,1)`
关键点概率。NMS 对框和骨架使用同一索引。
坐标按实际缩放/padding 还原并裁至 `[0,width]`/`[0,height]`。关键点置信度只做一次
稳定 sigmoid；已经是概率，不要再次 sigmoid，也不要按 logits 的零阈值判断可见性。
示例的 0.5 只用于调用方可见性筛选，不改变返回的坐标或删掉关键点。

X5 适配器返回 `(boxes, scores, keypoints)`，最后一项为 `(N,17,3)`
x/y/概率。不提供独立的 S YOLO11Pose logits 返回接口。

<a id="classification-api"></a>
## 分类阶段接口

YOLOv8、YOLO11 和 YOLO26 共用分类流程。在匹配的 S600 板卡上，从仓库根目录运行
下例；先按[模型准备](../../model/README_cn.md)获取制品，并替换绝对路径。
输入尺寸以 SDK 元数据为准，实际尺寸可能为 224 或 640，请读取模型元数据。尤其 S100/S100P
制品 ID 中的 `640` 对应下载 URL 中的 `224`，保留发布身份并读取实际元数据。

```python
from pathlib import Path
import cv2
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.classify import YoloCls, YoloClsConfig

image_path = Path("samples/vision/ultralytics_yolo/test_data/zebra_cls.jpg")
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)
classifier = YoloCls(YoloClsConfig(
    model_path="/models/yolo11n_cls_nashp_224x224_nv12.hbm",
    platform=resolve_platform("s600"),
    resize_type=0,
    topk=5,
))
inputs = classifier.preprocess(image)
raw = classifier.infer(inputs)
ranked = classifier.postprocess(raw)
assert ranked == classifier.predict(image)
print(ranked)
```

`preprocess`（别名 `pre_process`）返回嵌套 NV12 输入字典，分类无需携带几何还原
信息。`infer`（别名 `forward`）只调用
共用推理执行器一次，`raw["logits"]` 保留物理浮点数组及 SDK 缓冲区引用。
必须恰好有一个输出：1000 类向量及可选
单例维度，例如 `(1,1000)`、`(1,1000,1,1)`；多维输出的首维 batch 必须为 1。
额外输出、空间特征图、批输入、缺失
shape/dtype 元数据、整数输出和 SCALE 描述均拒绝。

`postprocess`（别名 `post_process`）执行一次 SciPy Softmax 和 NumPy 降序排序，返回独立的
Python `(int 类别 ID, float 概率)` 列表。精确平局保持 NumPy 排序顺序。
Top-K 必须是正整数（不能是布尔值），超过类别数则返回全部类别；零、负数和非整数
值会报错。阶段内部不加载标签、不绘图、不写文件；
CLI 负责加载 ImageNet 标签并打印结果。

库接口所有系列/目标默认拉伸（`resize_type=0`）；CLI 对 X5 YOLOv8/11 分类显式
选择 letterbox，对 S 选择拉伸，YOLO26 全目标拉伸。比较库和 CLI 时须统一该参数。

<a id="v10-api"></a>
## S 系列 YOLOv10 不执行 NMS

S 系列 YOLOv10 复用 DFL 检测器的三阶段，绑定契约固定 `nms="none"`。
CLI 对 S100/S100P/S600 的 v10 选择该 `nms='none'` 适配器；X5 v10 走 DFL 解码加
按类别 NMS 的路径。两个分派按平台选择，互不通用。

在匹配的 S600 板卡上，先按[模型准备](../../model/README_cn.md)获取制品，
替换下例绝对路径，再从仓库根目录运行：

```python
from pathlib import Path
import cv2
import numpy as np
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.detect import (
    YoloV10Detect, YoloV10DetectConfig,
)

image_path = Path("samples/vision/ultralytics_yolo/test_data/bus.jpg")
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)
detector = YoloV10Detect(YoloV10DetectConfig(
    model_path="/models/yolov10n_detect_nashp_640x640_nv12.hbm",
    platform=resolve_platform("s600"),
    score_thres=0.25,
))
prepared = detector.preprocess(image)
raw = detector.infer(prepared)
result = detector.postprocess(raw, transform=prepared.transform)
for staged, predicted in zip(result, detector.predict(image)):
    np.testing.assert_allclose(staged, predicted)
print(result.boxes.shape, result.scores.shape, result.class_ids.shape)
```

六个物理浮点 NHWC 输出按形状绑定为 stride 8/16/32 的分类及 16-bin DFL 框角色，
不按 SDK 枚举顺序猜测含义。模型输入必须为正方形。结果为独立拥有存储的
`(boxes, scores, class_ids)`，与共用检测接口一致。

所有达到置信度阈值的 anchor 都保留，包括重叠框。输出按 stride、再按网格遍历顺序
排列，每个 anchor 选一个最高分类。输出保持 anchor 顺序并包含重叠框，不执行 NMS、分数排序或 Top-K 截断。NMS 阈值在此不起作用；传入启用 NMS 的绑定契约会明确拒绝。
`score_thres` 使用共用检测器的有限 `[0,1]` 范围：零保留所有有限 logits 的 anchor，
一不保留任何 anchor。

坐标还原使用实际取整后的缩放宽高及 padding，而非理想浮点比例。
非正方形图片发生取整时，框坐标按修正后的真实几何输出。

<a id="yolo26-pose-api"></a>
## YOLO26 姿态阶段接口

YOLO26 姿态与 DFL 姿态共用前处理、raw 推理执行器、显式逐图上下文、NMS 和坐标还原。
但它的九个输出在 stride 8/16/32 上分别为单类 logits、**四个直接 LTRB 距离**及
17 组 `(x,y,可见性 logit)`。关键点坐标公式为 `(offset + grid_center) * stride`；
DFL 姿态的倍数和偏移规则不同，两套解码公式严格区分。文件名和输出枚举顺序都不能
用来猜测协议。

在匹配的 S600 板卡上，从仓库根目录运行下例；先按[模型准备](../../model/README_cn.md)
获取制品并替换绝对路径：

```python
from pathlib import Path
import cv2
import numpy as np
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.pose import YOLO26Pose, YOLO26PoseConfig

image_path = Path("samples/vision/ultralytics_yolo/test_data/bus.jpg")
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)
pose = YOLO26Pose(YOLO26PoseConfig(
    model_path="/models/yolo26n_pose_nashp_640x640_nv12.hbm",
    platform=resolve_platform("s600"),
    nms_thres=0.45,
))
prepared = pose.preprocess(image)
raw = pose.infer(prepared)
result = pose.postprocess(raw, transform=prepared.transform)
for staged, predicted in zip(result, pose.predict(image)):
    np.testing.assert_allclose(staged, predicted)
boxes, scores, class_ids, keypoint_xy, visibility = result
print(boxes.shape, keypoint_xy.shape, visibility.shape)
```

输入须为非空 BGR uint8 H×W×3；输出须为已是浮点的 NHWC，具有完整 shape/dtype
元数据。DFL 绑定或角色歧义会明确拒绝。

五个返回值的形状/类型/存储所有权与 DFL 姿态相同：float32 `(N,4)` 框、float32
`(N,)` 检测概率、int64 `(N,)` 类别、float32 `(N,17,2)` 点坐标、float32 `(N,17,1)`
点概率。X5 适配器返回含整数框的
`{box, score, kpts}` 字典列表；S 适配器返回四元组，关键点合并为 `(N,17,3)`。

YOLO26 库接口默认 NMS 0.65；CLI 的 X5 默认 0.70、S 默认 0.45，本例显式对齐
S CLI。置信度阈值严格按传入值使用；
配合实际取整几何和极端 logits 的稳定 sigmoid，存在取整的输入按修正后的
几何输出坐标。

<a id="yolo26-segmentation-api"></a>
## YOLO26 分割阶段接口

YOLO26 分割与 DFL 示例共用阶段传输、严格推理执行器、NMS 和显式几何，但框为直接
LTRB 距离。掩码解码使用上文 DFL 分割的流程，最终返回逐框 ROI 掩码。

在匹配的 S600 板卡上，先按[模型准备](../../model/README_cn.md)获取制品并替换
下例路径，然后从仓库根目录运行：

```python
from pathlib import Path
import cv2
import numpy as np
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.segment import YOLO26Seg, YOLO26SegConfig

image_path = Path("samples/vision/ultralytics_yolo/test_data/bus.jpg")
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)
segmenter = YOLO26Seg(YOLO26SegConfig(
    model_path="/models/yolo26n_seg_nashp_640x640_nv12.hbm",
    platform=resolve_platform("s600"),
    nms_thres=0.45,
))
prepared = segmenter.preprocess(image)
raw = segmenter.infer(prepared)
result = segmenter.postprocess(raw, transform=prepared.transform)
predicted = segmenter.predict(image)
for staged, repeated in zip(result[:3], predicted[:3]):
    np.testing.assert_allclose(staged, repeated)
assert len(result[3]) == len(predicted[3])
for staged, repeated in zip(result[3], predicted[3]):
    np.testing.assert_array_equal(staged, repeated)
boxes, scores, class_ids, masks = result
print(boxes.shape, [mask.shape for mask in masks])
```

模型要求正方形输入及十个输出：stride 8/16/32 各包含分类 logits、四个 LTRB
距离、32 个掩码系数，另有 stride-4 的 32 通道原型。head 为浮点 NHWC；原型可以
是元数据形状能证明的浮点 NHWC 或 NCHW。自定义类别数造成角色歧义时，须提供
显式角色映射，不按枚举顺序猜测。前向推理保留原型物理布局，postprocess 才归一化布局。

结果拥有独立的 float32
`(N,4)` 框、float32 `(N,)` 分数、int64 `(N,)` 类别和**布尔** ROI 掩码列表。
对已裁到原图的每个框取 `x1,y1,x2,y2 = box.astype(int)`，即可把对应掩码放到
原图大小空白数组的 `[y1:y2,x1:x2]`。退化 ROI 保留每个为零的轴（`(0,w)` 或
`(h,0)`）；无检测结果保持 `(0,4)/(0,)/(0,)/[]`。`YOLO26Seg.predict` 的结果在每个目标上均为 ROI 掩码；X5 适配器
返回布尔 `(N,H,W)` 全图掩码堆叠，S 适配器返回逐框 ROI 掩码。

解码器使用指定的置信度阈值，在 sigmoid 前从
logits 选择类别；掩码依据实际取整后的缩放尺寸及 padding
还原到原图。

<a id="yolo26-obb-stages"></a>
## YOLO26 旋转框三阶段

在 S600 板上从仓库根目录运行，先按[模型准备](../../model/README_cn.md)获取
OBB 制品并替换本地路径。随附 bus 图片仅演示 API 调用，不是航拍目标基准图，
也没有预期必须检出的目标。

```python
from pathlib import Path
import cv2
import numpy as np
from samples.vision.ultralytics_yolo.runtime.python.obb import YOLO26OBB, YOLO26OBBConfig

image_path = Path("samples/vision/ultralytics_yolo/test_data/bus.jpg")
image = cv2.imread(str(image_path))
if image is None:
    raise FileNotFoundError(image_path)
obb = YOLO26OBB(YOLO26OBBConfig(
    model_path="/models/yolo26n_obb_nashp_640x640_nv12.hbm",
    platform="s600",
))
prepared = obb.preprocess(image)
raw = obb.infer(prepared)
records = obb.postprocess(raw, transform=prepared.transform)
predicted = obb.predict(image)
assert len(records) == len(predicted)
for staged, repeated in zip(records, predicted):
    assert staged["id"] == repeated["id"]
    np.testing.assert_allclose(staged["rrect"], repeated["rrect"])
    np.testing.assert_allclose(staged["score"], repeated["score"])
for record in records:
    cx, cy, width, height, angle_radians = record["rrect"]
    print(record["id"], record["score"], record["rrect"])
```

该类复用检测类的图像传输与原始推理执行器调用（`preprocess`/`infer`，也可通过
`pre_process`/`forward` 别名访问），自身提供旋转框解码：
`preprocess` 返回输入张量及当前图片实际的整数缩放、填充信息。`infer`
复用共用推理执行器，原样返回借用的 SDK 缓冲区，不解码、不反量化；下一次推理前
完成后处理，或先复制原始输出。`postprocess`（别名 `post_process`）返回独立拥有数据的记录列表：
`rrect=(cx,cy,width,height,angle_radians)`、浮点 `score`、整数 `id`。
无检测时返回 `[]`。

方形模型需要九个浮点输出：stride 8/16/32 各自的 15 类 logits、4 个直接 LTRB
距离和 1 个**弧度角度**。按形状与角色绑定，不依赖输出枚举顺序。LTRB 距离取绝对值。
`angle_sign` 乘到角度上；`angle_offset` 使用**度**，转换后相加。
默认 `regularize=True`，宽小于高时交换宽高并将角度加 π/2。
导出器输出弧度角度。

| 行为 | X5 | S100 / S100P / S600 |
| --- | --- | --- |
| 旋转 NMS | 按类别计算旋转 IoU，IoU ≥ 阈值时抑制 | OpenCV `NMSBoxesRotated`，所有类别一起处理 |
| 规范化后的角度 | 归一化到 [−π/2, π/2) | 不额外回绕 |
| 还原后的中心及宽高 | 分别裁剪到原图宽高范围 | 不裁剪 |

库默认置信度 0.25、NMS 0.2、letterbox 缩放；角度参数必须有限。OpenCV 求交
异常会向调用者报告。逆变换使用实际整数填充和逐轴缩放，修正取整后的 letterbox
坐标；宽高逐轴缩放、角度保持不变。因此 X/Y 比例不同时返回的是
**近似旋转矩形**，不是精确变换后的多边形。

核对 OBB 几何时，使用上述任务模型类与张量协议，并保持输入尺寸、缩放策略和
模型顺序 DOTA 标签与推理配置一致。

<a id="troubleshooting"></a>
## 故障排查

* **无法导入 `hbm_runtime`：** 使用匹配的 RDK 板端系统镜像并检查 Python
  模块路径。板端推理使用板端运行时镜像；主机 OpenExplore 工具链用于模型编译。
* **板卡未知或目标不匹配：** 在板端省略 `--platform`，或传入真实目标；
  参数不能覆盖未知硬件身份。
* **找不到模型：** 用 `--list-models` 查看精确 Manifest 引用，用
  `--download` 准备发布制品，或传入已有 `--model-path`。显式路径不会被
  相似模型替换。
* **输入/输出契约被拒绝：** 核对平台、制品家族、静态偶数输入尺寸、NV12
  角色及 DFL/LTRB 输出协议，再核对 `--reg`、`--strides`、`--classes-num`。
* **没有检测框或框异常：** 检查图片颜色顺序、`--resize-type`、
  `--score-thres` 和 `--nms-thres`。解码器会还原到原图坐标，不会把输出
  名字当作几何声明。
* **无法保存结果：** 确认 `--img-save-path` 的父目录可写；相对路径相对
  调用命令所在目录。

完整参数请执行 `python samples/vision/ultralytics_yolo/runtime/python/main.py --help`。`--help`、`--dry-run`、
`--list-models`、`--download` 是不执行板端推理的路径。

模型清单不包含重复的 S 独立版本，见 [范围与输出要求](../../model/README_cn.md#maintained-scope)。
