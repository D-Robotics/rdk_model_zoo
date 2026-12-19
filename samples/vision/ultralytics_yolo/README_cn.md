[English](README.md) | 简体中文

# Ultralytics YOLO

<a id="overview"></a>

## 概览

本 Sample 为 RDK X5、S100、S100P、S600 提供目标检测、实例分割、姿态估计、分类及 YOLO26 旋转框任务。YOLO 检测头在多个尺度预测类别与框，CPU 端解码、筛选和还原原图坐标；分割、姿态、OBB 还输出各自的掩码、关键点和角度。模型源项目为 [Ultralytics](https://github.com/ultralytics/ultralytics)。

Python 按目标绑定输入、按模型系列选择任务协议，下载、绘图和评估共用。独立 YOLOv5、YOLOE 和 yolo26_depth 使用各自的模型与运行契约。

### COCO 检测头导出与评估

在仓库根目录运行以下示例。X5 使用 opset 11，S 系列使用 17。Tinyu 需要加上 `--disable-mkldnn --unfused`。导出会校验权重摘要、类别顺序和解码结果。表中参数仅用于这些导出图。板端评估时改用编译后的模型，指定对应的 `--backend`，保持金字塔参数不变。

| Model | Input | Strides | Python `--ltrb-pyramid` | C++ `--head` |
|---|---|---|---|---|
| yolov3-tinyu | 640 | 16, 32 | tiny | ltrb-tiny |
| yolov3u, yolov3-sppu, yolov9t, yolov8{n,s,m,l,x}-v8loader | 640 | 8, 16, 32 | p5 | ltrb |
| yolov5{n,s,m,l,x}6u, yolov8x6, yolov8x6-500 | 1280 | 8, 16, 32, 64 | p6 | ltrb-p6 |

v8loader 使用 [v8.2.0 发布的原始权重](https://github.com/ultralytics/assets/releases/tag/v8.2.0)，例如 `yolov8n-v8loader.pt`。导出时检查文件摘要和全部 80 个 COCO 类别名称。记录精度和性能时保留完整权重名。使用下方命令时替换权重和输出目录，评测参数改用 `--ltrb-pyramid p5`。

```bash
python -m samples.vision.ultralytics_yolo.conversion.export_v9t --weights yolov5n6u.pt --opset 11 --annotation coco/annotations/instances_val2017.json --test-image coco/val2017/000000000139.jpg --output n6u
python -m samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco --model n6u/model.onnx --root coco --ltrb-pyramid p6 --output-dir n6u-fp32
```

### 车牌与 VisDrone 示例权重

使用[原始示例权重](https://github.com/ultralytics/assets/releases/tag/v0.0.0)，导出时省略 `--annotation`。转换脚本核验权重摘要和类别顺序。`solutions_ci_parking_model.pt` 使用 `--head visdrone`，共 10 类。`anpr-demo-model.pt` 使用 `--head plate`，仅检测车牌一类，不识别字符。两者在 C++ 均指定 `--task detect --resize-type 1`。Python 使用 `YOLO26DetectConfig(model_path=path, classes_num=count)`，按模型传入对应类别数。类别名取自导出清单。评测需匹配各自标注，不能套用 COCO 80 类评测。

```bash
python -m samples.vision.ultralytics_yolo.conversion.export_v9t --weights anpr-demo-model.pt --opset 11 --test-image test.jpg --output plate-x5
```

使用[原始验证压缩包](https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip)。评测跳过标注分数为零的行，保留 548 张图片、38,759 个有效目标，按十个类别计算 COCO 框 AP。忽略区域中的预测仍参与计分，因此该协议与 VisDrone 挑战赛有区别。板端使用编译制品并指定 `--backend x5|s100|s100p|s600`。

```bash
python -m samples.vision.ultralytics_yolo.conversion.export_v9t --weights solutions_ci_parking_model.pt --opset 17 --test-image test.jpg --output parking-s
python -m samples.vision.ultralytics_yolo.evaluator.eval_visdrone --archive VisDrone2019-DET-val.zip --model parking-s/model.onnx --output parking-s-fp32
```

### 原版 YOLOv3 锚框检测

使用 Ultralytics YOLOv5 v7.0 发布的三份权重，源码版本和权重摘要见 `samples/vision/yolov5/conversion/prepare_native.py`。按照 YOLOv5 的校准流程生成 640 输入，使用最近邻拉伸和按类别 NMS。Tiny 有两层锚框，其余两款有三层。带 u 后缀的权重使用前一节的 LTRB 流程。板端测评替换为对应编译产物并加上 `--backend x5|s100|s100p|s600`。

| Checkpoint | Export `--variant` | Python `--v3` | C++ `--head` |
|---|---|---|---|
| yolov3.pt | yolov3-v7.0 | base | v3 |
| yolov3-spp.pt | yolov3-spp-v7.0 | spp | v3 |
| yolov3-tiny.pt | yolov3-tiny-v7.0 | tiny | v3-tiny |

```bash
python samples/vision/yolov5/conversion/prepare_native.py export --source v5-v7-source --checkpoint yolov3-tiny.pt --variant yolov3-tiny-v7.0 --calibration v7-cal --output tiny --disable-mkldnn --no-fold --no-ort-optimizations
python -m samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco --model tiny/model.onnx --root coco --v3 tiny --output-dir tiny-fp32
```

### Open Images V7 导出检查

支持检查 YOLOv8n/s/m/l/x、YOLOv8x6 和 YOLO11s 的 `-oiv7.pt` 权重。使用 [Google 类别表](https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv)恢复权重中的 601 类顺序，将稳定的 Google ID 写入清单的 `label_ids`。V7 显示名有变化，不能直接使用 CSV 行号。YOLOv8x6 使用 1280 输入，其他六款使用 640。示例图片仅供导出核对。COCO 的 80 类评估和运行配置不适用于这些图。

```bash
python -m samples.vision.ultralytics_yolo.conversion.export_v9t --weights yolov8n-oiv7.pt --annotation class-descriptions-boxable.csv --test-image coco/val2017/000000000139.jpg --opset 17 --output oiv7-n
```

C++ 检测使用 `--head oiv7`，1280 输入使用 `--head oiv7-p6`。在 oiv7/ 下放置下列三个 CSV 和 validation/ 下的全部 41,620 张 JPEG。板端采集时把 onnx 换成 x5、s100、s100p 或 s600，并指定相应的板端模型和导出清单。可用 `--start` 和 `--count` 分批采集，各模型、各后端使用独立目录。回传后在主机上用 ultralytics 8.4.153 计分。采用扁平类别 AP，群组框按普通框计算，不扩展父类，保留无框图片。结果与 Google Challenge 指标不可直接比较。

- `class-descriptions-boxable.csv`
- `validation-images-with-rotation.csv`
- `validation-annotations-bbox.csv`

```bash
module=samples.vision.ultralytics_yolo.evaluator.eval_open_images
python -m "$module" capture --root oiv7 --manifest oiv7-n/manifest.json --directory predictions --model oiv7-n/model.onnx --backend onnx
python -m "$module" score --root oiv7 --manifest oiv7-n/manifest.json --directory predictions
```

主机可用内存有限时，可在 score 命令中添加 `--low-memory`。该模式保留所有采集回执校验，采用相同的 Ultralytics 扁平类别 AP，通过紧凑存储匹配结果并逐类别、逐 IoU 阈值计算降低内存峰值。详见[评估指南](evaluator/README_cn.md#open-images-v7-low-memory-scoring)。

<a id="directory"></a>
## 目录结构

```text
ultralytics_yolo/
├── conversion/  # 导出与量化配置
├── evaluator/  # 评估程序与指标
├── model/  # 模型文件与下载脚本
├── runtime/  # 推理程序
├── test_data/  # 示例输入
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="support-matrix"></a>
## 支持矩阵

下表列出本 Sample 已发布的模型。单元格为可选模型尺寸，`—` 表示该组合未发布。精度与性能见[评估指南](evaluator/README_cn.md)。

| 模型系列 | 任务 | X5 | S100 | S100P | S600 |
|---|---|---|---|---|---|
| YOLOv5u | detect | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x |
| YOLOv8 / YOLO11 | detect / seg / pose / cls | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x |
| YOLOv9 | detect | t/s/m/c/e | t/s/m/c/e | t/s/m/c/e | s/m/c/e |
| YOLOv9 | seg | c/e | c/e | c/e | — |
| YOLOv10 | detect | n/s/m/b/l/x | n/s/m/b/l/x | n/s/m/b/l/x | n/s/m/b/l/x |
| YOLO12 | detect | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x |
| YOLOv13 | detect | n/s/l/x | — | — | — |
| YOLO26 | detect / seg / pose / cls / obb | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x |

从[模型清单](model/README_cn.md)选择已发布的目标板卡、模型系列、任务和尺度组合。

运行方式：

- Python 提供上表全部系列/任务组合的入口，见[快速开始](#quickstart)。
- C++ 仅实现其中一部分，范围与输出要求见 [C++ 指南](runtime/cpp/README_cn.md)。已知限制：X5 已发布的分割、姿态、旋转框 `.bin` 制品无法通过 C++ 运行时的输出绑定，需用 Python 入口运行；S 系列 YOLOv10 为无 NMS 接口而 C++ detect 路径固定调用 NMS，S 系列 YOLOv10 也需使用 Python 入口（X5 的 YOLOv10 采用 DFL+NMS）。

| 运行契约 | X5 | S100 / S100P / S600 |
|---|---|---|
| 制品 | `.bin` / bayese | `.hbm` / nashe、nashm、nashp |
| NV12 输入 | 一个 packed 缓冲区 | NHWC Y + UV |
| Python 检测 NMS 默认 | 0.70 | 0.45；YOLOv10 无 NMS |
| 分类 CLI 缩放 | YOLO26 拉伸；其余 letterbox | 拉伸 |

<a id="prerequisites"></a>
## 前置条件

需要完整仓库、Python 3、NumPy、OpenCV、SciPy、PyYAML；实际推理还需要匹配板端系统镜像提供的 `hbm_runtime`。请使用与所选制品配套的板端镜像和 SDK。

推理、下载与主机转换环境分开：C++ 需要板端开发库，ONNX/量化编译需要训练与 OE 环境，详见各子目录。help/list/dry-run/download 可在主机运行。板卡身份来自 [平台注册表](../../../docs/release/platforms.json)。

<a id="quickstart"></a>
## 快速开始

从仓库根目录执行。先联网准备模型，再在匹配的 X5 上运行；输入图片已在仓库 test_data 中。

```bash
bash samples/vision/ultralytics_yolo/model/download_model.sh \
  --platform x5 --family yolov8 --task detect --model-size n
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform x5 --family yolov8 --task detect \
  --model-path samples/vision/ultralytics_yolo/model/yolov8n_detect_bayese_640x640_nv12.bin \
  --label-file datasets/coco/coco_classes.names \
  --test-img samples/vision/ultralytics_yolo/test_data/bus.jpg \
  --img-save-path /tmp/yolov8n-x5.jpg
```
其他目标换用对应的模型准备参数和路径，详见 [模型说明](model/README_cn.md)。显式 `--model-path` 不会自动下载；自定义文件名请明确 `--family`。`--target` 是 `--platform` 的别名；推理会校验板卡身份及目标匹配。

无板卡时可检查选择结果，不下载也不推理：

```bash
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform s100 --list-models
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform s600 --family yolo26 --task cls --dry-run
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --target x5 --task detect \
  --asset-id x5:ultralytics_yolo:yolov8n_detect_bayese_640x640_nv12.bin --dry-run
```

<a id="expected-results"></a>
## 预期结果

检测命令打印所选模型、输入协议及检测信息，并将绘制结果写入 `/tmp/yolov8n-x5.jpg`，成功时打印 `[Saved]`。框采用原图像素坐标；类别 ID 从 0 开始。分类打印 Top-K 而不写图片；分割、姿态、OBB 的结果字段见 [Python 文档](runtime/python/README_cn.md)。检测效果示例：

![Reference detection illustration](test_data/ultralytics_YOLO_Detect_demo.jpg)

S 系列检测效果示例：

![Reference S delivery detection illustration](test_data/result_detect.jpg)

YOLO26 检测效果示例（类别 ID 与分数）：

![Reference S YOLO26 delivery detection illustration](test_data/result_detect_yolo26.jpg)

<a id="entry-points"></a>
## 操作与源码入口

- [model](model/README_cn.md) — 模型下载、清单、路径与摘要.
- [runtime/python](runtime/python/README_cn.md) — 任务 CLI、完整参数表、库接入与前/推/后处理.
- [runtime/cpp](runtime/cpp/README_cn.md) — 按任务构建、位置参数、生命周期与测量范围.
- [conversion](conversion/README_cn.md) — 源权重、导出、标定与目标编译.
- [evaluator](evaluator/README_cn.md) — COCO/ImageNet/DOTA、逐任务评估与参考测量.
- [test_data](test_data/README_cn.md) — 随仓输入图片、显示标签表与效果示例.

在 `runtime/python/` 中，`main.py` 是命令行入口，`cli.py` 负责参数声明、发布资产选择与结果打印，`backend.py` 负责模型加载与张量绑定，任务文件（`detect.py`/`segment.py`/`pose.py`/`obb.py`/`classify.py`）实现各任务的前处理、推理与后处理。检测 DFL 与 YOLO26 direct LTRB 使用不同协议，详见 [检测输入/输出](runtime/python/README_cn.md#detection-io)。输入几何来自模型元数据或显式回退值。YOLO26 OBB 使用弧度；X5 类别内 NMS/裁剪与 S 系列目标不同。

<a id="license"></a>
## 许可与来源

Sample 代码遵循仓库 [Apache-2.0 LICENSE](../../../LICENSE)。模型权重和上游训练框架按其自身许可发布，请分别核对。制品地址和发布方 SHA-256 以清单为准。

<a id="readable-example"></a>
<a id="custom-models"></a>
## 自定义模型

先用[转换流程](conversion/README_cn.md)编译自己训练的模型，再按路径运行：

```bash
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform x5 --family yolov8 --task detect \
  --model-path /path/to/my_detect_model.bin \
  --classes-num 80 --label-file /path/to/my_classes.names \
  --test-img samples/vision/ultralytics_yolo/test_data/bus.jpg \
  --img-save-path /tmp/custom-detect.jpg
```

- 显式 `--model-path` 按原样使用，不会触发下载；自定义文件名请同时给出
  `--family`，以便选择匹配的任务协议。
- 未提供 `--label-file` 时结果只显示类别 ID。显式标签文件的条目数与模型
  类别数不符时在推理前报错；自定义 detect/seg/obb 图还需提供匹配的
  `--classes-num`。
- 任务类（`YoloDetect`、`YoloSeg`、`YoloPose`、`YOLO26OBB`、`YoloCls`）可在
  自己的代码中直接调用：`predict` 接受图片路径或 BGR 数组。
  图片路径方式仅检测支持；seg/pose/obb/cls 接受 BGR 数组。
- 数据集指标评估通过[评估器](evaluator/README_cn.md)进行；更多接入示例见
  [docs/architecture/model-examples.md](../../../docs/architecture/model-examples.md)。

### YOLO26 Objects365v1 检测

从仓库根目录执行。支持 n/s/m/l/x 五档预训练权重。X5 使用 opset 11，S100、S100P 和 S600 使用 17。每次使用新目录。该工具显式启用 one-to-one 分支，按权重中的 365 类顺序核对每个尺度的分类分数和边框距离。示例图仅验证导出一致性。请使用 Objects365v1 的对应标注评价准确率。

```bash
python -m samples.vision.ultralytics_yolo.conversion.yolo26.export_objects365_detect \
  --weights yolo26n-objv1-150.pt --opset 11 --image test.jpg --output objv1-detect-n-x5
```

板端 C++ 使用 `--task detect --head objv1`。Python 使用 `YOLO26DetectConfig(model_path=path, classes_num=365, objects365=True)`。输入为 640 × 640 等比例填充图。跨尺度保留最高 300 个位置与类别组合，不做 NMS。显示名称请按导出清单中的 `labels` 读取。
