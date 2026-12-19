[English](README.md) | 简体中文

# YOLOE PF 评估


本地模型评估使用与[运行时](../runtime/python/README_cn.md)相同的后处理。ONNX 在 CPU 上运行。板端需要对应 SDK 和本地 BIN/HBM。评估器不下载模型或数据集，也不编译模型。

<a id="dataset"></a>
## 数据集与类别映射

使用独立验证集，格式为包含 `images`、`categories`、`annotations` 的 COCO 实例标注。图片需要整数 `id`、相对路径 `file_name`、`width`、`height`；类别需要整数 `id` 和 `name`。框/掩码计分需要有效的实例框、分割标注、面积和 crowd 标记。只导出预测时，可以提供 annotations 为空的图片/类别清单。数据准备参考统一的 [COCO](../../../../datasets/coco/README_cn.md) 指南；数据集不随本仓库提供。
[COCO-80 映射](mapping.coco80.json)为每个 COCO 类别指定一个 PF 类别。69 个名称精确匹配，其余 11 个使用显式别名，包括 suitcase → luggage、cell phone → smartphone、dining table → dinning table。此映射用于本仓库的成对比较，不能直接等同于上游开放词表指标。全量对比时两端使用相同的映射和 `--score-thres 0.001`，省略 `--limit`。

S 系列 YOLOE-11 的 Lanczos 掩码按非零值转为前景，整数框某个维度为零时裁掉临时缓冲区在该维度保留的一个像素。原始框和分数保留。该处理只用于评测，其他尺寸不符仍报错。


PF 类别 ID **不是 COCO category ID**。必须提供经过检查的映射，以固定 [4585 类词表](../test_data/classes.names)为依据，同时核对源/目标名称。[mapping.example.json](mapping.example.json) 演示 person（PF 2163 → COCO 1）和 chair（PF 821 → COCO 62）；它只有两个类别，**不是完整 COCO-80 映射**。请按自己的标注类别扩展或替换：

```json
{
  "vocabulary_sha256": "1a6c943dd251993770e7cf6fed23a38b7ac068f4c8fbc7a0db85cbe0fe5221b3",
  "mapping": [
    {"pf_id": 2163, "pf_name": "person", "category_id": 1, "category_name": "person"},
    {"pf_id": 821, "pf_name": "chair", "category_id": 62, "category_name": "chair"}
  ]
}
```

标注中的每个类别都必须覆盖，不隐式启用部分类别计分。PF ID 不能重复，但允许显式声明多个 PF 类映射到同一数据集类别；这些预测仍独立保留，映射后不追加 NMS。未映射的 PF 预测不参与数据集结果，数量会记录在报告中。名称校验能防止编号漂移，不能替用户证明语义映射正确。

按数字图片 ID 排序执行。`--limit 0` 表示全部，正整数表示前 N 张并将指标标记为子集。重复 JSON key、重复 ID/图片路径、越出 `--image-dir` 的路径、不可读图片和标注尺寸不符都会失败；不跳过困难或无效图片。每次运行使用新的输出目录。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── backends.py  # Python 脚本
├── dataset.py  # Python 脚本
├── engine.py  # Python 脚本
├── evaluate.py  # Python 脚本
├── mapping.example.json  # 结构化数据
├── requirements-host.txt  # 源码或数据文件
└── results.py  # Python 脚本
```

<a id="environment"></a>
## 环境

CPU ONNX 评估在目标 Python 3.10+ 环境安装主机依赖：

```bash
# cwd: repository root
python3 -m pip install -r samples/vision/yoloe/evaluator/requirements-host.txt
python3 samples/vision/yoloe/evaluator/evaluate.py --help
```

依赖包含 ONNX/ONNX Runtime、NumPy、OpenCV、SciPy、PyYAML 和 pycocotools；只有[权重导出](../conversion/README_cn.md)需要 PyTorch。板端沿用运行时前提和系统镜像提供的 `hbm_runtime`，另安装 `pycocotools`。仅导出预测也需要它完成 RLE 编码。帮助命令无需这些第三方包或板端 SDK。

主机 ONNX 后端使用 `CPUExecutionProvider`，显式关闭图优化，与导出检查一致。输入为 float RGB NCHW，**不模拟 NV12 往返、量化或 BPU 执行**。主机上的 `--target` 选择按目标区分的前后处理协议，不表示当前电脑就是该板卡。板端会核验硬件、文件 SHA-256 和十路输出。文件摘要与目标板和变体的发布清单完全一致时，评估器使用该模型的运行时配置，整型输出需要有效的 SCALE 元数据。自行转换的模型仍须提供 float32 输出。

<a id="command"></a>
## 命令

以下命令均在仓库根目录执行。将路径和 `REPLACE_WITH_64_HEX_SHA256` 替换成实际本地模型身份。ONNX 摘要来自 `export.json`；BIN/HBM 使用显式准备文件的摘要，不能拿原发布哈希标识不同的本地转换产物。

CPU ONNX 框/掩码评估：

```bash
python3 samples/vision/yoloe/evaluator/evaluate.py \
  --backend onnx --target s100 --variant 26n \
  --model-path /work/export26n/yoloe_26n_seg_pf.onnx \
  --model-sha256 REPLACE_WITH_64_HEX_SHA256 \
  --image-dir /data/coco/val2017 \
  --annotation /data/coco/annotations/instances_val2017.json \
  --category-map /data/coco/pf-category-map.json \
  --output-dir /work/evaluation-26n
```

只导出预测、不计分时，增加 `--predictions-only` 并使用新输出目录；仍需要 COCO 格式图片/类别清单，但可以没有真值。流程检查可加 `--limit 1`，正式验证目标 split 时移除限制。子集或只导出预测的结果仅覆盖所选范围；完整数据集精度在完整 split 上运行取得。

在对应板卡上指定已发布的模型或自行转换的浮点输出模型。下例使用后者。

```bash
python3 samples/vision/yoloe/evaluator/evaluate.py \
  --backend board --target s100 --variant 26n \
  --model-path /models/yoloe_26n_float.hbm \
  --model-sha256 REPLACE_WITH_64_HEX_SHA256 \
  --image-dir /data/coco/val2017 \
  --annotation /data/coco/annotations/instances_val2017.json \
  --category-map /data/coco/pf-category-map.json \
  --output-dir /work/evaluation-board-26n
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--backend` | 必填 | `onnx` CPU 或 `board`，不自动推断 |
| `--target`, `--variant` | 必填 | X5 / S100 / S100P / S600 · 11s/m/l, 26n/s/m/l/x |
| `--model-path`、`--model-sha256` | 必填 | 本地模型与精确 64 位 SHA-256 |
| `--image-dir`、`--annotation`、`--category-map` | 必填 | 图片、COCO JSON、经过检查的 PF 映射 |
| `--output-dir` | 必填 | 新目录，不覆盖原内容 |
| `--limit` | 0 | 全部图片，或按数字图片 ID 排序后的前 N 张 |
| `--predictions-only` | false | 保存预测，不计算指标 |
| `--score-thres` | 0.25 | Sigmoid 置信度阈值，严格位于 0 和 1 之间 |
| `--nms-thres` | null | E11 未指定时用 0.7；E26 拒绝显式 NMS 阈值 |
| `--resize-type` | 1 | Letterbox；E11 也允许 0（拉伸），E26 必须为 1 |
| `--no-morph` | false | 关闭 S E11 在 CLI 中默认启用的掩码形态学；其他路线不启用 |
| `--max-det` | 300 | E26 Top-K 上限，范围 1..8400；E11 只接受原默认值 |
| `--multi-label` | false | E26 每个 anchor 可保留多个类别；E11 拒绝此选项 |
| `--threads` | 2 | ONNX CPU 线程；板端路线拒绝非默认值 |

阈值影响精确率和召回率。默认值与演示 CLI 对齐；调整阈值后请记录所用值与数据集。E11 使用类别内 NMS；E26 使用 Top-K、无 NMS。X5 E11 输出整图掩码，S E11/E26 输出 ROI 掩码；所有路线共用运行时解码，不维护另一套评估算法。

<a id="metrics"></a>
## 指标与可比性

`pycocotools.COCOeval` 在选中图片 ID 和全部标注类别上分别计算 bbox、segm AP/AR。AP 为比例，不是百分数；无法定义的尺寸/类别项保留 `-1`，不改成零。实际 IoU 阈值、召回采样点数量、面积标签、图片/类别 ID 和最大检测数设置随指标保存。COCO 默认 maxDets `[1,10,100]` 与 E26 模型默认 300 候选上限是不同设置。

预测为空时仍按空检测计分：存在真值则 AP 为零，不跳过。选中图片完全没有非 crowd 真值时，指标模式失败并提示使用 predictions-only；不会用无标注图片制造精度值。

掩码按原图几何编码。ROI 必须严格匹配裁剪后、整数截断的框边界；整图掩码必须匹配图片宽高，尺寸不符时先检查运行时的几何还原设置。框与掩码结果分文件保存，让 COCO 分割面积来自 RLE 像素，而非包围框面积。

比较两次运行时，模型/权重身份、图片、类别映射、目标协议、预处理、阈值和指标设置必须对应。主机浮点、板端量化和浮点舍入引起的 Top-K 排序差异是不同的对照。逐图墙钟时间覆盖前处理、前向推理、后处理和 COCO/RLE 编码，不含图片/JSON 文件 I/O，不是 BPU-only 延迟，也不是规范的性能基准。

<a id="outputs"></a>
## 输出与失败处理

成功退出 0，已处理的失败退出 2；初始化错误可能发生在输出目录建立前。开始数据集执行后，`evaluation.json` 会记录最终状态和错误，每张完成图片的证据及时落盘。

| 文件 | 内容 |
| --- | --- |
| `evaluation.json` | 模型/标注/映射身份、配置、环境、计数、选中 ID、指标、状态 |
| `annotations.json`、`category-map.json` | 校验过的输入快照，同时记录原文件和快照摘要 |
| `images.jsonl` | 逐图 ID/路径/SHA、尺寸、预测/映射数量、墙钟时间 |
| `bbox-predictions.json` | COCO 图片/类别 ID、分数、`[x,y,width,height]` |
| `segm-predictions.json` | COCO 图片/类别 ID、分数、RLE 掩码，不含 bbox 字段 |
| `metrics.log` | 请求计分时的完整 COCO 输出 |
| `*-predictions.partial.json` | 图片中途失败时显式保存的部分预测，不当作完整运行计分 |

状态为 `predictions-only`、`evaluated` 或 `failed`；`metric_scope` 区分全部标注图片、选中子集和未请求指标。引用数字前检查已处理/选中数量及未映射预测。应用场景的精度阈值由发布流程确定。

<a id="reference-results"></a>
## 参考结果

下表为发布量化制品的 Runtime-only 参考测量；本地编译的浮点模型在各自编译后另行测量：

| 发布模型 | 板卡 | Runtime 延迟 / FPS | P50 / P95 |
| --- | --- | --- | --- |
| E11s | X5 | 146.16 ms / 6.84 | 144.72 / 152.73 ms |
| E11m | X5 | 177.14 ms / 5.65 | 176.17 / 182.54 ms |
| E11l | X5 | 189.97 ms / 5.26 | 187.99 / 196.30 ms |
| E26n | S100 | 4.943 ms / 200.74 | 未发布 |
| E26s | S100 | 9.944 ms / 100.08 | 未发布 |
| E26m | S100 | 11.765 ms / 84.55 | 未发布 |
| E26l | S100 | 13.417 ms / 74.18 | 未发布 |
| E26x | S100 | 22.013 ms / 45.31 | 未发布 |

X5 条件：RDK X5 V1.0、OS 3.4.1-rp1.0.2、libdnn 1.24.5/HBRT 3.15.55、1000 MHz、单线程/core_id=1（BPU core 0）、固定 NV12，三轮、每轮 10 帧 warmup 加 200 帧计时。11s 双线程测试因 ION 分配错误失败。

S100 参考条件：V1P0、OS 4.0.5-Beta、UCP 3.13.6/HBRT 4.7.5、OE 3.7.0 INT8 KL、2026-09-08、200 帧/warmup、`thread_num=1/core_id=0`。

predictions-only 模式为指定图片与类别清单导出检测和掩码。计算 COCO AP 时，提供实例真值及明确的 PF 到数据集类别映射。各模型路线分别记录权重和制品摘要。


## 补充参考数据

各表按发布时的模型、板卡和测量条件列出，不同配置的数据分别保留。


### RDK X5 & RDK X5 Module

| Model | Size (pixels) | Number of Classes | Parameters(M)/FLOPs(B) | BPU Latency/BPU Throughput (threads) | Post-processing Time<br/>(Python) |
|---------|---------|-------|---------|---------|----------|
| YOLOE-11S-Seg | 640×640 | 4585 | 13.69 M | 142.9 ms / 7.0 FPS (1 thread  ) <br/> 149.5 ms / 13.3 FPS (2 threads) <br/> 167.4 ms / 17.8 FPS (3 threads)  | 300 ms |

<a id="boundaries"></a>
## 适用范围与检查

真实板端/SDK/OE 评估、独立验证集 mAP 与性能测试在各自环境中执行。CPU RGB 评估不包含 NV12 转换影响；固定词表、映射与模型字节必须配套，编辑词表不会获得新类别。

模型 AP 使用带标注的验证集计算，并记录数据划分、权重、编译模型与类别映射。

<!-- BEGIN CPU S CONVERSIONS 20261104 -->

## Additional CPU PTQ S profiles (2026-11-04)

These exact trained-checkpoint exports passed the source host gate and the full-output CPU source/CPU SDK gate (three frozen images plus deterministic random input, atol=1e-4, rtol=1e-3). Each target has its own INT16 PTQ, compiler metadata, OE report and checksum in `converted_targets_20261103.json`. Compiler estimates describe conversion; board accuracy, Runtime 1/2 concurrency and C++ 1/2 streams remain not run.

Models and intermediate outputs stay on dev-server. The Mac holds code and metadata only; Archive uploads stream from server files without a local model copy.

| Target | Native variant | Manifest filename | SHA-256 | Bytes |
|---|---|---|---|---:|
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `6582c867d89472f3b5c6aed29944fb15768fcc07adb376965dd831c617a0ed30` | 167799968 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `9358de5bc440818e81cd51fbdf669e68b65dbc32060b95fabc7304e5238ad0f2` | 174226456 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-p/yoloe_26n_seg_pf_nashp_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `bd831c5607a7091c19d63ba4e8ffa0db41d9b818f3a65139550fb19010253efd` | 12553336 |
| s600 | `11s-int16-cal32-cpuptq-s-o1-20261103` | `s:yoloe11_seg:nash-p/yoloe_11s_seg_pf_nashp_640x640_nv12_float_20261103_o1_cpuptq.hbm` | `d0f400a5e1f7d9fe59cbde4b0b0b9841c16b19588d67b660bd7305dfeb5520e5` | 54169136 |

<!-- END CPU S CONVERSIONS 20261104 -->

### YOLOE-26 固定文本提示

使用固定 COCO 80 类的导出清单。板端执行以下命令，替换模型、清单和验证集路径。将输出目录完整复制到主机后，在相同的 COCO val2017 上执行第二条命令。评分前会核对全部 5,000 张图像、标注和预测文件的摘要。

```bash
python3 -m samples.vision.ultralytics_yolo.evaluator.eval_yoloe_prompt --backend s100 --model model.hbm --manifest manifest.json --root coco --output capture --capture-only
python3 -m samples.vision.ultralytics_yolo.evaluator.eval_yoloe_prompt score capture --root coco
```

使用通用 C++ 运行时测端到端性能时，指定 `--task segment --score-thres 0.001 --nms-thres 0.7 --max-det 300`。免提示模型沿用独立的词表映射流程。
