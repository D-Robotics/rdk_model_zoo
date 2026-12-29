[English](README.md) | 简体中文

# YOLOE PF 评估

在 CPU 上评估本地 ONNX，或在对应板卡上评估编译好的 BIN/HBM。两条路径共用 [Python 解码器](../runtime/python/README_cn.md)。请先准备模型和数据集。

<a id="dataset"></a>
## 数据集与类别映射

按 [COCO 指南](../../../../datasets/coco/README_cn.md) 准备独立验证集图片与实例标注 JSON。

- `images` 需要整数 `id`、相对路径 `file_name`、`width` 和 `height`。
- `categories` 需要整数 `id` 和 `name`。
- `annotations` 计分时需要框、分割标注、面积和 crowd 标记。仅用 `--predictions-only` 导出时可填空列表。

[COCO-80 映射](mapping.coco80.json)为每个类别指定一个 PF 类别。

69 个名称完全匹配，另有 11 个别名，如 suitcase → luggage、cell phone → smartphone 和 dining table → dinning table。

按此映射做全量对比时，两端均使用 `--score-thres 0.001` 并省略 `--limit`。

S 系列 YOLOE-11 和 v8 保留整数 ROI 的零尺寸轴和二值掩码。评测旧版输出时，裁掉零尺寸轴多出的一个缓冲像素，并将 Lanczos 非零值视为前景。其他尺寸不符仍报错，原始框和分数保持不变。

计分前请核对 [4585 类词表](../test_data/classes.names)与数据集中的类别名称。PF 与 COCO 使用不同的编号。

[mapping.example.json](mapping.example.json) 仅包含 person（PF 2163 → COCO 1）和 chair（PF 821 → COCO 62）。请按标注类别扩展。

```json
{
  "vocabulary_sha256": "1a6c943dd251993770e7cf6fed23a38b7ac068f4c8fbc7a0db85cbe0fe5221b3",
  "mapping": [
    {"pf_id": 2163, "pf_name": "person", "category_id": 1, "category_name": "person"},
    {"pf_id": 821, "pf_name": "chair", "category_id": 62, "category_name": "chair"}
  ]
}
```

- 覆盖全部标注类别，PF ID 不能重复。多个 PF 类别可对应同一个数据集类别，预测各自保留，映射后不再做 NMS。
- 报告统计未映射预测数量，计分时排除这些预测。
- `--limit 0` 按数字 ID 顺序处理全部图片，正整数选取前 N 张并标为子集。

JSON 键、ID 或图片路径重复会终止评估。请检查图片能否读取、路径是否在 `--image-dir` 内、尺寸是否与标注一致，再换新目录运行。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── backends.py            # ONNX 与板端推理
├── dataset.py             # COCO 输入及类别映射检查
├── engine.py              # 逐图评估
├── evaluate.py            # 命令行入口
├── tests/                 # 主机测试
├── mapping.coco80.json    # 80 类映射
├── mapping.example.json   # 两类映射示例
├── requirements-host.txt  # CPU 依赖
└── results.py             # 预测文件与指标
```

<a id="environment"></a>
## 环境

CPU ONNX 评估在目标 Python 3.10+ 环境安装主机依赖：

```bash
# cwd: repository root
python3 -m pip install -r samples/vision/yoloe/evaluator/requirements-host.txt
python3 samples/vision/yoloe/evaluator/evaluate.py --help
```

- **主机**安装 ONNX、ONNX Runtime、NumPy、OpenCV、SciPy、PyYAML 和 pycocotools。仅[权重导出](../conversion/README_cn.md)需要 PyTorch。
- **板端**使用镜像自带的 `hbm_runtime`，另装 `pycocotools` 进行 RLE 编码，仅导出预测也需安装。查看帮助无需 SDK 和第三方包。

`CPUExecutionProvider` 关闭图优化，输入为 float RGB NCHW。`--target` 指定前后处理方式。主机评估不模拟 NV12 转换、量化和 BPU 执行。

板端核验硬件、文件 SHA-256 和十路输出。目标、变体和摘要匹配发布清单时按原生配置加载，整数头需要 SCALE 元数据。自编译模型使用 float32 输出。

<a id="command"></a>
## 命令

以下命令均在仓库根目录执行。将路径和 `REPLACE_WITH_64_HEX_SHA256` 替换成实际文件信息。

ONNX 摘要来自 `export.json`；BIN/HBM 使用显式准备文件的摘要，不能拿原发布哈希标识不同的本地转换产物。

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

- 每次指定一个新的可写目录。先加 `--limit 1` 试跑，再去掉限制评测完整验证集。
- `--low-memory` 逐图写入预测，再分别对框和掩码计分。加 `--predictions-only` 可跳过计分，只需图片和类别清单。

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
| `--target`, `--variant` | 必填 | X5 / S100 / S100P / S600 · v8s/m/l, 11s/m/l, 26n/s/m/l/x |
| `--model-path`、`--model-sha256` | 必填 | 本地模型与精确 64 位 SHA-256 |
| `--image-dir`、`--annotation`、`--category-map` | 必填 | 图片、COCO JSON、经过检查的 PF 映射 |
| `--output-dir` | 必填 | 新目录，不覆盖原内容 |
| `--limit` | 0 | 全部图片，或按数字图片 ID 排序后的前 N 张 |
| `--low-memory` | false | 逐图写出并分任务计分 |
| `--predictions-only` | false | 保存预测，不计算指标 |
| `--score-thres` | 0.25 | Sigmoid 置信度阈值，严格位于 0 和 1 之间 |
| `--nms-thres` | null | E11 未指定时用 0.7；E26 拒绝显式 NMS 阈值 |
| `--resize-type` | 1 | Letterbox；E11 也允许 0（拉伸），E26 必须为 1 |
| `--no-morph` | false | 关闭 S E11 在 CLI 中默认启用的掩码形态学；其他路线不启用 |
| `--max-det` | 300 | E26 Top-K 上限，范围 1..8400；E11 只接受原默认值 |
| `--multi-label` | false | E26 每个 anchor 可保留多个类别；E11 拒绝此选项 |
| `--threads` | 2 | ONNX CPU 线程；板端路线拒绝非默认值 |

对比精确率和召回率时请记录数据集和阈值。E11 使用类别内 NMS，E26 使用 Top-K。X5 E11 输出整图掩码，S E11 和 E26 输出 ROI 掩码。

<a id="metrics"></a>
## 指标与可比性

`pycocotools.COCOeval` 针对选中图片与全部标注类别计算 bbox 和 segm AP/AR。AP 为比例，未定义的尺寸或类别项保留 `-1`。

每项指标附带 IoU 阈值、召回采样点数、面积标签、图片和类别 ID 以及检测上限。COCO 的 maxDets 默认为 `[1,10,100]`。E26 默认最多保留 300 个候选。

预测为空时仍按空检测计分：存在真值则 AP 为零，不跳过。选中图片完全没有非 crowd 真值时，指标模式失败并提示使用 predictions-only；不会用无标注图片制造精度值。

掩码按原图尺寸编码。ROI 需匹配裁剪后向零取整的框边界，整图掩码需匹配原图宽高。评估器不缩放掩码。

框和掩码分文件保存，COCO 用 RLE 像素计算分割面积。

对比时保持模型与权重、图片、类别映射、板卡协议、预处理、阈值及指标设置一致。分别检查主机浮点、板端量化和舍入造成的 Top-K 排序差异。

逐图耗时包括预处理、推理、后处理和 COCO/RLE 编码，不含图片与 JSON 文件读写。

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

`metric_scope` 区分全量、子集和未计分。判断精度是否达标前，先核对已处理与选中数量，检查未映射预测。

状态为 `predictions-only`、`evaluated` 或 `failed`。

<a id="reference-results"></a>
## 参考结果

下表为发布模型的 Runtime 耗时，不含前后处理。本地编译模型请单独测速。

| 发布模型 | 板卡 | Runtime 延迟 / FPS | P50 / P95 |
| --- | --- | --- | --- |
| YOLOE-11s PF | X5 | 146.16 ms / 6.84 | 144.72 / 152.73 ms |
| YOLOE-11m PF | X5 | 177.14 ms / 5.65 | 176.17 / 182.54 ms |
| YOLOE-11l PF | X5 | 189.97 ms / 5.26 | 187.99 / 196.30 ms |
| YOLOE-26n PF | S100 | 4.943 ms / 200.74 | 未发布 |
| YOLOE-26s PF | S100 | 9.944 ms / 100.08 | 未发布 |
| YOLOE-26m PF | S100 | 11.765 ms / 84.55 | 未发布 |
| YOLOE-26l PF | S100 | 13.417 ms / 74.18 | 未发布 |
| YOLOE-26x PF | S100 | 22.013 ms / 45.31 | 未发布 |

- **X5** — RDK X5 V1.0、OS 3.4.1-rp1.0.2、libdnn 1.24.5/HBRT 3.15.55、1000 MHz。单线程 `core_id=1`（BPU core 0），固定 NV12，三轮各预热 10 帧、计时 200 帧。
- **S100** — V1P0、OS 4.0.5-Beta、UCP 3.13.6/HBRT 4.7.5、OE 3.7.0 INT8 KL、2026-09-08、预热后计时 200 帧、`thread_num=1/core_id=0`。

### X5 内存预算

- 64 通道 DFL 模型的十路 FLOAT32 输出每流占 153.12 MiB。两套输出占 306.24 MiB，320 MiB CMA/ION 池仅余 13.76 MiB 供模型及运行时使用。
- 此配置请使用单流。11s 双线程运行时 ION 内存不足。
- 11l 使用 INT16 分类头时，双流运行后 320 MiB 专用内存池仅余 40 KiB。增加相机前请检查剩余内存。

### RDK X5 与 X5 Module

下表为另一组配置的参考结果，按模型和线程数单独列出。

| 模型 | 尺寸（像素） | 类别数 | 参数量 (M)/FLOPs (B) | BPU 延迟与吞吐量（线程数） | Python 后处理耗时 |
|---------|---------|-------|---------|---------|----------|
| YOLOE-11S-Seg | 640×640 | 4585 | 13.69 M | 142.9 ms / 7.0 FPS (1 thread) <br/> 149.5 ms / 13.3 FPS (2 threads) <br/> 167.4 ms / 17.8 FPS (3 threads) | 300 ms |

<a id="boundaries"></a>
## 适用范围与检查

用带标注的验证集计算 COCO AP。请一并记录数据划分、权重和编译模型摘要、词表及类别映射。仅修改标签文件无法增加类别。
