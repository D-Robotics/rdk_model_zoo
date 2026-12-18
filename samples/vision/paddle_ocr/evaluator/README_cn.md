[English](README.md) | 简体中文

# PaddleOCR 记录评估

`evaluate.py` 比较保存下来的检测器/识别器记录。它不加载 `hbm_runtime`、
不重跑模型、不下载数据集、不定义新的精度协议——它是板端运行之后、
图像集与标注都已就绪时使用的工具。

<a id="dataset"></a>
## 数据集

随仓形态下不适用：示例附带演示图像而非标注语料，数据集级精度需按下文
提供标注记录后评测。评估器消费两个用户提供的记录文件，描述同一批图像的
预测与真值。每个输入可以是单个 JSON 对象、JSON 数组或每行一个对象的
JSONL；`image` 为首选标识（接受 `image_id` 与 `id` 别名；都没有时用
行号/序号）。每条记录必须包含对齐的 `boxes` 与 `texts` 列表；框为
多边形 `[[x, y],...]`，也接受多一层 OpenCV 轮廓嵌套
（`[[[x, y],...]]`）。

真值示例：

```json
{"image":"street-001.jpg","boxes":[[[20,30],[180,30],[180,70],[20,70]]],"texts":["RDK"]}
```

Python 的 JSON 结果加上 `image` 字段即为预测对象，或按每行
一图组成 JSONL：

```json
{"image":"street-001.jpg","target":"s100","boxes":[[[21,31],[179,31],[179,69],[21,69]]],"texts":["RDK"]}
```

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── evaluate.py  # Python 脚本
```

<a id="environment"></a>
## 环境

仅需带标准库的主机 Python 3——不需要板端 SDK、OpenCV 或模型文件。
按下方路径可在任意目录执行。

<a id="command"></a>
## 评估命令

```bash
python3 samples/vision/paddle_ocr/evaluator/evaluate.py \
  --ground-truth /data/labels.jsonl \
  --predictions /data/predictions.jsonl \
  --iou-threshold 0.5 \
  --output /data/paddleocr-evaluation.json
```

`--iou-threshold` 默认 `0.5`；`--output` 可选——报告总是打印到
stdout。逐图匹配按输入顺序遍历真值框，在达到阈值的未用预测中取 IoU
最高者；IoU 相同时保持预测文件顺序。

<a id="metrics"></a>
## 指标

| 指标 | 定义 | 条件 |
| --- | --- | --- |
| 检测 precision / recall / F1 | 匹配数与总数之比 | 按配置的 IoU 阈值；多边形 IoU 在轴对齐外接框上计算，与本示例的框级输出一致 |
| 未匹配计数 | 无匹配的真值与预测 | 每次运行 |
| 识别 `exact_rate` | IoU 匹配区域上字符串完全相等占比 | 仅匹配区域 |
| 识别 `normalized_similarity` | 1 − Levenshtein / max(len)，分母最小为 1 | 仅匹配区域 |
| 识别状态 | `not_run` 且数值为零 | 无匹配区域时 |

空真值记录合法，不产生隐式分数。

<a id="outputs"></a>
## 输出

JSON 报告（stdout，指定 `--output` 时另写文件），含真值/预测/匹配
总数、未匹配计数、检测 precision/recall/F1 及上表所述 `recognition`
对象。两份输入记录文件与报告一并留作评估证据。

<a id="reference-results"></a>
## 参考结果

Python 默认与保持长宽比两条管线（含下载脚本）在 X5 与 S100 上运行，
对照基于各阶段张量及其解码结果——多边形框与识别文本；S100 C++ 构建将识别
结果渲染到输出图像。各平台的
检测/识别延迟与 FPS 用[转换说明](../conversion/README_cn.md)中针对
det/rec 制品的 `hrt_model_exec perf` 命令测量。

### PP-OCRv3 参考吞吐（ICDAR2019-ArT）

以下测量使用 ICDAR2019-ArT。参数量与 BPU 吞吐对应原发布 PP-OCRv3 模型；SDK、固件、线程数和时钟设置未注明。

#### RDK X5 与 RDK X5 Module

| Model(public) | size(pixels) | Parameter | BPU throughput |
| ------------ | ------- | ----- | ---------- |
| PP-OCRv3_det | 640x640 | 3.8 M | 158.12 FPS |
| PP-OCRv3_rec | 48x320  | 9.6 M | 245.68 FPS |

![PP-OCRv3 X5 example](../test_data/readme_img/ppocrv3_x5.png)

#### RDK X3 与 RDK X3 Module 原部署测量

此表对应原 X3 制品。当前示例的板卡与模型要求见[支持矩阵](../README_cn.md#support-matrix)。

| Model(public) | size(pixels) | Parameter | BPU throughput |
| ------------ | ------- | ----- | ---------- |
| PP-OCRv3_det | 640x640 | 3.8 M | 41.96 FPS |
| PP-OCRv3_rec | 48x320  | 9.6 M | 78.92 FPS |

![PP-OCRv3 X3 example](../test_data/readme_img/ppocrv3_x3.png)

<a id="boundaries"></a>
## 适用范围

评估器度量用户提供的记录；绝不把随仓演示图像变成精度声明。它不做
推理、不校验制品——运行时/板端保真证据单独保存（见上表）。真实语料
上的识别质量需要用户提供的标注语料与按目标的实测。

### PP-OCRv6 medium 独立整词准确率

从[固定版本的 IIIT5K 镜像](https://huggingface.co/datasets/MiXaiLL76/IIIT5K_OCR/tree/d0a25a5bd51d121ae00ac59bfbabdc15381bd9f5/data)取得普通 train 和 test 两份 parquet 文件，保留原文件名。数据集介绍见 [IIIT Hyderabad](https://cvit.iiit.ac.in/research/projects/cvit-projects/the-iiit-5k-word-dataset)。

在仓库根目录执行。主机解包依赖 DuckDB。静态 ONNX 文件见[转换说明](../conversion/README_cn.md)。

```bash
python -m samples.vision.paddle_ocr.evaluator.prepare_iiit5k --source parquet --output iiit5k
python -m samples.vision.paddle_ocr.conversion.prepare_v3_calibration \
  --role rec --images iiit5k/train --output calibration --count 100
python -m samples.vision.paddle_ocr.evaluator.eval_v6_rec --data iiit5k \
  --dictionary samples/vision/paddle_ocr/test_data/s100/ppocrv6_dict.txt \
  --model medium-check/rec.onnx --backend onnx --output fp32
```

板端使用相同的 test.json 和 test 目录，替换模型、后端和输出目录。BGR 输入按比例缩放至高 48，宽最多 320，归一化到 [-1,1] 后在右侧补零。校准从 2,000 张训练图中取 100 张。全量评测使用 3,000 张测试图，采用 CTC 贪心解码，禁用词典纠错。分别统计整词精确匹配和 Unicode casefold 后的匹配率，保留空格和标点。对比浮点和板端结果前核对输入张量摘要。本项仅评估已裁剪单词的识别能力。

### PP-LCNet x0.25 文本行方向

[运行命令和权重](README.md#pp-lcnet-x025-text-line-orientation)。使用 IIIT5K 前 50 张训练图及 180° 副本校准。按板卡选用 conversion/recipes/pplcnet-ori-*.yaml，X5 使用 ori-x5.onnx，其余使用 model.onnx，编译时统一挂载为 model.onnx。板端传入对应制品和 --backend。核对输入张量摘要后再比较精度。派生测试假设 3,000 张原图均为正向，每张另生成一个旋转副本，分别报告两个方向与合计 6,000 次预测的准确率。
