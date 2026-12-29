[English](README.md) | 简体中文

# PaddleOCR 记录评估

`evaluate.py` 对比已保存的预测与标注，计算检测和识别指标。

<a id="dataset"></a>
## 数据集

为同一批图像分别准备标注文件和预测文件。每份文件可以是单个 JSON 对象、JSON 数组或每行一张图的 JSONL。

- 用 `image` 标识图像，也可用 `image_id` 或 `id`。省略时按记录序号匹配。
- `boxes` 和 `texts` 按顺序一一对应。多边形框可写成 `[[x, y], ...]`，也可保留 OpenCV 的外层嵌套 `[[[x, y], ...]]`。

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
以下命令从仓库根目录执行。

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
| 识别状态 | 无可比较的文本，数值为零 | 无匹配区域时 |

空真值记录合法，不产生隐式分数。

<a id="outputs"></a>
## 输出

JSON 报告（stdout，指定 `--output` 时另写文件），含真值/预测/匹配
总数、未匹配计数、检测 precision/recall/F1 及上表所述 `recognition`
对象。

<a id="reference-results"></a>
## 参考结果

在目标板上分别测量检测和识别模型的延迟与吞吐量。以下命令从 PP-OCRv6 的编译目录执行，模型路径见[转换说明](../conversion/README_cn.md#compile)。

```bash
hrt_model_exec perf --model_file model_output/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm
hrt_model_exec perf --model_file model_output/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm
```

### PP-OCRv3 参考吞吐（ICDAR2019-ArT）

以下测量使用 ICDAR2019-ArT。参数量与 BPU 吞吐对应原发布 PP-OCRv3 模型；SDK、固件、线程数和时钟设置未注明。

#### RDK X5 与 RDK X5 Module

| 模型 | 输入 | 参数量 | BPU 吞吐 |
| ------------ | ------- | ----- | ---------- |
| PP-OCRv3_det | 640x640 | 3.8 M | 158.12 FPS |
| PP-OCRv3_rec | 48x320  | 9.6 M | 245.68 FPS |

![PP-OCRv3 X5 example](../test_data/readme_img/ppocrv3_x5.png)

#### RDK X3 与 RDK X3 Module 原部署测量

此表对应原 X3 制品。当前示例的板卡与模型要求见[支持矩阵](../README_cn.md#support-matrix)。

| 模型 | 输入 | 参数量 | BPU 吞吐 |
| ------------ | ------- | ----- | ---------- |
| PP-OCRv3_det | 640x640 | 3.8 M | 41.96 FPS |
| PP-OCRv3_rec | 48x320  | 9.6 M | 78.92 FPS |

![PP-OCRv3 X3 example](../test_data/readme_img/ppocrv3_x3.png)

<a id="boundaries"></a>
## 适用范围

评估结果对应输入文件中的图像和标注。比较不同板卡或模型时，请使用相同的数据集和 IoU 阈值。
