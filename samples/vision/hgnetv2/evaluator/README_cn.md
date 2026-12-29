[English](README.md) | 简体中文

# HGNetV2 评测

<a id="dataset"></a>
## 数据集

用随附的 `sandbar.JPEG` 检查单图推理。评测数据集精度时，按[数据准备说明](../../../../datasets/imagenet/README_cn.md)准备 ImageNet ILSVRC2012 验证集，共 50,000 张图像、1,000 个类别。

根据验证集标注为每张图片指定从 0 开始的类别索引。`datasets/imagenet/imagenet_classes.names` 用于将类别索引映射到显示名称。

`eval.py` 递归扫描 JPG、JPEG 和 PNG 文件。用 UTF-8 CSV 记录相对 `--image-path` 的路径及类别索引（0–999），表头可省略。对于 `/data/imagenet-val/n01440764/example.JPEG`，可在 `/data/imagenet-labels.csv` 中写入以下内容。

```text
image:file,category
n01440764/example.JPEG,0
```

请使用真实标注。读取时路径中的反斜杠会转为正斜杠。缺少字段、类别非法或同一路径对应多个类别都会报错，CSV 未列出的图片计为未匹配。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── eval.py  # Python 脚本
```

<a id="environment"></a>
## 环境

按 [Python 环境说明](../runtime/python/README_cn.md#environment)准备板端依赖。以下命令均在 X5 的仓库根目录执行。

`eval.py` 使用 `ClassificationTask` 和 `RuntimeModelRunner`。主机上无需板端 SDK 即可运行 `--help`。

<a id="command"></a>
## 评测命令

下载模型，查看单图预测排名前五的类别。

```bash
bash samples/vision/hgnetv2/model/download.sh x5 b0
python3 samples/vision/hgnetv2/runtime/python/main.py --target x5 --variant b0 \
  --test-img samples/vision/hgnetv2/test_data/sandbar.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names --top-k 5
```

重复运行时，固定板卡、模型文件、图像、缩放方式、K 值和调度参数。比较格式化前的类别 ID 和分数，类别 ID 应一致，分数差应在 1e-5 以内。若第 K 名出现同分，按类别 ID 核对分数。

使用同一模型评测验证集。耗时随图片数量增加，可先将 `--limit` 设为较小的正整数。

```bash
python3 samples/vision/hgnetv2/evaluator/eval.py \
  --target x5 --variant b0 \
  --image-path /data/imagenet-val --val-csv /data/imagenet-labels.csv \
  --resize-type 0 --top-k 5 --limit 0 \
  --json-save-path outputs/hgnetv2-b0-evaluation.json
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--target` | auto | X5 评测可选 `auto` 或 `x5` |
| `--variant` | null | 可选 `b0`（默认）、`b1`、`b2`、`b3`、`b4` |
| `--asset-id` | null | 自定义模型路径对应的完整发布标识 |
| `--model-path` | null | 已下载的本地模型文件，须同时指定 `--asset-id` |
| `--image-path` | 必填 | 递归扫描的图像根目录 |
| `--val-csv` | 必填 | 相对路径和类别索引 CSV |
| `--label-file` | `""` | 可选的类别名文件 |
| `--json-save-path` | hgnetv2_cls_results.json | JSON 报告路径，同名文件会被覆盖 |
| `--limit` | 0 | 匹配标注前取排序后的前 N 张，0 表示全部 |
| `--top-k` | 5 | 评测的 K 值，范围 1–1000 |
| `--topk` | 5 | `--top-k` 的别名 |
| `--resize-type` | 0 | `0` 直接缩放，`1` 等比缩放后填充。b0–b4 单图推理默认用 `1`。 |
| `--priority` | 0 | 调度优先级，范围 0–255 |
| `--bpu-cores` | [0] | 一个或多个 BPU 核编号 |

<a id="metrics"></a>
## 指标

- `top1_acc` 统计第一名与标注一致的比例，`topk_acc` 统计前 K 名包含标注类别的比例。分母均为 `successful_inferences`。
- 仅当 K=5 时才写入 `top5_acc`。没有成功推理时，精度为 `null`。
- `fps` 为成功推理数除以循环耗时，包含读图、前处理、推理和后处理，不含模型加载和目录、CSV 扫描。计时前不做预热。

<a id="outputs"></a>
## 输出

评测器打印 JSON 并保存到 `--json-save-path`。报告包含模型、目标板卡、数据路径、配置、总耗时 `elapsed_seconds` 和逐图错误 `errors`。

`status` 可为 `complete`、`partial` 或 `no-results`。有成功推理且无失败图片时退出码为 0，即使部分图片未匹配。存在失败图片或所有路径都未匹配时退出码为 2。所有路径都未匹配时不会写出报告。

<a id="reference-results"></a>
## 参考结果

下列 X5 发布数据对应 `b0`, `b1`, `b2`, `b3`, `b4`。

X5 发布数据（x5-v1.1.3）。

条件：X5 CPU 8×A55@1.8GHz 性能模式、BPU Bayes-e@1GHz。Float Top-1 为
量化前 ONNX，Quant Top-1 为部署结果；单线程延迟为单帧单 BPU 核，
多线程延迟和 FPS 使用并发提交。发布记录未说明数据子集、预热或重复
次数。

比较时请使用相同的数据子集，记录预热、重复次数、板卡模式和并发设置。

| 模型 | 输入尺寸 | 参数量 (M) | 浮点 Top-1 | 量化 Top-1 | 单线程延迟 (ms) | 多线程延迟 (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HGNetv2_b0 | 224x224 | 6.0 | 77.342 | 72.17 | 1.96 | 3.29 | 902.09 |
| HGNetv2_b1 | 224x224 | 6.34 | 78.872 | 73.47 | 2.41 | 3.89 | 760.13 |
| HGNetv2_b2 | 224x224 | 11.2 | 81.578 | 75.55 | 3.52 | 7.41 | 401.16 |
| HGNetv2_b3 | 224x224 | 16.3 | 82.916 | 76.51 | 4.53 | 10.37 | 287.27 |
| HGNetv2_b4 | 224x224 | 19.8 | 83.694 | 81.93 | 5.29 | 12.32 | 241.94 |

<a id="boundaries"></a>
## 适用范围

完整验证集使用 `--limit 0`。确认 `total_images_scanned`、`matched_to_gt` 和 `successful_inferences` 均为 50,000，`unmatched_images` 和 `failed_images` 均为 0。评测循环帧率与上表多线程吞吐量的计时范围不同。
