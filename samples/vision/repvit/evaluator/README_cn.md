[English](README.md) | 简体中文

# RepViT 评测

<a id="dataset"></a>
## 数据集

使用 `test_data/yurt.JPEG` 查看单图分类结果。评测精度时，准备 [ImageNet ILSVRC2012 验证集](../../../../datasets/imagenet/README_cn.md)，共 50,000 张图片、1,000 个类别。

将每张图片的标注映射到从 0 开始的模型类别 ID。`datasets/imagenet/imagenet_classes.names` 用于显示对应的类别名称。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="environment"></a>
## 环境

以下示例使用 X5，请准备板载 `hbm_runtime` 并安装 [Python 依赖](../runtime/python/README_cn.md#environment)。

<a id="command"></a>
## 命令

在仓库根目录执行以下命令。

```bash
# 在仓库根目录运行
bash samples/vision/repvit/model/download.sh x5 m0_9
python3 samples/vision/repvit/runtime/python/main.py \
  --target x5 --variant m0_9 \
  --test-img samples/vision/repvit/test_data/yurt.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

重复运行时，固定板卡、模型文件、输入图片、缩放方式、Top-K 和调度参数。比较类别 ID 和格式化前的原始分数。若第 K 名出现同分，按类别 ID 逐项核对分数。

<a id="metrics"></a>
## 指标

| 指标 | 测量方法 |
| --- | --- |
| Top-K 一致性 | 重复推理，检查类别 ID 是否相同，softmax 分数差是否在 1e-5 以内。 |
| Top-1 精度 | 首选类别正确的图片数除以带标注的验证图片总数。 |
| 延迟 / FPS | 记录每张图片的推理时间（毫秒）及每秒完成的帧数，并记录并发量和板卡工作模式。 |

<a id="outputs"></a>
## 输出

命令行打印前 K 个类别的 ID、分数和标签。使用 `--img-save-path` 保存标注图。每次运行时记录命令、模型变体、输入和分数。

<a id="reference-results"></a>
## 参考结果

### RDK X5 / X5 Module

x5-v1.1.3 发布数据对应 `m0_9`、`m1_0`、`m1_1`（1000 类）。相同数据也见 `rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`。

| 模型 | 尺寸 | 参数量 (M) | 浮点 Top-1 | 量化 Top-1 | 单线程延迟 (ms) | 多线程延迟 (ms) | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RepViT-m1.1 | 224x224 | 8.2 | 77.73% | 77.50% | 2.32 | 6.69 | 590.42 |
| RepViT-m1.0 | 224x224 | 6.8 | 76.75% | 76.50% | 1.97 | 5.71 | 692.29 |
| RepViT-m0.9 | 224x224 | 5.1 | 76.32% | 75.75% | 1.65 | 4.37 | 902.69 |

- X5 的 8×A55@1.8GHz 全核采用性能模式，BPU 为 1×Bayes-e@1GHz（10TOPS INT8）。
- 浮点 Top-1 对应量化前的 ONNX 模型，量化 Top-1 对应实际部署模型。
- 单线程延迟按单帧、单 BPU 核统计。多线程延迟采用并发提交，四线程 FPS 在四个任务并发提交、BPU 利用率为 100% 时测得。

### RDK X3 / X3 Module

X3 数据来自 `rdk_x3 @ 0eb344ba8bed76923a6bd696e468fd82489cf46e`。当前运行入口适用的板卡见[支持矩阵](../README_cn.md#support-matrix)。

| 模型 | 尺寸 | 类别数 | 参数量 (M) | 浮点 Top-1 (%) | 量化 Top-1 (%) | 单线程延迟 (ms) | 多线程延迟 (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RepViT | 224x224 | 1000 | 5.1    | 75.25 | 75.75 | 28.34       | 41.22       | 96.47 |

- X3 的 4×A53@1.5GHz 全核采用性能模式，BPU 为 2×Bernoulli@1GHz（等效 5TOPS INT8）。
- 单线程延迟按单帧、单 BPU 核统计。四线程 FPS 在四个任务并发提交、BPU 利用率为 100% 时测得。八线程测试向两个 BPU 核并发提交任务。

<a id="boundaries"></a>
## 数据集级评估

用 `--test-img` 逐张传入已标注的图片，把第一名的类别 ID 与真值比较。按板卡、预处理方式和模型变体分别统计。测量推理耗时时，排除图片读取、预处理和绘图时间。
