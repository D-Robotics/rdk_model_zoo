[English](README.md) | 简体中文

# ResNeXt 评测

<a id="dataset"></a>
## 数据集

使用 `test_data/bee_eater.JPEG` 查看单图分类结果。评测精度时，准备 [ImageNet ILSVRC2012 验证集](../../../../datasets/imagenet/README_cn.md)，共 50,000 张图片、1,000 个类别。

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
bash samples/vision/resnext/model/download.sh x5 50_32x4d
python3 samples/vision/resnext/runtime/python/main.py \
  --target x5 --variant 50_32x4d \
  --test-img samples/vision/resnext/test_data/bee_eater.JPEG \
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

x5-v1.1.3 发布数据对应 `50_32x4d`（1000 类）。相同数据也见 `rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`。

| 模型 | 尺寸 | 参数量 (M) | 浮点 Top-1 | 量化 Top-1 | 单线程延迟 (ms) | 多线程延迟 (ms) | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNeXt50_32x4d | 224x224 | 24.99 | 76.25% | 76.00% | 5.89 | 20.90 | 189.61 |

- X5 的 8×A55@1.8GHz 全核采用性能模式，BPU 为 1×Bayes-e@1GHz（10TOPS INT8）。
- 浮点 Top-1 对应量化前的 ONNX 模型，量化 Top-1 对应实际部署模型。
- 单线程延迟按单帧、单 BPU 核统计。多线程延迟采用并发提交，四线程 FPS 在四个任务并发提交、BPU 利用率为 100% 时测得。

<a id="boundaries"></a>
## 数据集级评估

用 `--test-img` 逐张传入已标注的图片，把第一名的类别 ID 与真值比较。按板卡、预处理方式和模型变体分别统计。测量推理耗时时，排除图片读取、预处理和绘图时间。
