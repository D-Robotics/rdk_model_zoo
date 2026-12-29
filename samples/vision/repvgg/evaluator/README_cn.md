[English](README.md) | 简体中文

# RepVGG 评测

<a id="dataset"></a>
## 数据集

用随附的 `gooze.JPEG` 检查单图推理。评测数据集精度时，按[数据准备说明](../../../../datasets/imagenet/README_cn.md)准备 ImageNet ILSVRC2012 验证集，共 50,000 张图像、1,000 个类别。

根据验证集标注为每张图片指定从 0 开始的类别索引。`datasets/imagenet/imagenet_classes.names` 用于将类别索引映射到显示名称。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="environment"></a>
## 环境

按 [Python 环境说明](../runtime/python/README_cn.md#environment)准备板端依赖。以下命令均在 X5 的仓库根目录执行。

<a id="command"></a>
## 评测命令

下载模型，查看单图预测排名前五的类别。

```bash
bash samples/vision/repvgg/model/download.sh x5 a0
python3 samples/vision/repvgg/runtime/python/main.py --target x5 --variant a0 \
  --test-img samples/vision/repvgg/test_data/gooze.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names --top-k 5
```

重复运行时，固定板卡、模型文件、图像、缩放方式、K 值和调度参数。比较格式化前的类别 ID 和分数，类别 ID 应一致，分数差应在 1e-5 以内。若第 K 名出现同分，按类别 ID 核对分数。

其他板卡和规格见[运行参数](../runtime/python/README_cn.md#parameters)。用 `--test-img` 逐张传入验证图像，记录排名第一的类别 ID。

<a id="metrics"></a>
## 指标

- **Top-1 精度**为排名第一的类别与标注相同的图片数除以参与评测的已标注图片数。
- **延迟与帧率**衡量推理耗时和吞吐量。记录线程数、并发量、预热次数、重复次数及板卡工作模式，便于与[参考结果](#reference-results)对照。

<a id="outputs"></a>
## 输出

运行时打印 Top-K 类别 ID、分数和名称。用 `--img-save-path` 保存标注图。记录每次预测使用的模型、板卡镜像、缩放方式和输入路径。

<a id="reference-results"></a>
## 参考结果

下列 X5 发布数据对应 `a0`, `a1`, `a2`, `b0`, `b1g2`, `b1g4`。

数据来源：X5 版本 x5-v1.1.3。

测试条件为X5 CPU 8×A55@1.8GHz 性能模式、BPU Bayes-e@1GHz。Float Top-1 为量化前 ONNX，Quant Top-1 为部署结果；单线程延迟为单帧单 BPU 核，多线程延迟和 FPS 使用并发提交。

| 模型 | 输入尺寸 | 参数量 (M) | 浮点 Top-1 | 量化 Top-1 | 单线程延迟 (ms) | 多线程延迟 (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RepVGG_B1g2 | 224x224 | 41.36 | 77.78 | 68.25 | 9.77 | 36.19 | 109.61 |
| RepVGG_B1g4 | 224x224 | 36.12 | 77.58 | 62.75 | 7.58 | 27.47 | 144.39 |
| RepVGG_B0 | 224x224 | 14.33 | 75.14 | 60.36 | 3.07 | 9.65 | 410.55 |
| RepVGG_A2 | 224x224 | 25.49 | 76.48 | 62.97 | 6.07 | 21.31 | 186.04 |
| RepVGG_A1 | 224x224 | 12.78 | 74.46 | 62.78 | 2.67 | 8.21 | 482.20 |
| RepVGG_A0 | 224x224 | 8.30 | 72.41 | 51.75 | 1.85 | 5.21 | 757.73 |

发布记录中 A0 的量化 Top-1（51.75）相对浮点值（72.41）下降明显；
数值按发布原样引用。重建需独立做精度校验。

### RDK X5 / X5 Module 性能

数据版本：`rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`.

X5 的 BPU 为 1×Bayes-e。下文八线程条件对应 X3 数据。

| 模型          | 尺寸(像素)  | 类别数  | 参数量(M) | 浮点 Top-1  | 量化 Top-1  | 单线程延迟 (ms) | 多线程延迟 (ms) | 帧率 (FPS)     |
| ----------- | ------- | ---- | ------ | ----- | ----- | ----------- | ----------- | ------ |
| RepVGG_B1g2 | 224x224 | 1000 | 41.36  | 77.78 | 68.25 | 9.77        | 36.19       | 109.61 |
| RepVGG_B1g4 | 224x224 | 1000 | 36.12  | 77.58 | 62.75 | 7.58        | 27.47       | 144.39 |
| RepVGG_B0   | 224x224 | 1000 | 14.33  | 75.14 | 60.36 | 3.07        | 9.65        | 410.55 |
| RepVGG_A2   | 224x224 | 1000 | 25.49  | 76.48 | 62.97 | 6.07        | 21.31       | 186.04 |
| RepVGG_A1   | 224x224 | 1000 | 12.78  | 74.46 | 62.78 | 2.67        | 8.21        | 482.20 |
| RepVGG_A0   | 224x224 | 1000 | 8.30   | 72.41 | 51.75 | 1.85        | 5.21        | 757.73 |

测试条件

- X5：CPU 8xA55@1.8G，全核 Performance 调度；BPU 1xBayes-e@1G，10TOPS INT8 算力。
- 单线程延迟统计单帧、单线程、单 BPU 核的推理时间。
- 四线程帧率使用四个线程并发提交任务，BPU 利用率为 100%。
- X3 八线程数据使用八个线程，向两个 BPU 核并发提交任务。
- 浮点 Top-1 来自量化前的 ONNX 模型，量化 Top-1 来自实际部署模型。

### RDK X3 / X3 Module 性能

数据版本：`rdk_x3 @ 0eb344ba8bed76923a6bd696e468fd82489cf46e`.

此表对应 X3 板卡与工具链；当前运行入口的适用板卡见样例根目录的支持表。

以下表格是在 RDK X3 & RDK X3 Module 上实际测试得到的性能数据。

| 模型          | 尺寸(像素)  | 类别数  | 参数量(M) | 浮点 Top-1  | 量化 Top-1  | 单线程延迟 (ms) | 多线程延迟 (ms) | 帧率 (FPS)     |
| -------- | ------- | ---- | ------ | ----- | ----- | ----------- | ----------- | ------ |
| RepVGG   | 224x224 | 1000 | 12.78  | 74.46 | 62.78 | 11.58        | 22.71      | 174.94 |

测试条件

- X3 使用 4xA53@1.5G CPU，全核 Performance 调度，BPU 为 2xBernoulli@1G，共 5TOPS 等效 INT8 算力。
- 单线程延迟统计单帧、单线程、单 BPU 核的推理时间。
- 四线程帧率使用四个线程并发提交任务，BPU 利用率为 100%。
- X3 八线程数据使用八个线程，向两个 BPU 核并发提交任务。
- 浮点 Top-1 来自量化前的 ONNX 模型，量化 Top-1 来自实际部署模型。

<a id="boundaries"></a>
## 适用范围

评测完整验证集时使用全部 50,000 张图片。若只评测子集，记录图片数量和选取方法。比较精度时，保持模型文件和预处理方式一致。
