[English](README.md) | 简体中文

# FastViT 评估

<a id="dataset"></a>
## 数据集

用随附的 `bucket.JPEG` 检查单图推理。评测数据集精度时，按[数据准备说明](../../../../datasets/imagenet/README_cn.md)准备 ImageNet ILSVRC2012 验证集，共 50,000 张图像、1,000 个类别。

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
bash samples/vision/fastvit/model/download.sh x5 s12
python3 samples/vision/fastvit/runtime/python/main.py --target x5 --variant s12 \
  --test-img samples/vision/fastvit/test_data/bucket.JPEG \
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

下列 X5 发布数据对应 `s12`, `sa12`, `t12`, `t8`。

X5 发布数据（x5-v1.1.3）（Float Top-1 为量化前 ONNX 结果，Quant Top-1 为部署模型结果，延迟为
单帧单线程单核，FPS 为多线程；CPU 8xA55@1.8GHz 性能模式，BPU
1xBayes-e@1GHz）：

| 模型 | 尺寸 | 参数量 (M) | Float Top-1 | Quant Top-1 | 延迟 (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- |
| FastViT-SA12 | 224x224 | 10.9 | 78.25% | 74.50% | 11.56 | 93.44 |
| FastViT-S12 | 224x224 | 8.8 | 76.50% | 72.00% | 5.86 | 193.87 |
| FastViT-T12 | 224x224 | 6.8 | 74.75% | 70.43% | 4.97 | 234.78 |
| FastViT-T8 | 224x224 | 3.6 | 73.50% | 68.50% | 2.09 | 667.21 |

按表中顺序，各模型的多线程延迟分别为 42.45/20.45/16.87/5.93 ms。对比测量时请记录线程数和并发量。

### RDK X5 / X5 Module 性能

数据版本：`rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`.

X5 的 BPU 为 1×Bayes-e。下文八线程条件对应 X3 数据。

| 模型           | 尺寸(像素)  | 类别数  | 参数量(M) | 浮点 Top-1  | 量化 Top-1  | 单线程延迟 (ms) | 多线程延迟 (ms) | 帧率 (FPS)     |
| ------------ | ------- | ---- | ------ | ----- | ----- | ----------- | ----------- | ------ |
| FastViT_SA12 | 224x224 | 1000 | 10.9   | 78.25 | 74.50 | 11.56       | 42.45       | 93.44  |
| FastViT_S12  | 224x224 | 1000 | 8.8    | 76.50 | 72.0  | 5.86        | 20.45       | 193.87 |
| FastViT_T12  | 224x224 | 1000 | 6.8    | 74.75 | 70.43 | 4.97        | 16.87       | 234.78 |
| FastViT_T8   | 224x224 | 1000 | 3.6    | 73.50 | 68.50 | 2.09        | 5.93        | 667.21 |

测试条件

- X5：CPU 8xA55@1.8G，全核 Performance 调度；BPU 1xBayes-e@1G，10TOPS INT8 算力。
- 单线程延迟统计单帧、单线程、单 BPU 核的推理时间。
- 四线程帧率使用四个线程并发提交任务，BPU 利用率为 100%。
- X3 八线程数据使用八个线程，向两个 BPU 核并发提交任务。
- 浮点 Top-1 来自量化前的 ONNX 模型，量化 Top-1 来自实际部署模型。

<a id="boundaries"></a>
## 适用范围

评测完整验证集时使用全部 50,000 张图片。若只评测子集，记录图片数量和选取方法。比较精度时，保持模型文件和预处理方式一致。
