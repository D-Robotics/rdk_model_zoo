[English](README.md) | 简体中文

# EfficientViT 评估

<a id="dataset"></a>
## 数据集

单图分类使用随附样图。评估数据集精度时，请准备 [ImageNet ILSVRC2012 验证集](../../../../datasets/imagenet/README_cn.md)，共 50,000 张图片、1,000 个类别。

根据标注为每张图片确定从 0 开始的类别索引。`datasets/imagenet/imagenet_classes.names` 用于将索引转换为类别名称。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="environment"></a>
## 环境

按目标板卡准备[模型](../model/README_cn.md#preparation)和 [Python 依赖](../runtime/python/README_cn.md#environment)。在仓库根目录执行命令，并记录系统镜像与工具链版本。

<a id="command"></a>
## 命令

X5 板端分类（前置：`bash samples/vision/efficientvit/model/download.sh x5`；
输出：退出码 0 且 Top-5 含挂钩相关类别）：

```bash
python3 samples/vision/efficientvit/runtime/python/main.py \
  --target x5 \
  --asset-id x5:efficientvit:EfficientViT_m5_224x224_nv12.bin \
  --model-path samples/vision/efficientvit/model/EfficientViT_m5_224x224_nv12.bin \
  --test-img samples/vision/efficientvit/test_data/hook.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --top-k 5
```

同板多次运行对照时，固定同一图像、制品字节、标签、resize 类型和
Top-K，在标签格式化之前比较类别 ID 和 Top-K 分数；预期类别 ID 相同、
分数差在 1e-5 内，输出有限、非零且稳定。

<a id="metrics"></a>
## 指标

| 指标 | 定义 | 条件 |
| --- | --- | --- |
| Top-K 一致 | 同一制品重复运行 softmax 后 Top-K 类别 ID 相同，分数差在 1e-5 内 | 同板、同制品字节、同图、同 resize、同 Top-K |
| Top-1 精度 | argmax 正确的比例 | 在准备好的 ImageNet ILSVRC2012 验证集上度量 |
| 延迟 / FPS | 在匹配板卡上的推理计时 | 与[参考结果](#reference-results)的已发布数值按其声明的条件对照 |

<a id="outputs"></a>
## 输出

板端命令在终端打印 Top-K 类别 ID、分数和标签。使用 `--img-save-path` 保存标注图。比较结果时，一并记录板卡、模型、命令、输入图像、缩放方式和原始分数。

<a id="reference-results"></a>
## 参考结果

X5 发布（x5-v1.1.3）的已发布数值（Float Top-1 为量化前 ONNX 结果，Quant Top-1 为部署模型结果；源表未声明
延迟的线程条件）：

| 模型 | 尺寸 | 类别数 | 参数量 (M) | Float Top-1 | Quant Top-1 | 延迟 (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EfficientViT_m5 | 224x224 | 1000 | 12.4 | 73.75% | 72.50% | 6.34 | 174.70 |

已发布记录中量化 Top-1（72.50%）与 float 值（73.75%）接近。

### RDK X5 性能

数据版本：x5-v1.1.3。使用 `.bin` 模型与 `hbm_runtime`，CPU 8×A55@1.8GHz、全核 Performance 调度，BPU 1×Bayes-e@1GHz，10TOPS INT8。单线程延迟为单帧、单线程、单 BPU 核推理时间，多线程延迟和 FPS 对应并发提交任务。

| Model | Size | Params (M) | Float Top-1 | Quant Top-1 | Single-thread Latency (ms) | Multi-thread Latency (ms) | FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EfficientViT_m5 | 224x224 | 12.4 | 73.75% | 72.50% | 6.34 | 22.69 | 174.70 |

<a id="boundaries"></a>
## 数据集评估与计时

1. 用 `--test-img` 逐张传入验证集图片。将 Top-1 类别与标注一致的图片数除以参与评估的带标签图片总数，得到 Top-1 精度。
2. 对比多次运行时，固定模型文件、缩放方式、Top-K、板卡镜像和调度设置。
3. 在对应板卡上单独计时推理阶段，记录延迟、FPS、线程数和工作模式。
