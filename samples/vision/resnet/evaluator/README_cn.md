[English](README.md) | 简体中文

# ResNet 评估

使用 [`evaluate.py`](evaluate.py) 在主机上评估指定 timm 权重导出的 FP32 ONNX。安装和运行步骤见[公共主机流程](../../../../utils/tools/classification/README_cn.md)；使用对应权重的中心裁剪预处理，以 batch=1 生成 logits 并统计全量数据集精度。

使用随附图片进行单图分类。计算数据集精度时，准备对应验证集及逐图真值类别索引，并将其与运行时返回的 Top-1 类别 ID 对照。

<a id="dataset"></a>
## 数据集

- 单图分类使用随附测试图。
- `evaluate_board.py` 使用 ImageNetV2 MatchedFrequency（10,000 张）。
- 下文的逐图统计使用 ImageNet ILSVRC2012 验证集（50,000 张、1,000 类）。

从数据集标注中读取每张图的真实类别索引（从 0 开始），与运行时返回的 Top-1 类别 ID 对照。
`datasets/imagenet/imagenet_classes.names` 将类别索引映射为显示名称。参见 [ImageNet 数据准备](../../../../datasets/imagenet/README_cn.md)。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
├── evaluate.py  # FP32 ONNX 评测（公共主机流程）
└── evaluate_board.py  # 编译制品的板端评测
```

<a id="environment"></a>
## 环境

主机 FP32 ONNX 评估使用 `evaluate.py`，需要 Python 3.10 和 `utils/tools/classification/requirements.lock.txt` 中的依赖；安装与运行方法见[公共主机流程](../../../../utils/tools/classification/README_cn.md)。

板端分类与 `evaluate_board.py` 需要目标板卡的 `hbm_runtime` 镜像、NumPy、OpenCV-Python、Pillow、PyYAML、模型文件和标签文件。依赖安装见[Python 运行说明](../runtime/python/README_cn.md#environment)。

<a id="command"></a>
## 命令

X5 板端分类（前置：`bash samples/vision/resnet/model/download.sh x5 18`；输出：退出码 0 并打印 Top-K 类别和分数）：

```bash
python3 samples/vision/resnet/runtime/python/main.py \
  --target x5 \
  --asset-id x5:resnet:resnet18_bayese_224x224_nv12.bin \
  --model-path samples/vision/resnet/model/resnet18_bayese_224x224_nv12.bin \
  --test-img samples/vision/resnet/test_data/white_wolf.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --top-k 5
```

S100、S100P、S600 替换 `s:` 引用与 `s100/`、`s100p/`、`s600/` 制品路径；标签文件共用。同板多次运行对照时，固定同一图像、制品字节、标签、resize 类型与
Top-K，在标签格式化之前比较类别 ID 与原始分数；预期类别 ID 相同、
分数差在 1e-5 内。对照双方使用相同板型。

### ImageNetV2 板端评测

`evaluate_board.py` 加载一次模型，对 ImageNetV2 MatchedFrequency 清单逐图评测。

使用与板卡匹配的制品（X5 `.bin`；S100、S100P 或 S600 `.hbm`），输入为
`bt601_video` NV12，输出为 float32 logits，并用 `--variant`（`resnet18`、`resnet34`、`resnet50`、`resnet101`、`resnet152`）选择检查点的预处理配置。

前处理为 PIL bicubic 短边缩放
（所有变体均为 235）、中心裁剪到模型输入尺寸（224），再调用样例的 OpenCV NV12 转换；
这与 runtime 使用 `--resize-type 2` 时的几何相同。

评测配置（campaign）指定标签顺序、几何变换和预期图像数量（10,000 张）。程序会校验每张图像和模型的 SHA-256。

在仓库根目录执行下列命令。请按[模型校验值](../model/README_cn.md#formats-checksums)填写 `--model-sha256`，并替换评测配置、清单、数据集和输出目录的路径。

```bash
python3 samples/vision/resnet/evaluator/evaluate_board.py \
  --target s100 --variant resnet18 \
  --model samples/vision/resnet/model/s100/resnet18_nashe_224x224_nv12.hbm \
  --model-sha256 <model/README_cn.md 中的 sha256> \
  --campaign /path/to/campaign.json --manifest /path/to/manifest.json \
  --data-root /path/to/imagenetv2/images --output /path/to/new-evaluation
```

新输出目录包含全量预测、张量元信息、三个固定输入的输出，以及记录 Top-1/Top-5 和源码哈希的
`evaluation.json`。C++ 性能计时与输入边界见[评测说明](../../../../utils/tools/classification/cpp/README.md)。

<a id="metrics"></a>
## 指标

| 指标 | 定义 | 条件 |
| --- | --- | --- |
| Top-K 一致 | 同一制品重复运行 softmax 后 Top-K 类别 ID 相同，分数差在 1e-5 内 | 同板、同制品字节、同图、同缩放、同 Top-K |
| Top-1 精度 | argmax 正确比例 | 在准备好的 ImageNet ILSVRC2012 验证集上度量 |
| 延迟 / FPS | 在匹配板卡上的推理计时 | 与[参考结果](#reference-results)的已发布数值按其声明的条件对照 |

<a id="outputs"></a>
## 输出

板端命令在终端打印 Top-K 类别 ID、分数和标签。使用 `--img-save-path` 保存标注图。比较结果时，一并记录板卡、模型、命令、输入图像、缩放方式和原始分数。

<a id="reference-results"></a>
## 参考结果

下列数字均在真实板卡上用已发布制品测得（INT8，224x224，batch 1）。

模型规模为
11.69 M 参数 / 3.63 GFLOPs（18）、21.80 M 参数 / 7.33 GFLOPs（34）、25.56 M 参数 / 8.18 GFLOPs（50）、44.55 M 参数 / 15.60 GFLOPs（101）、60.19 M 参数 / 23.03 GFLOPs（152）；
GFLOPs 按每次 Conv 与 Gemm 乘加计 2 次运算。

**精度。** 在完整的 ImageNetV2 MatchedFrequency 集合（10,000 张图像，1,000
类）上的 Top-1 / Top-5。它不是 ILSVRC2012 验证集，因此数值不能与 ImageNet-1k
验证集的结果相比。“FP32”是同一检查点的 ONNX 导出在相同裁剪图上的结果；
“板端”是编译后的模型在对应板卡上的结果。

| 模型 | Target | FP32 Top-1 | 板端 Top-1 | FP32 Top-5 | 板端 Top-5 |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 | X5 | 59.35% | 58.91% | 80.94% | 80.56% |
| ResNet-18 | S100 | 59.35% | 58.79% | 80.94% | 80.46% |
| ResNet-18 | S100P | 59.35% | 58.79% | 80.94% | 80.46% |
| ResNet-18 | S600 | 59.35% | 58.88% | 80.94% | 80.58% |
| ResNet-34 | X5 | 64.92% | 64.30% | 85.06% | 84.71% |
| ResNet-34 | S100 | 64.92% | 64.26% | 85.06% | 84.75% |
| ResNet-34 | S100P | 64.92% | 64.26% | 85.06% | 84.75% |
| ResNet-34 | S600 | 64.92% | 64.23% | 85.06% | 84.75% |
| ResNet-50 | X5 | 68.84% | 66.90% | 87.59% | 86.25% |
| ResNet-50 | S100 | 68.84% | 67.01% | 87.59% | 86.40% |
| ResNet-50 | S100P | 68.84% | 67.01% | 87.59% | 86.40% |
| ResNet-50 | S600 | 68.84% | 66.94% | 87.59% | 86.41% |
| ResNet-101 | X5 | 70.32% | 68.59% | 88.35% | 87.66% |
| ResNet-101 | S100 | 70.32% | 68.64% | 88.35% | 87.67% |
| ResNet-101 | S100P | 70.32% | 68.64% | 88.35% | 87.67% |
| ResNet-101 | S600 | 70.32% | 68.65% | 88.35% | 87.56% |
| ResNet-152 | X5 | 70.87% | 69.34% | 88.16% | 87.78% |
| ResNet-152 | S100 | 70.87% | 69.27% | 88.16% | 87.74% |
| ResNet-152 | S100P | 70.87% | 69.27% | 88.16% | 87.74% |
| ResNet-152 | S600 | 70.87% | 69.22% | 88.16% | 87.74% |

**速度。** Runtime 数字来自 BPU 核 0 上的 `hrt_model_exec perf`（只含模型：
不含前处理与后处理）；FPS 为 3 次运行（每次 200 帧、先热身 20 帧）完成的
总帧数除以共同墙钟时间。C++ 流水线一列统计从内存中的 BGR 图像到 Top-5 列表的
单帧耗时，包括缩放、裁剪、NV12 打包、输入上传、推理和排序（不含读文件与
解码），分别为 1 路与 2 路独立流。

C++ 流水线 FPS 由共享分类测速工具 [`utils/tools/classification/cpp`](../../../../utils/tools/classification/cpp/README.md) 测得。

| 模型 | Target | Runtime 延迟，1 线程（ms） | Runtime FPS，1 / 2 线程 | C++ 流水线 FPS，1 / 2 路 | CPU / BPU（GHz） | CPU 线程数 |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet-18 | X5 | 2.740 | 364 / 409 | 95 / 109 | 1.5 / 1.0 | 8 |
| ResNet-18 | S100 | 0.631 | 1,553 / 2,583 | 363 / 440 | 1.5 / 1.0 | 6 |
| ResNet-18 | S100P | 0.534 | 1,826 / 3,048 | 456 / 565 | 2.0 / 1.5 | 6 |
| ResNet-18 | S600 | 0.394 | 2,452 / 4,738 | 715 / 930 | 2.1 / 1.5 | 18 |
| ResNet-34 | X5 | 4.625 | 216 / 231 | 80 / 96 | 1.5 / 1.0 | 8 |
| ResNet-34 | S100 | 0.918 | 1,066 / 1,513 | 329 / 409 | 1.5 / 1.0 | 6 |
| ResNet-34 | S100P | 0.791 | 1,237 / 1,747 | 409 / 525 | 2.0 / 1.5 | 6 |
| ResNet-34 | S600 | 0.525 | 1,860 / 3,493 | 650 / 1,003 | 2.1 / 1.5 | 18 |
| ResNet-50 | X5 | 5.404 | 185 / 196 | 76 / 92 | 1.5 / 1.0 | 8 |
| ResNet-50 | S100 | 1.070 | 919 / 1,231 | 311 / 396 | 1.5 / 1.0 | 6 |
| ResNet-50 | S100P | 0.916 | 1,072 / 1,433 | 392 / 510 | 2.0 / 1.5 | 6 |
| ResNet-50 | S600 | 0.593 | 1,652 / 3,081 | 628 / 1,050 | 2.1 / 1.5 | 18 |
| ResNet-101 | X5 | 9.044 | 110 / 115 | 59 / 113 | 1.5 / 1.0 | 8 |
| ResNet-101 | S100 | 1.614 | 613 / 739 | 266 / 380 | 1.5 / 1.0 | 6 |
| ResNet-101 | S100P | 1.395 | 709 / 852 | 329 / 524 | 2.0 / 1.5 | 6 |
| ResNet-101 | S600 | 0.876 | 1,123 / 2,077 | 528 / 941 | 2.1 / 1.5 | 18 |
| ResNet-152 | X5 | 12.332 | 81 / 83 | 49 / 83 | 1.5 / 1.0 | 8 |
| ResNet-152 | S100 | 2.128 | 466 / 536 | 235 / 423 | 1.5 / 1.0 | 6 |
| ResNet-152 | S100P | 1.842 | 538 / 618 | 285 / 545 | 2.0 / 1.5 | 6 |
| ResNet-152 | S600 | 1.137 | 869 / 1,598 | 467 / 831 | 2.1 / 1.5 | 18 |

每次测量时 CPU 调频策略为 `performance`，所有在线核心运行在表中所列频率；
各板卡的 CPU 与 BPU 频率不同，比较不同 target 时需谨慎。C++ 流水线使用对
Pillow 双三次缩放的标量、逐位一致的重新实现，它主导了前处理耗时；表中延迟列为该实现的实测值。

下面的 X5 与 X3 数据属于早期构建（权重与前处理不同），请按各表的权重和预处理条件比较。

### RDK X5 / X5 Module 性能

数据版本：`rdk_x5_legacy @ cb86079ae5befcef9ca50fb46c8a6d8980106dec`.

X5 的 BPU 为 1×Bayes-e。下文八线程条件对应 X3 数据。

以下表格是在 RDK X5 & RDK X5 Module 上实际测试得到的性能数据


| 模型          | 尺寸(像素)  | 类别数  | 参数量(M) | 浮点Top-1  | 量化Top-1  | 延迟/吞吐量(单线程) | 延迟/吞吐量(多线程) | 帧率     |
| ----------- | ------- | ---- | ------ | ----- | ----- | ----------- | ----------- | ------ |
| ResNet18 | 224x224 | 1000 | 11.2    | 71.49 | 70.50 | 2.95        | 8.81        | 448.79 |


说明:
1. X5：CPU 8xA55@1.8G，全核 Performance 调度；BPU 1xBayes-e@1G，10TOPS INT8 算力。
2. 单线程延迟统计单帧、单线程、单 BPU 核的推理时间。
3. 四线程帧率使用四个线程并发提交任务，BPU 利用率为 100%。
4. X3 八线程数据使用八个线程，向两个 BPU 核并发提交任务。
5. 浮点/定点Top-1：浮点Top-1使用的是模型未量化前onnx的 Top-1 推理精度，量化Top-1则为量化后模型实际推理的精度。

### RDK X3 / X3 Module 性能

数据版本：`rdk_x3 @ 0eb344ba8bed76923a6bd696e468fd82489cf46e`.

此表对应 X3 板卡与工具链；当前运行入口的适用板卡见样例根目录的支持表。

以下表格是在 RDK X3 & RDK X3 Module 上实际测试得到的性能数据


| 模型          | 尺寸(像素)  | 类别数  | 参数量(M) | 浮点Top-1  | 量化Top-1  | 延迟/吞吐量(单线程) | 延迟/吞吐量(多线程) | 帧率     |
| ----------- | ------- | ---- | ------ | ----- | ----- | ----------- | ----------- | ------ |
| ResNet18 | 224x224 | 1000 | 11.2    | 71.49 | 70.50 | 8.87        | 17.07        | 232.74 |


说明:
1. X3的状态为最佳状态：CPU为4xA53@1.5G, 全核心Performance调度, BPU为2xBernoulli@1G, 共5TOPS等效int8算力。
2. 单线程延迟统计单帧、单线程、单 BPU 核的推理时间。
3. 四线程帧率使用四个线程并发提交任务，BPU 利用率为 100%。
4. X3 八线程数据使用八个线程，向两个 BPU 核并发提交任务。
5. 浮点/定点Top-1：浮点Top-1使用的是模型未量化前onnx的 Top-1 推理精度，量化Top-1则为量化后模型实际推理的精度。

<a id="boundaries"></a>
## 数据集级评估

计算数据集 Top-1 精度时，将每张验证图像通过 `--test-img` 传给运行时入口，把返回的 Top-1 类别 ID 与该图像的模型真值索引对照，再用正确预测数除以已评测的带标签图像数。对照运行时固定制品、resize 模式、Top-K、板卡镜像和调度设置。测量延迟或 FPS 时，在匹配板卡上计时推理阶段，并记录线程数和工作模式。
