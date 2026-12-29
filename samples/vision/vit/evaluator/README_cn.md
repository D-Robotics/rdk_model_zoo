[English](README.md) | 简体中文

# ViT 评测

<a id="dataset"></a>
## 数据集

随附的十张 CIFAR-10 图片每类一张，可用于检查命令。评估精度时，请准备完整的 CIFAR-10 测试集和对应类别 ID（0–9）。

[ViT-B/16](../runtime/python/README_cn.md#usage) 使用 1,000 类标签，需在 [ImageNet 验证集](../../../../datasets/imagenet/README_cn.md)上单独评测。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="environment"></a>
## 环境

以下示例使用 S100，请准备板载 `hbm_runtime` 并安装 [Python 依赖](../runtime/python/README_cn.md#environment)。

<a id="command"></a>
## 命令

在仓库根目录执行以下命令。

```bash
# 在仓库根目录运行
bash samples/vision/vit/model/download.sh s100 int8
python3 samples/vision/vit/runtime/python/main.py --target s100 --variant int8 \
  --test-img samples/vision/vit/test_data/airplane_0000.png \
  --label-file samples/vision/vit/test_data/cifar10_classes.names --top-k 5
```

评估 INT16 时，将两条命令中的变体都改为 `int16`，使用同一批测试图片。

重复运行时，固定板卡、模型文件、输入图片、缩放方式、Top-K 和调度参数。比较类别 ID 和格式化前的原始分数。若第 K 名出现同分，按类别 ID 逐项核对分数。

<a id="metrics"></a>
## 指标

| 指标 | 定义 | 条件 |
| --- | --- | --- |
| Top-K 一致 | 同一制品重复运行 softmax 后 Top-K 类别 ID 相同，分数差在 1e-5 内 | 同板、同制品字节、同图、同 resize、同 Top-K |
| Top-1 / Top-5 精度 | 真值分别为 rank-1 / 落在选中的 K 个类别中 | 在用户准备的 CIFAR-10 测试集上度量 |
| 延迟 / FPS | 在匹配板卡上的推理计时 | 使用匹配板卡运行样例入口并记录实测值 |

<a id="outputs"></a>
## 输出

命令行打印前 K 个类别的 ID、分数和标签。使用 `--img-save-path` 保存标注图。每次运行时记录命令、模型变体、输入和分数。

<a id="reference-results"></a>
## 参考结果

以下数据来自 ViT 的 CIFAR-10 评测记录。

| 模型 | Top-1 | Top-5 |
| --- | --- | --- |
| ONNX | 74.54% | 98.36% |
| HBM | 72.62% | 98.03% |

发布记录说明 PTQ 使用 50 张校准图、无 QAT；记录未区分 int8/int16。

<a id="boundaries"></a>
## 数据集级评估

用 `--test-img` 逐张传入已标注的图片，把第一名的类别 ID 与真值比较。按板卡、预处理方式和模型变体分别统计。测量推理耗时时，排除图片读取、预处理和绘图时间。
