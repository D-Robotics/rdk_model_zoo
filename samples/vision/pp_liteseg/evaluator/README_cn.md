[English](README.md) | 简体中文

# PP-LiteSeg 验证

<a id="dataset"></a>
## 数据集

随附 street.png/test.jpg 仅支持单图检查。Cityscapes 是类别词表，仓库未内置验证集或数据集评估循环。计算 mIoU 时须取得适用的标注 split，记录标签 ID 映射／忽略规则，并在完全相同的样本上评估浮点和编译模型。

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── README.md  # 英文说明
├── README_cn.md  # 中文说明
└── infer_board.py  # Python 脚本
```

<a id="environment"></a>
## 环境

单图入口与运行时一致，需要 X5 OS 3.5.0+、Python 3.10+、NumPy/OpenCV/PyYAML 和板端 SDK。--help 可在主机使用。OE hb_perf 在转换容器执行，hrt_model_exec 在 X5 执行，两者不是同一测量环境。

<a id="command"></a>
## 命令

```bash
# cwd: repository root, on X5; model explicitly prepared
bash samples/vision/pp_liteseg/model/download.sh --target x5
python3 samples/vision/pp_liteseg/evaluator/infer_board.py --model samples/vision/pp_liteseg/model/pp_liteseg_stdc1_cityscapes_1024x512_nv12.bin --image samples/vision/pp_liteseg/test_data/street.png --output outputs/pp_liteseg/eval.png --alpha 0.55
```

参数：--model、--image 必填，--output 默认 result.jpg，--alpha 默认 0.55。推理全部委托统一运行时。成功返回 0，运行时错误返回 2。

<a id="metrics"></a>
## 指标

infer_board.py 不计算数据集分数或计时指标。其输出支持逐像素精确 ID 比较、类别检查和可视化复核。源文档的 logits 余弦 ≥0.95 仅适用于显式匹配的 logits 探针，不能用于类别图。mIoU 与延迟需要独立实测，记录数据集、预热、重复次数、核心配置和工具版本。

<a id="outputs"></a>
## 输出

以 --output outputs/pp_liteseg/eval.png 为例，输出该三面板图像及同目录的 eval.labels.npy、eval.report.json。掩码为 int32 512×1024、类别 0..18。报告保留运行时元数据／版本、制品身份／路径和实际类别名，不硬编码预期类别列表。已有输出文件会替换。

<a id="reference-results"></a>
## 参考结果

源 README 写有 1024×512 单核约 95 FPS、10.5 ms 的预期，但未提供可复现测量记录；应将其视为参考记录预期，阈值以自己的实测为准。板端、OE 和数据集结果在产生时另行记录。

<a id="boundaries"></a>
## 适用范围

板端执行需要 RDK X5 环境。本示例不支持 S100/S100P/S600 或 C++。本地编译模型须满足相同张量契约；使用对应的 asset-id，并记录自编译模型的实际摘要。实际性能命令和图对照前提见[转换验证章节](../conversion/README_cn.md#validation)。

## S100 / S100P / S600 logits 版本

- **权重与输入**：`stdc1-cityscapes-1024x512-logits-int16-cpuptq-o1-20261104` 基于 PaddleSeg 官方 STDC1 Cityscapes 权重，输入为归一化 RGB `float32` NCHW `(1,3,512,1024)`（`RGB/255`，均值 `0.5`，标准差 `0.5`）。
- **输出与选择**：HBM 输出 19 类浮点 logits，Python 运行时执行一次 CPU argmax；须显式指定 `--variant` 或精确 `--asset-id`。现有 X5 默认行为保持不变。

```bash
python3 samples/vision/pp_liteseg/model/download.py --target s100 --variant stdc1-cityscapes-1024x512-logits-int16-cpuptq-o1-20261104
python3 samples/vision/pp_liteseg/runtime/python/main.py --target s100 --variant stdc1-cityscapes-1024x512-logits-int16-cpuptq-o1-20261104 --test-img /path/to/street.png
```

指定外部 `--model-path` 前，先通过 `--list-models` 获取精确资产 ID。S100P、S600 使用各自 target 和 HBM。板端功能、Cityscapes 精度、Runtime 1/2 并发、C++ 1/2 流仍未实测；编译器估算和源模型主机校验属于转换证据。详见 `conversion/converted_targets_20261103.json` 与 `conversion/source_export_20261104.json`。
