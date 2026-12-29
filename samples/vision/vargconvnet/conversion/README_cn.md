[English](README.md) | 简体中文

# VargConvNet 转换

<a id="source-model"></a>
## 源模型

推理时请下载 [X5 模型](../model/README_cn.md#preparation)。自行构建时，准备训练权重、匹配的模型定义和 X5 PTQ 配置。网络设计见 [VarGNet 论文](https://arxiv.org/abs/1907.05653)。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── README.md  # 英文说明
└── README_cn.md  # 中文说明
```

<a id="toolchain-targets"></a>
## 工具链与目标

在匹配目标的 x86 Linux OE 环境中构建 X5 模型，并按所用 OE 版本配置编译工具链。

工具链资源

- [OE Docker 环境](https://forum.d-robotics.cc/t/topic/35229)

<a id="export"></a>
## ONNX 导出

导出的 ONNX 图需满足脚本的运行时输入输出要求：NV12 打包前为
RGB/NCHW 224×224，输出为 1000 类分数。

<a id="calibration"></a>
## 校准

取得所选模型图和匹配量化配方后，按该图的预处理准备校准数据。

<a id="compile"></a>
## 编译

为模型图与校准数据创建匹配的 PTQ 配置，再使用 X5 OE 工具链编译。
推理操作见[模型准备](../model/README_cn.md)。

<a id="validation"></a>
## 转换后验证

检查模型元数据。输入应为 224×224 打包 NV12，输出去除单维度后应为包含 1,000 个分数的 float32 向量。使用本地模型时，请同时指定 `--asset-id` 和 `--model-path`。

```bash
# 在 X5 上从仓库根目录运行发布模型
bash samples/vision/vargconvnet/model/download.sh x5 vargconvnet
python3 samples/vision/vargconvnet/runtime/python/main.py --target x5 --variant vargconvnet
```

<a id="artifacts"></a>
## 产物

发布制品及落地路径见[模型准备](../model/README_cn.md#artifacts)。

<a id="known-gaps"></a>
## 补充准备

推理时按 [model/README_cn.md](../model/README_cn.md) 准备已发布 X5 制品。构建替代模型需提供符合脚本输入输出要求的 ONNX 图（名义 RGB/NCHW 224×224 输入、1,000 类分类分数）、匹配的 PTQ 配置，以及按模型归一化处理的校准数据。使用 X5 OE 工具链，并通过样例运行时检查编译结果。
