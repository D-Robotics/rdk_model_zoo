[English](README.md) | 简体中文

# SDDF 模型转换

<a id="source-model"></a>
## 原始权重

在 x86-64 Linux 或 WSL 2 的仓库根目录执行。使用 [ModelScope 权重](https://modelscope.cn/models/yifengzhan/SDDF)，也可以指定同尺寸训练权重。

<a id="directory"></a>
## 目录结构

[convert.sh](convert.sh) 在 `$HOME/.cache/rdk-sddf/<revision>` 准备[固定版本的转换工程](https://github.com/Zh1fen/SDDF-RDKX5/tree/27d85049bc79679d46d895c7b38c4cc9c9c0e7ba)。可设置 `SDDF_WORKSPACE` 复用该版本的干净工作区。

<a id="toolchain-targets"></a>
## 工具链

准备 Git、Bash、curl、Docker Engine 和 Docker 访问权限。脚本使用官方 `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8` 镜像，目标架构为 `bayes-e`。

<a id="export"></a>
## 导出

`recipes/prepare.sh` 准备环境。编译脚本导出视觉头和文本投影，合并为一张 ONNX 计算图，再通过 `recipes/sddf/rewrite_peak.py` 改写峰值坐标计算。

<a id="calibration"></a>
## 校准

脚本获取 48 张 OVCOD-D 训练图，以 RGB NCHW、640 × 640 输入校准。采用 max 校准，分位数 0.99995，敏感节点使用 INT16。

<a id="compile"></a>
## 编译

选择 s、m、l 或 all。自定义权重需指定单个尺寸。以下两种调用都会导出 ONNX 并按对应的 mapper YAML 调用 `hb_mapper makertbin`。

```bash
bash samples/vision/sddf/conversion/convert.sh s
bash samples/vision/sddf/conversion/convert.sh m /path/to/sddf-m.pth
```

<a id="validation"></a>
## 验证

在转换工程根目录用 `sha256sum -c build/sddf-s/artifacts.sha256` 核验。将 BIN 复制到 X5，通过 `runtime/python/main.py --model` 指定文件并[评测](../evaluator/README_cn.md)。

<a id="artifacts"></a>
## 产物

ONNX 输入为 RGB float32 NCHW 1x3x640x640。

`build/sddf-s/sddf-s-sf-glu-bpu.onnx` → `build/sddf-s/output/sddf-s-sf-glu-bpu.bin`，输入为 NV12 640 × 640，固定 87 类。

<a id="known-gaps"></a>
## 模型尺寸

S、M、L 均使用 INT8 + INT16 混合精度。运行 `bash samples/vision/sddf/conversion/convert.sh all` 可依次编译三个尺寸。
