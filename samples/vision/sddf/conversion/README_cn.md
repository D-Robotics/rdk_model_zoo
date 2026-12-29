[English](README.md) | 简体中文

# RDK X5 SDDF 模型转换

<a id="source-model"></a>
## 原始权重

使用 [ModelScope 上的 SDDF 权重](https://modelscope.cn/models/yifengzhan/SDDF)或同尺寸的 PyTorch 权重（`.pth`），编译 INT8 + INT16 混合精度 BIN。

<a id="directory"></a>
## 目录结构

[convert.sh](convert.sh) 将[指定版本的 SDDF-RDKX5](https://github.com/Zh1fen/SDDF-RDKX5/tree/27d85049bc79679d46d895c7b38c4cc9c9c0e7ba) 下载到 `$HOME/.cache/rdk-sddf/<revision>`。若已有该版本的干净工作区，可设置 `SDDF_WORKSPACE` 指向它。

- `recipes/` 存放导出与编译脚本。
- `build/sddf-<size>/` 存放 ONNX、BIN 与校验文件。

<a id="toolchain-targets"></a>
## 工具链

- 使用 x86-64 Linux 或 WSL 2，安装 Git、Bash、curl 和 Docker Engine，确保当前用户可以访问 Docker。
- 脚本使用 `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8` 镜像，目标架构为 X5 的 `bayes-e`。

<a id="export"></a>
## 导出

下方[编译命令](#compile)会自动执行两步导出。

1. `recipes/prepare.sh` 准备环境。`recipes/sddf/build.sh` 导出视觉头和文本投影，合并为一张 ONNX 计算图。
2. `recipes/sddf/rewrite_peak.py` 改写峰值坐标计算。ONNX 输入为 RGB float32，布局 NCHW，形状 `(1, 3, 640, 640)`。

<a id="calibration"></a>
## 校准

脚本获取 48 张 OVCOD-D 训练图，按 640 × 640 RGB NCHW 输入校准。校准方式为 max，分位数为 0.99995，敏感节点使用 INT16。

<a id="compile"></a>
## 编译

在 Model Zoo 仓库根目录选择 `s`、`m`、`l` 或 `all`。脚本按尺寸选择 mapper YAML，调用 `hb_mapper makertbin` 编译。第二条命令演示如何使用自己的 M 权重。

```bash
bash samples/vision/sddf/conversion/convert.sh s
bash samples/vision/sddf/conversion/convert.sh m /path/to/sddf-m.pth
```

<a id="validation"></a>
## 验证

在开发机的转换工程根目录校验 S 模型。

```bash
sha256sum -c build/sddf-s/artifacts.sha256
```

将 BIN 复制到 X5 的 Model Zoo 仓库根目录。执行下方命令，在 `sddf-results/result.jpg` 中查看猫头鹰检测框，再用同一文件[评测](../evaluator/README_cn.md)。

```bash
python3 samples/vision/sddf/runtime/python/main.py --target x5 --model ./sddf-s-sf-glu-bpu.bin
```

<a id="artifacts"></a>
## 产物

X5 BIN 输入为 640 × 640 NV12，内置 87 个 OVCOD-D 类别。M、L 模型将下方路径中的 `sddf-s` 换为 `sddf-m` 或 `sddf-l`。

- ONNX · `build/sddf-s/sddf-s-sf-glu-bpu.onnx`
- BIN · `build/sddf-s/output/sddf-s-sf-glu-bpu.bin`

<a id="known-gaps"></a>
## 批量编译

使用发布权重时，可用 `all` 依次编译 S、M、L。指定自有权重时，每次选择一个尺寸。

```bash
bash samples/vision/sddf/conversion/convert.sh all
```
