[English](README.md) | 简体中文

# SDDF 预编译模型

<a id="artifacts"></a>
## 模型清单

SDDF-S、M、L 各提供一个 INT8 + INT16 混合精度 BIN，每个模型只有一个 BPU 子图。默认下载 S。

脚本按 [X5 清单](../../../../docs/release/x5/models.yaml) 中固定的地址直接下载所选 BIN，并校验字节长度与 SHA-256；如需离线安装，也可通过 `--archive` 从本地 [v0.3.0 发布包](https://github.com/Zh1fen/SDDF-RDKX5/releases/tag/v0.3.0) ZIP 提取。

<a id="directory"></a>
## 目录结构

`download.sh` 调用 `download.py`。[variants.json](variants.json) 列出三个模型的文件名、字节数与 SHA-256。

<a id="preparation"></a>
## 准备模型

从仓库根目录运行。第一条命令在线获取默认模型，第二条从本地 ZIP 提取全部模型。在线下载全部三个尺寸可用 `--variant all`。

```bash
bash samples/vision/sddf/model/download.sh --target x5
bash samples/vision/sddf/model/download.sh --target x5 --variant all --archive sddf-rdkx5-release.zip
```

<a id="accompanying-files"></a>
## 类别表

[classes.json](../test_data/classes.json) 按训练顺序列出固定文本特征对应的 87 个类别。

<a id="local-paths"></a>
## 本地路径

默认路径为 `samples/vision/sddf/model/sddf-s-sf-glu-bpu.bin`。用 `--output-dir` 更换下载目录后，推理时通过 `--model` 指定文件。

<a id="formats-checksums"></a>
## 完整性检查

[X5 清单](../../../../docs/release/x5/models.yaml) 固定每个 BIN 的下载地址与 SHA-256 摘要。下载或解包后逐个校验，已有文件不匹配时停止。
