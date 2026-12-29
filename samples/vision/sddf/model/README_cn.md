[English](README.md) | 简体中文

# RDK X5 预编译 SDDF 模型

<a id="artifacts"></a>
## 模型清单

每个 X5 BIN 包含一个 INT8 + INT16 混合精度 BPU 子图。Python 和 C++ 共用模型文件。

| `--target` | `--variant` | BIN | 字节数 |
| --- | --- | --- | ---: |
| `x5` | `s` | `sddf-s-sf-glu-bpu.bin` | 15,936,479 |
| `x5` | `m` | `sddf-m-sf-glu-bpu.bin` | 30,878,687 |
| `x5` | `l` | `sddf-l-sf-glu-bpu.bin` | 49,032,159 |

<a id="directory"></a>
## 目录结构

- [download.sh](download.sh) 调用 [download.py](download.py) 下载或解压指定模型。
- [variants.json](variants.json) 记录文件名、字节数与 SHA-256。

<a id="preparation"></a>
## 准备模型

在仓库根目录执行以下命令之一。脚本按 [X5 清单](../../../../docs/release/x5/models.yaml)中的地址下载 S（默认）、M、L 或全部模型。

```bash
bash samples/vision/sddf/model/download.sh --target x5
bash samples/vision/sddf/model/download.sh --target x5 --variant m
bash samples/vision/sddf/model/download.sh --target x5 --variant l
bash samples/vision/sddf/model/download.sh --target x5 --variant all
```

离线安装时，将 [v0.3.0 发布包](https://github.com/Zh1fen/SDDF-RDKX5/releases/tag/v0.3.0)复制到仓库根目录，再执行以下命令。

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant all --archive sddf-rdkx5-release.zip
```

<a id="accompanying-files"></a>
## 类别表

[classes.json](../test_data/classes.json) 按训练顺序列出模型内置的 87 个 OVCOD-D 类别。显示标签时按类别 ID（0–86）索引。

<a id="local-paths"></a>
## 本地路径

两个运行时默认加载 `samples/vision/sddf/model/sddf-s-sf-glu-bpu.bin`。用 `--output-dir` 更换下载目录后，推理时通过 `--model` 指定文件。

<a id="formats-checksums"></a>
## BIN 校验值

脚本校验新文件的字节数与 SHA-256。已有文件的摘要一致时直接复用，摘要不符时停止安装。若要保留本地自编译文件，可另选 `--output-dir`。

| 模型 | SHA-256 |
| --- | --- |
| SDDF-S | `5317f8c6db68f4b405a0763d4942009991fbccd9601a754f6e7d117cf987dff9` |
| SDDF-M | `fa664008e1620ab0ac8d7c5e5b0bc91402acfefae60891684e2eb88b83be914c` |
| SDDF-L | `f031ae729b9aa69da76e492d181acd6761ed0a0666b223cb4654a54bb0a57477` |
