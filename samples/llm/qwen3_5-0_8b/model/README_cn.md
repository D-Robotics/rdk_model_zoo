[English](README.md) | 简体中文

# 模型制品 — Qwen3.5-0.8B（RDK X5）

<a id="artifacts"></a>
## 制品清单

| 制品 | 格式 | 目标板卡 | 阶段 | 来源 |
| --- | --- | --- | --- | --- |
| `qwen3.5-0.8b-x5-s8.gguf` | GGUF | x5 | 语言模型（CPU） | 下载 |
| `mmproj-F16.gguf` | GGUF | x5 | CPU 视觉编码器，BPU 不可用时的备用 | 下载 |
| `qwen35_vit_x5_448x448.bin` | BPU (.bin) | x5 | BPU 视觉编码器，方图 | 下载 |
| `qwen35_vit_x5_576x352.bin` | BPU (.bin) | x5 | BPU 视觉编码器，横图 | 下载 |
| `qwen35_vit_x5_352x576.bin` | BPU (.bin) | x5 | BPU 视觉编码器，竖图 | 下载 |

所有文件来自 [ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF](https://huggingface.co/ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF)。[conversion](../conversion/README_cn.md) 说明如何从官方权重重新生成它们。

<a id="directory"></a>
## 目录结构

```text
model/
├── download_model.sh   # 下载上表文件并校验 SHA-256
├── README.md
└── README_cn.md
```

<a id="preparation"></a>
## 准备步骤

```bash
# cwd：samples/llm/qwen3_5-0_8b
./model/download_model.sh          # 五个文件，共 1.2 GB
./model/download_model.sh text     # 只下文本模型，466 MB
# 预期：每个文件显示 "downloaded and verified <文件>"，已存在的显示 "verified <文件>"
```

- 每个文件都按下表的 SHA-256 校验。不符的文件会被删除，并改从 `https://hf-mirror.com` 重新下载；仍失败则报错退出。
- 下载中断后再次运行会断点续传。
- `MODEL_DIR=<目录>` 改变存放位置；`HF_ENDPOINT=<地址>` 优先使用其他 Hugging Face 镜像。

<a id="accompanying-files"></a>
## 伴随文件

| 文件 | 作用 | 是否必需 |
| --- | --- | --- |
| `runtime/cpp/no_think.jinja` | `run.sh see` 使用的对话模板，让模型不输出思考过程直接回答 | `see` 需要 |

语言模型的分词器和对话模板已包含在 GGUF 文件中。

<a id="local-paths"></a>
## 本地路径

- 文件位置：`samples/llm/qwen3_5-0_8b/model/`
- `runtime/cpp/run.sh` 默认读取这个目录（`MODEL_DIR`，默认为相对 `run.sh` 的 `../../model`），并加载其中所有 `qwen35_vit_x5_*x*.bin`。

<a id="formats-checksums"></a>
## 格式与校验值

| 制品 | 格式 | SHA-256 | 校验值来源 |
| --- | --- | --- | --- |
| `qwen3.5-0.8b-x5-s8.gguf` | GGUF | `3fbfbeeffccd616be9038d2eb4a66817246caecf45536977537b8b17b6d2f1bd` | Hugging Face 发布记录 |
| `mmproj-F16.gguf` | GGUF | `56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453` | Hugging Face 发布记录 |
| `qwen35_vit_x5_448x448.bin` | BPU (.bin) | `c345535cc71e8bb93caca0a3177a726e51407cb8a7ad112daa59bece6ccbe850` | Hugging Face 发布记录 |
| `qwen35_vit_x5_576x352.bin` | BPU (.bin) | `7a9decb68deb37d0220b8046b542e017694c47030a4b06b52f534721a6ae6fc6` | Hugging Face 发布记录 |
| `qwen35_vit_x5_352x576.bin` | BPU (.bin) | `c9e72dc756c3ebc9f380209444074e4b53cf0e4621273642de206c28f8a3aa68` | Hugging Face 发布记录 |
