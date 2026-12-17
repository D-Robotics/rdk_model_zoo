[English](README.md) | 简体中文

# Qwen3.5-0.8B 在 RDK X5 上运行（看图对话）

<a id="overview"></a>
## 算法与来源

Qwen3.5-0.8B 是一个 8 亿参数的视觉语言模型，能读文字、看图片，并用文字回答。本示例让它在 RDK X5 上完全离线运行：语言模型用 llama.cpp 跑在 8 个 Cortex-A55 核心上，视觉编码器通过本示例新增的 llama.cpp 后端跑在 BPU 上。编码一张图片在 BPU 上只要 0.91 秒（CPU 上要 16.9 秒），文字生成速度为每秒 14.9 个 token。

来源：

- 模型：[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- 推理引擎：[llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)
- 本示例的模型文件：[ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF](https://huggingface.co/ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF)
- 上游项目：[shockley6668/qwen3.5-rdk-x5](https://github.com/shockley6668/qwen3.5-rdk-x5)

<a id="directory"></a>
## 目录结构

```text
qwen3_5-0_8b/
├── model/           # download_model.sh：文本模型、CPU 视觉投影和三个 BPU 视觉编码器，逐个校验 SHA-256
├── runtime/cpp/     # llama.cpp 的 BPU 后端（补丁 + mtmd-bpu）、build.sh、run.sh、聊天窗口和 Ollama 接口
├── conversion/      # 文本量化、视觉编码器改写、ONNX 导出、校准、hb_mapper 编译、交叉编译
├── evaluator/       # 困惑度、BPU 与浮点编码器的相似度、端到端视觉信息检查
├── test_data/       # 两张用于看图提问的图片
├── tests/           # 主机测试：run.sh、模型下载、Ollama 接口
├── README.md
└── README_cn.md
```

<a id="support-matrix"></a>
## 支持矩阵

| 目标板卡 | 规格 | 语言 | 制品与环境 |
| --- | --- | --- | --- |
| x5 | 文本 `s8`（CPU）+ 视觉 448×448 / 576×352 / 352×576（BPU） | C++（llama.cpp） | `qwen3.5-0.8b-x5-s8.gguf`、`mmproj-F16.gguf`、`qwen35_vit_x5_*.bin`；RDK OS 3.5.0、hobot-dnn、ION 内存 1.6 GB 档 |
| x5 | 仅文本（CPU） | C++（llama.cpp） | `qwen3.5-0.8b-x5-s8.gguf`；RDK OS 3.5.0 |
| s100 / s100p / s600 | — | — | 未提供：视觉编码器只针对 X5 的 BPU（Bayes-e）编译 |

BPU 用不了时（ION 内存不够、找不到 `libdnn.so`），图片会改用 `mmproj-F16.gguf` 在 CPU 上编码：回答相同，每张约 17 秒。

<a id="prerequisites"></a>
## 环境前提

- 板卡：RDK X5，在 X5M 8 GB 内存版上测试，RDK OS 3.5.0（Ubuntu 22.04 aarch64）。
- BPU 内存：视觉编码器需要一块约 450 MB 的连续内存，默认 ION 配置（320 + 320 + 128 MB）放不下。改成 1.6 GB 档后重启一次：

  ```bash
  # cwd：任意；会备份 /boot/config.txt
  sudo cp /boot/config.txt /boot/config.txt.bak-qwen35
  sudo srpi-config nonint do_config_ion_memory_x5 "320MB+640MB+640MB" && sudo reboot
  # 恢复：sudo cp /boot/config.txt.bak-qwen35 /boot/config.txt && sudo reboot
  ```

- 在板子上编译：需要板载镜像自带的 git、CMake 3.22.1、GCC 11.2，以及 `/usr/include/dnn` 下的 hobot-dnn 头文件。也可以直接下载预编译包（见快速体验）。
- Python：板载镜像自带的 3.10。`run.sh see` 如果找到 Pillow，会用它挑选编码尺寸；聊天窗口和 Ollama 接口不需要额外的包。
- 磁盘：模型文件 1.2 GB，从源码编译另需约 1.5 GB。内存：模型运行时约 1.2 GB。

<a id="quickstart"></a>
## 快速体验

```bash
# cwd：samples/llm/qwen3_5-0_8b
./model/download_model.sh
# 预期：model/ 下五个文件都显示 "downloaded and verified ..."（共 1.2 GB）；SHA-256 不符的文件会被删除，并改从 hf-mirror.com 重试

# cwd：samples/llm/qwen3_5-0_8b
PREBUILT=1 ./runtime/cpp/build.sh
# 预期：runtime/cpp/build/bin 下出现 llama-cli、llama-server、llama-mtmd-cli、llama-bench（已校验 SHA-256）
# 想在板子上自己编译，就去掉 PREBUILT=1 再运行 ./runtime/cpp/build.sh

# cwd：samples/llm/qwen3_5-0_8b
./runtime/cpp/run.sh see test_data/eagle.jpg "What is in this picture?"
# 预期：输出 "[vision: 576x352 image encoded on the BPU in 0.91 s]"、一句描述，然后是生成速度
```

之后，`./runtime/cpp/run.sh chat` 可以在终端聊天，`HOST=0.0.0.0 ./runtime/cpp/run.sh web` 会打开一个局域网里所有浏览器都能用的聊天窗口（见 [runtime/cpp](runtime/cpp/README_cn.md)）。

<a id="expected-results"></a>
## 预期结果

在 RDK X5（8 GB，RDK OS 3.5.0）上运行 `run.sh see test_data/eagle.jpg "What is in this picture?"`：

```text
[vision: 576x352 image encoded on the BPU in 0.91 s]

A bald eagle and a bluebird are perched on a tree branch against a cloudy sky.

[text: 14.98 tokens per second]
```

整条命令约 18 秒，大部分时间在加载模型；用 `run.sh web` 或 `run.sh serve` 时模型常驻，发图后约 4.4 秒出第一个字。回答的措辞每次可能不同。第二张图的提问方式见 [test_data](test_data/README_cn.md)。

<a id="performance"></a>
## 性能与精度

2026-12-14 在 RDK X5（X5M，8 GB，CPU 1.5 GHz，8 线程，RDK OS 3.5.0）上实测：

| 项目 | 公开 Q4_0 / CPU 编码器 | 本示例 |
| --- | --- | --- |
| 编码一张 448×448 图片 | 16.9 s（CPU） | **0.91 s（BPU）** |
| 文本生成，llama-bench tg32 | 12.4 token/s | **14.9 token/s** |
| 提示词处理，llama-bench pp128 | 63 token/s | 68–71 token/s |
| 服务模式下发图到第一个字 | – | 4.3–4.4 s |

精度按 [evaluator](evaluator/README_cn.md) 中的方法测量：

| 检查项 | 结果 |
| --- | --- |
| 困惑度 WikiText-2 / 中文文本（越低越好） | 19.81 / 6.99（公开 Q4_0：19.15 / 6.90；bf16：17.24 / 6.40） |
| BPU 编码器与浮点编码器在未参与校准图片上的平均余弦相似度 | 0.940（448×448，8 张）、0.953（576×352）、0.951（352×576） |
| 端到端视觉信息损失（配合浮点语言模型） | 10.0 %（448×448，8 张） |

<a id="entry-points"></a>
## 入口索引

- 模型准备：[`model/README_cn.md`](model/README_cn.md) —— 下载并校验五个模型文件。
- C++ 运行：[`runtime/cpp/README_cn.md`](runtime/cpp/README_cn.md) —— 编译、终端聊天、看图、服务、聊天窗口和 Ollama 接口。
- 模型转换：[`conversion/README_cn.md`](conversion/README_cn.md) —— 从官方权重复现文本模型和三个 BPU 编码器。
- 模型评估：[`evaluator/README_cn.md`](evaluator/README_cn.md) —— 困惑度、编码器相似度和板上速度。
- 测试输入：[`test_data/README_cn.md`](test_data/README_cn.md) —— 两张图片和可以问的问题。
- Python 运行：未提供；`runtime/cpp/ask_image.py` 是连接运行中服务的小客户端。

<a id="license"></a>
## 许可说明

- 本示例代码：Apache-2.0，即仓库的 [LICENSE](../../../LICENSE)。
- 模型权重：Apache-2.0，来自 [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/LICENSE)。`mmproj-F16.gguf` 原样取自 [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF)。
- `runtime/cpp/llama.cpp-bpu.patch` 和预编译程序：llama.cpp 采用 MIT 许可。
- `test_data/eagle.jpg`：Lisa Hupp，美国鱼类及野生动物管理局，公有领域。`test_data/letter.jpg` 为本示例制作，其中人名均为虚构。
