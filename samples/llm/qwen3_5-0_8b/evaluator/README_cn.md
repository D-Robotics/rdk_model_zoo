[English](README.md) | 简体中文

# 模型评估 — Qwen3.5-0.8B（RDK X5）

<a id="dataset"></a>
## 数据集

| 检查项 | 数据 | 来源 |
| --- | --- | --- |
| 英文困惑度 | WikiText-2 raw 测试集的前 400,000 字节 | [ggml-org/ci](https://huggingface.co/datasets/ggml-org/ci) 中的 `wikitext-2-raw-v1.zip`，由 `perplexity.sh` 下载 |
| 中文困惑度 | RDK 文档的三页 | `github.com/D-Robotics/rdk_doc`，由 `perplexity.sh` 下载 |
| BPU 编码器精度 | 未参与校准的 20 张 COCO val2017 照片和 2 张文字页 | `conversion/prepare_data.py` |

<a id="directory"></a>
## 目录结构

```text
evaluator/
├── perplexity.sh   # 计算一个或多个 GGUF 文件在中英文文本上的困惑度
├── eval_quant.py   # BPU 量化编码器与浮点编码器对比：逐图余弦相似度
├── eval_e2e.py     # 通过浮点语言模型衡量量化编码器丢失了多少视觉信息
├── README.md
└── README_cn.md
```

<a id="environment"></a>
## 环境

- `perplexity.sh`：用 `conversion/setup_server.sh` 和 `conversion/build_llama.sh host` 准备好的 x86 服务器（使用 `build/host/bin/llama-perplexity`），或任何装有 llama.cpp b13171 的机器。
- `eval_quant.py`：同一台服务器，`venv-mapper`（用 hb_mapper 的 `HB_ONNXRuntime` 仿真运行量化模型）。
- `eval_e2e.py`：同一台服务器，`venv-torch`，transformers 5.2 及以上；约 4 GB 内存。
- 板上速度：RDK X5，模型文件见 [model](../model/README_cn.md)，运行 `runtime/cpp/run.sh bench`。

<a id="command"></a>
## 运行命令

```bash
# cwd：samples/llm/qwen3_5-0_8b
W=~/qwen35-x5 THREADS=48 ./evaluator/perplexity.sh ~/qwen35-x5/models/gguf/qwen3.5-0.8b-x5-s8.gguf
# 预期："qwen3.5-0.8b-x5-s8.gguf wiki Final estimate: PPL = 19.8136 +/- 0.43254" 和 "... zh Final estimate: PPL = 6.9875 +/- 0.13697"

# cwd：~/qwen35-x5
venv-torch/bin/python <sample>/conversion/make_refs.py models/hf data/eval_448x448 448 448
venv-mapper/bin/python <sample>/evaluator/eval_quant.py --model bpu/qwen35_vit_x5_448x448/qwen35_vit_x5_448x448_quantized_model.onnx --eval data/eval_448x448 --n 8 --save bpu/emb/448
# 预期：每张图一行，最后是 "AVG cos mean=0.94..."
venv-torch/bin/python <sample>/evaluator/eval_e2e.py --hf models/hf --eval data/eval_448x448 --emb bpu/emb/448
# 预期：每张图的浮点与 BPU 描述，最后是 "LOST 448: 10.0% of visual information over 8 images"

# cwd：samples/llm/qwen3_5-0_8b（在板子上）
./runtime/cpp/run.sh bench
# 预期：8 线程 tg32 约 14.9 token/s
```

`perplexity.sh` 可以一次传入多个 GGUF 文件，对每个文件运行 `llama-perplexity -c 1024 --chunks 40 -ngl 0`。

<a id="metrics"></a>
## 指标

- 困惑度：语言模型对真实文本的"意外程度"，越低越好。每种语言 40 个 1,024 token 的窗口。
- 余弦相似度：逐个图像 token 比较 BPU 编码器和浮点编码器的输出；先取一张图所有 token 的平均和最小值，再对所有图片取平均。
- 视觉信息损失：浮点模型先为每张图写一段描述，再分别用浮点图像特征（`base`）、BPU 特征和空白特征（`no-image`）计算这段描述的损失。损失比例 = (BPU − base) / (no-image − base)：0 % 表示 BPU 特征和浮点特征一样好，100 % 表示和没有图片一样。

<a id="outputs"></a>
## 输出

- `perplexity.sh` 对每个文件、每种语言输出一行 `Final estimate`，完整日志保存在 `$W/data/ppl/`。
- `eval_quant.py` 每张图输出一行，最后一行是 `AVG`；加 `--save` 时把每张图的 BPU 特征保存为 `.npy`，供 `eval_e2e.py` 使用。
- `eval_e2e.py` 输出各图的描述，每个特征目录输出一行 `LOST`。

<a id="reference-results"></a>
## 参考结果

| 检查项 | 数值 | 测量条件 |
| --- | --- | --- |
| 困惑度，本示例（`s8`），WikiText-2 / 中文 | 19.81 / 6.99 | 2026-12-15，x86 服务器，48 线程 |
| 困惑度，公开 Q4_0 | 19.15 / 6.90 | 同上 |
| 困惑度，bf16 | 17.24 / 6.40 | 同上 |
| BPU 与浮点平均余弦相似度，448×448 / 576×352 / 352×576 | 0.940 / 0.953 / 0.951 | hb_mapper 仿真，留出图片 |
| 视觉信息损失，448×448 | 10.0 %（8 张图） | 浮点语言模型，transformers |
| RDK X5 文本生成，tg32 | 14.9 token/s（公开 Q4_0：12.4） | 2026-12-14，X5M 8 GB，8 线程 |
| RDK X5 图片编码，448×448 | BPU 0.91 s（CPU：16.9 s） | 同上 |

`s8` 文件的困惑度比公开 Q4_0 略高，但在 A55 上文本生成快 20 %。

<a id="boundaries"></a>
## 适用边界

- 困惑度只用了较短的片段（每种语言 40 个窗口）；请用同一脚本比较不同文件，不要和别处测得的数字直接比较。
- 编码器检查在服务器上用 hb_mapper 仿真量化模型完成；板上结果在舍入误差内一致。
- 这些检查衡量的是与原始模型的接近程度，而不是基准测试上的答题质量。
