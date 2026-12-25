[English](README.md) | 简体中文

# 模型转换 — Qwen3.5-0.8B（RDK X5）

<a id="source-model"></a>
## 源模型

- 框架：PyTorch 2.6.0（CPU）和 transformers 5.2 及以上；GGUF 转换与量化使用 llama.cpp b13171。
- 权重：[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) 的 `model.safetensors-00001-of-00001.safetensors`，由 `setup_server.sh` 下载。
- 对应关系：文本模型是官方语言模型按下文方法量化而成；BPU 文件包含官方视觉编码器（12 层，隐藏维度 768）及其 2×2 合并层，在 `vit_bpu.py` 中改写，数学上不变（浮点下与 Hugging Face 的余弦相似度 0.9999）。

<a id="directory"></a>
## 目录结构

```text
conversion/
├── setup_server.sh     # x86 服务器准备，不需要 root 和 Docker：交叉编译器、hb_mapper、PyTorch、llama.cpp、权重
├── build_llama.sh      # 编译 llama.cpp：a55（带 BPU 后端的板端程序）、host（量化工具）
├── aarch64-x5.cmake    # RDK X5 的 CMake 工具链（Cortex-A55，glibc 2.35）
├── quantize_text.sh    # 官方权重 -> s8 / s8d8 / e4 GGUF
├── fix_imatrix.py      # 把重要性矩阵映射到 llama.cpp 合并后的张量名
├── vit_bpu.py          # 为 BPU 改写的视觉编码器
├── prepare_data.py     # 校准与留出评估图片（COCO val2017 + 生成的文字页）
├── export_onnx.py      # 导出 ONNX（opset 11）并与 Hugging Face 比对
├── make_config.py      # hb_mapper 配置：int16 节点、校准、优化级别
├── make_refs.py        # 留出图片的浮点参考输出
├── quantize_only.sh    # 只做校准和量化、不做漫长的编译，用于调精度
├── build_vit.sh        # 一个编码器从头到尾的完整流程
├── README.md
└── README_cn.md
```

<a id="toolchain-targets"></a>
## 工具链与目标

| 目标板卡 | march | OE 版本 | 配置 |
| --- | --- | --- | --- |
| x5 | bayes-e | `rdkx5-yolo-mapper` 1.0.1（pip），HBDK 3.49.15 | `make_config.py`，由 `build_vit.sh` 调用 |

服务器：x86_64 Ubuntu 22.04，不需要 root 和 Docker，约 50 GB 磁盘；32 核上编译一个编码器约 1 小时。

```bash
# cwd：samples/llm/qwen3_5-0_8b
W=~/qwen35-x5 ./conversion/setup_server.sh
# 预期：~/qwen35-x5 下有 cross/、venv-mapper/、venv-torch/、src/llama.cpp（b13171）和 models/hf/
./conversion/build_llama.sh host
# 预期：~/qwen35-x5/build/host/bin/llama-quantize
```

<a id="export"></a>
## 导出（ONNX）

`vit_bpu.py` 把编码器改写成 BPU 能量化的形式：16 个数值特别大的通道单独放在一个张量里；注意力按 exp(s − max) 计算，拆成小值和大值两部分分别量化，最后再乘 1/sum；查表的输入范围收窄到真正弯曲的那一段；注意力图保持转置形态，减少内存读写。

```bash
# cwd：~/qwen35-x5
venv-torch/bin/python <sample>/conversion/export_onnx.py --hf models/hf --out bpu/qwen35_vit_x5_448x448.onnx --size 448 448 --image data/images/coco_000000000139.jpg
# 预期：输出 "rewrite vs HF: tokens=196 cos min=0.99... mean=0.9999..."，ONNX 输入 pixel_values 为 1x3x448x448 float32（NCHW，归一化到 [-1, 1]），输出 1x1024x14x14
```

<a id="calibration"></a>
## 校准

- 数据集：COCO val2017 的 90 张照片（编号列在 `prepare_data.py` 中）和 10 张生成的文字页。其中 20 张照片和 2 张文字页留作评估，其余（照片全部下载成功时为 78 张）用于校准。
- 已发布文件：448×448 用每隔 5 张取 1 张的 16 张图校准（`STEP=5`）；576×352 和 352×576 用全部 78 张。
- 配置：`make_config.py` —— 所有支持的节点用 int16 输入输出，校准方式 `max`，percentile 1.0，只输入给 MatMul 的张量用 int8。

```bash
# cwd：~/qwen35-x5
venv-torch/bin/python <sample>/conversion/prepare_data.py --dir data --size 448 448
# 预期：输出 "calib 78 data/calib_448x448" 和 "eval 22 data/eval_448x448"
```

<a id="compile"></a>
## 编译

```bash
# cwd：samples/llm/qwen3_5-0_8b
W=~/qwen35-x5 ./conversion/build_vit.sh 448 448 5      # 方图，16 张校准图
W=~/qwen35-x5 ./conversion/build_vit.sh 352 576        # 横图：qwen35_vit_x5_576x352.bin
W=~/qwen35-x5 ./conversion/build_vit.sh 576 352        # 竖图：qwen35_vit_x5_352x576.bin
# 预期：~/qwen35-x5/bpu/qwen35_vit_x5_<宽>x<高>/qwen35_vit_x5_<宽>x<高>.bin，每个约 145 MB
```

参数顺序是高、宽；文件名是 `qwen35_vit_x5_<宽>x<高>.bin`。`build_vit.sh` 依次执行上面三步，再用 O2 优化级别运行 `hb_mapper makertbin`（板上 0.91 秒；O1 编译只要 5 分钟，但板上要 3.5 秒）。

文本模型 s8（`ssm_out` 为 Q8_0，其余量化张量为 Q4_0）：

```bash
# cwd：samples/llm/qwen3_5-0_8b
GATE=q4_0 W=~/qwen35-x5 ./conversion/quantize_text.sh s8 ~/qwen35-x5/models/gguf/qwen3.5-0.8b-x5-s8.gguf
# 预期：SHA-256 为 3fbfbeeffccd616be9038d2eb4a66817246caecf45536977537b8b17b6d2f1bd，与发布文件完全一致
```

不加 `GATE=q4_0` 时，线性注意力层的门控保持 Q8_0（大 0.3 MB）。`s8d8` 让 `ffn_down` 也保持 Q8_0，`e4` 则全部为 Q4_0。

交叉编译板端程序（`PREBUILT=1 ./runtime/cpp/build.sh` 下载的预编译包就是这样生成的）：

```bash
# cwd：samples/llm/qwen3_5-0_8b；先把板子的 /usr/include/dnn 复制到 ~/qwen35-x5/dnn_include/dnn
W=~/qwen35-x5 ./conversion/build_llama.sh a55
# 预期：~/qwen35-x5/build/a55/bin/llama-server 等 aarch64 程序
```

<a id="validation"></a>
## 运行编译后的模型

- 上板前先和浮点编码器比对：`make_refs.py` 和 `eval_quant.py`，见 [evaluator](../evaluator/README_cn.md)。预期平均余弦相似度：448×448 约 0.94，另外两个尺寸约 0.95。
- 在板子上：把 `.bin` 复制到 `model/`，运行 `./runtime/cpp/run.sh see test_data/eagle.jpg "What is in this picture?"`。预期输出 `[vision: 576x352 image encoded on the BPU in 0.91 s]` 和正确的描述。布局不对时会提示 `bpu: ... uses NHWC tensors`，并改用 CPU 编码器。

<a id="artifacts"></a>
## 产物

| 制品 | 目标板卡 | 位置 |
| --- | --- | --- |
| `qwen3.5-0.8b-x5-s8.gguf` | x5 | `~/qwen35-x5/models/gguf/` |
| `qwen35_vit_x5_448x448.bin` | x5 | `~/qwen35-x5/bpu/qwen35_vit_x5_448x448/` |
| `qwen35_vit_x5_576x352.bin` | x5 | `~/qwen35-x5/bpu/qwen35_vit_x5_576x352/` |
| `qwen35_vit_x5_352x576.bin` | x5 | `~/qwen35-x5/bpu/qwen35_vit_x5_352x576/` |

`mmproj-F16.gguf` 不在这里转换，它原样取自 [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF)。把文件复制到 `samples/llm/qwen3_5-0_8b/model/` 即可使用。

<a id="known-gaps"></a>
## 补充准备

- `setup_server.sh` 需要服务器上已安装 [uv](https://docs.astral.sh/uv/)。
- `build_llama.sh a55` 需要板子的 hobot-dnn 头文件：`scp -r root@<板子IP>:/usr/include/dnn ~/qwen35-x5/dnn_include/`。
- `quantize_text.sh` 会从 [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) 下载重要性矩阵，并用 `fix_imatrix.py` 转换其中的旧张量名。
- `prepare_data.py` 从 `images.cocodataset.org` 下载 COCO 照片；下载失败的照片会被跳过，校准集也会随之变化。
- `vit_bpu.py` 中的 16 个异常通道（`OUTLIERS`）是针对本模型测得的；微调后的模型需要重新统计。
