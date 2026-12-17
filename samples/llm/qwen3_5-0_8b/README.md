English | [简体中文](README_cn.md)

# Qwen3.5-0.8B on RDK X5 (vision-language chat)

<a id="overview"></a>
## Overview

Qwen3.5-0.8B is a 0.8-billion-parameter vision-language model: it reads text and pictures and answers in text. This sample runs it fully offline on the RDK X5. The language model runs on the eight Cortex-A55 cores with llama.cpp; the vision encoder runs on the BPU through a small llama.cpp backend that this sample adds. Encoding one picture takes 0.91 s on the BPU instead of 16.9 s on the CPU, and text is generated at 14.9 tokens per second.

Sources:

- Model: [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
- Inference engine: [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)
- Model files of this sample: [ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF](https://huggingface.co/ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF)
- Upstream project: [shockley6668/qwen3.5-rdk-x5](https://github.com/shockley6668/qwen3.5-rdk-x5)

<a id="directory"></a>
## Directory structure

```text
qwen3_5-0_8b/
├── model/           # download_model.sh: text model, CPU projector and three BPU vision encoders, SHA-256 checked
├── runtime/cpp/     # llama.cpp BPU backend (patch + mtmd-bpu), build.sh, run.sh, chat window and Ollama API adapter
├── conversion/      # Text quantisation, vision encoder rewrite, ONNX export, calibration, hb_mapper compile, cross build
├── evaluator/       # Perplexity, BPU-vs-float similarity and end-to-end visual information checks
├── test_data/       # Two pictures for picture questions
├── tests/           # Host tests: run.sh, model download and the Ollama API adapter
├── README.md
└── README_cn.md
```

<a id="support-matrix"></a>
## Support Matrix

| Target | Variant | Language | Artifact and environment |
| --- | --- | --- | --- |
| x5 | text `s8` (CPU) + vision 448×448 / 576×352 / 352×576 (BPU) | C++ (llama.cpp) | `qwen3.5-0.8b-x5-s8.gguf`, `mmproj-F16.gguf`, `qwen35_vit_x5_*.bin`; RDK OS 3.5.0, hobot-dnn, ION memory 1.6 GB preset |
| x5 | text only (CPU) | C++ (llama.cpp) | `qwen3.5-0.8b-x5-s8.gguf`; RDK OS 3.5.0 |
| s100 / s100p / s600 | — | — | Not provided: the vision encoders are compiled for the X5 BPU (Bayes-e) only |

If the BPU cannot be used (ION memory too small, `libdnn.so` missing), pictures are encoded on the CPU with `mmproj-F16.gguf`: the same answers, about 17 s per picture.

<a id="prerequisites"></a>
## Prerequisites

- Board: RDK X5, tested on X5M with 8 GB RAM, RDK OS 3.5.0 (Ubuntu 22.04 aarch64).
- BPU memory: the vision encoder needs one block of about 450 MB, more than the default ION pools (320 + 320 + 128 MB). Select the 1.6 GB preset once and reboot:

  ```bash
  # cwd: any; keeps a backup of /boot/config.txt
  sudo cp /boot/config.txt /boot/config.txt.bak-qwen35
  sudo srpi-config nonint do_config_ion_memory_x5 "320MB+640MB+640MB" && sudo reboot
  # undo: sudo cp /boot/config.txt.bak-qwen35 /boot/config.txt && sudo reboot
  ```

- Building on the board: git, CMake 3.22.1 and GCC 11.2 from the board image, and the hobot-dnn headers in `/usr/include/dnn`. A prebuilt package can be downloaded instead (see Quick Start).
- Python 3.10 from the board image. `run.sh see` uses Pillow, when present, to pick the encoder size; the chat window and the Ollama API need no extra packages.
- Disk: 1.2 GB of model files, plus about 1.5 GB for a build from source. Memory: about 1.2 GB while the model runs.

<a id="quickstart"></a>
## Quick Start

```bash
# cwd: samples/llm/qwen3_5-0_8b
./model/download_model.sh
# expect: "downloaded and verified ..." for five files in model/ (1.2 GB); a file with a wrong SHA-256 is deleted and retried from hf-mirror.com

# cwd: samples/llm/qwen3_5-0_8b
PREBUILT=1 ./runtime/cpp/build.sh
# expect: llama-cli, llama-server, llama-mtmd-cli and llama-bench in runtime/cpp/build/bin (SHA-256 checked)
# to compile on the board instead, run ./runtime/cpp/build.sh without PREBUILT=1

# cwd: samples/llm/qwen3_5-0_8b
./runtime/cpp/run.sh see test_data/eagle.jpg "What is in this picture?"
# expect: "[vision: 576x352 image encoded on the BPU in 0.91 s]", a one-sentence description, then the generation speed
```

After that, `./runtime/cpp/run.sh chat` chats in the terminal, and `HOST=0.0.0.0 ./runtime/cpp/run.sh web` opens a chat window for every browser on your network (see [runtime/cpp](runtime/cpp/README.md)).

<a id="expected-results"></a>
## Expected Results

`run.sh see test_data/eagle.jpg "What is in this picture?"` on an RDK X5 (8 GB, RDK OS 3.5.0):

```text
[vision: 576x352 image encoded on the BPU in 0.91 s]

A bald eagle and a bluebird are perched on a tree branch against a cloudy sky.

[text: 14.98 tokens per second]
```

The whole command takes about 18 s, mostly loading the models; with `run.sh web` or `run.sh serve` they stay loaded and the first word arrives about 4.4 s after a picture is sent. The wording of answers can vary. [test_data](test_data/README.md) lists questions for the second picture.

<a id="performance"></a>
## Performance and Accuracy

Measured on RDK X5 (X5M, 8 GB, CPU at 1.5 GHz, 8 threads, RDK OS 3.5.0) on 2026-12-14:

| Item | Public Q4_0 / CPU encoder | This sample |
| --- | --- | --- |
| Encode one 448×448 picture | 16.9 s (CPU) | **0.91 s (BPU)** |
| Text generation, llama-bench tg32 | 12.4 tokens/s | **14.9 tokens/s** |
| Prompt processing, llama-bench pp128 | 63 tokens/s | 68–71 tokens/s |
| First word after sending a picture (server) | – | 4.3–4.4 s |

Accuracy, measured as described in [evaluator](evaluator/README.md):

| Check | Result |
| --- | --- |
| Perplexity WikiText-2 / Chinese text (lower is better) | 19.81 / 6.99 (public Q4_0: 19.15 / 6.90; bf16: 17.24 / 6.40) |
| BPU encoder vs float encoder, mean cosine similarity on held-out pictures | 0.940 (448×448, 8 pictures), 0.953 (576×352), 0.951 (352×576) |
| Visual information lost, end-to-end with the float language model | 10.0 % (448×448, 8 pictures) |

<a id="entry-points"></a>
## Entry Points

- Model preparation: [`model/README.md`](model/README.md) — downloads and checks the five model files.
- C++ runtime: [`runtime/cpp/README.md`](runtime/cpp/README.md) — build, terminal chat, picture questions, server, chat window and Ollama API.
- Conversion: [`conversion/README.md`](conversion/README.md) — reproduces the text model and the three BPU encoders from the official weights.
- Evaluation: [`evaluator/README.md`](evaluator/README.md) — perplexity, encoder similarity and board speed.
- Test inputs: [`test_data/README.md`](test_data/README.md) — the two pictures and questions to ask.
- Python runtime: not provided; `runtime/cpp/ask_image.py` is a small client for a running server.

<a id="license"></a>
## License

- Code of this sample: Apache-2.0, the repository [LICENSE](../../../LICENSE).
- Model weights: Apache-2.0, from [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/LICENSE). `mmproj-F16.gguf` is an unchanged copy from [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF).
- `runtime/cpp/llama.cpp-bpu.patch` and the prebuilt programs: llama.cpp is MIT licensed.
- `test_data/eagle.jpg`: Lisa Hupp, U.S. Fish and Wildlife Service, public domain. `test_data/letter.jpg` was made for this sample; its names are fictional.
