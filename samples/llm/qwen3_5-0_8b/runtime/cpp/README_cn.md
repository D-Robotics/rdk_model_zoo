[English](README.md) | 简体中文

# C++ 运行 — Qwen3.5-0.8B（RDK X5）

<a id="overview"></a>
## C++ 推理

本目录用 llama.cpp b13171 加上一个 BPU 视觉编码器后端运行模型。`llama.cpp-bpu.patch` 在 llama.cpp 的多模态库里加了一个编译选项和一个调用入口；`mtmd-bpu.cpp` 通过 `libdnn.so` 加载编译好的编码器并在 BPU 上运行。文本生成仍在 CPU 上。

<a id="directory"></a>
## 目录结构

```text
runtime/cpp/
├── build.sh              # 在板子上编译带 BPU 后端的 llama.cpp，或下载同样的程序（PREBUILT=1）
├── run.sh                # 入口：chat、ask、see、serve、web、bench
├── llama.cpp-bpu.patch   # tools/mtmd 中的 MTMD_BPU 编译选项、固定尺寸缩放和编码入口
├── mtmd-bpu.h            # 补丁使用的 BPU 编码器接口
├── mtmd-bpu.cpp          # 运行时加载 libdnn.so、运行编码器，任何失败都退回 CPU
├── no_think.jinja        # 单次看图提问用的对话模板，不输出思考过程
├── ask_image.py          # 向运行中的服务提问图片，流式输出回答
├── ollama_api.py         # 架在 llama-server 前面的 Ollama 兼容接口（只用标准库）
├── README.md
└── README_cn.md
```

<a id="supported-boards"></a>
## 适用板卡

| 板卡 | C++ 入口 | 要求 |
| --- | --- | --- |
| RDK X5 | 可用 | RDK OS 3.5.0、hobot-dnn（`/usr/include/dnn`、`libdnn.so`）、BPU 编码器需要 ION 内存 1.6 GB 档；模型文件见 [model](../../model/README_cn.md) |
| RDK S100 / S100P / S600 | — | 编码器只针对 X5 的 BPU（Bayes-e）编译 |

<a id="dependencies"></a>
## 依赖

- 板上编译：RDK OS 3.5.0 镜像自带的 GCC 11.2、CMake 3.22.1 和 git；`/usr/include/dnn` 下的 hobot-dnn 头文件；能访问 github.com。
- 运行：板载镜像的 `libdnn.so`，运行时加载；找不到时视觉编码器改在 CPU 上运行。`ask_image.py`、`ollama_api.py` 和 `run.sh see` 的编码器选择需要 Python 3.10（Pillow 可选）。
- 也可以在 x86_64 Ubuntu 22.04 服务器上交叉编译：见 [conversion/build_llama.sh](../../conversion/README_cn.md)。

<a id="build"></a>
## 构建

```bash
# cwd：samples/llm/qwen3_5-0_8b/runtime/cpp
./build.sh
# 预期：build/bin 下出现 llama-cli、llama-server、llama-mtmd-cli、llama-bench；6 个并行任务约 45 分钟
```

`build.sh` 把 llama.cpp 的 `b13171` 标签克隆到 `build/llama.cpp`，把 `mtmd-bpu.h`/`mtmd-bpu.cpp` 复制到 `tools/mtmd`，打上 `llama.cpp-bpu.patch`，并用 `-DMTMD_BPU=ON -DMTMD_BPU_INCLUDE=/usr/include -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` 配置（Cortex-A55：有 dot product，没有 i8mm）。`JOBS=<n>` 设置并行任务数（默认 6）。

也可以直接下载预编译程序，它们由 `conversion/build_llama.sh a55` 交叉编译得到：

```bash
# cwd：samples/llm/qwen3_5-0_8b/runtime/cpp
PREBUILT=1 ./build.sh
# 预期：先校验 qwen35-x5-runtime.tar.gz 的 SHA-256，然后 build/bin 下出现四个程序
```

<a id="run"></a>
## 运行

```bash
# cwd：samples/llm/qwen3_5-0_8b/runtime/cpp
./run.sh chat                                                # 终端聊天；输入 /exit 退出
./run.sh see ../../test_data/eagle.jpg "What is in this picture?"
HOST=0.0.0.0 ./run.sh web                                    # 对局域网打开聊天窗口和 Ollama 接口
./ask_image.py ../../test_data/letter.jpg "When is my appointment?"   # 需要 serve 或 web 正在运行
./run.sh bench                                               # 文本速度
# 预期：see 会在回答前输出 "[vision: 576x352 image encoded on the BPU in 0.91 s]"
```

`run.sh web` 会打印地址，例如 `chat window: http://192.168.1.20:8080` 和 `for Ollama apps: http://192.168.1.20:11434`。聊天窗口是 llama.cpp 自带的网页，点 `+` 可以加图片。在 Ollama 客户端里把服务器填成第二个地址，模型选 `qwen3.5:0.8b`。已经在运行时再执行一次，只会打印地址而不会报错；按 Ctrl+C 或运行 `pkill -f ollama_api.py` 会连同模型一起关闭。

<a id="parameters"></a>
## 参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `chat` | – | 终端交互聊天（`llama-cli`） |
| `ask "<问题>"` | – | 回答一次后退出；`N` 设置 token 上限（默认 512） |
| `see <图片> "<问题>"` | 问题：`描述一下这张图片。` | 单次看图提问，只加载适合这张图的编码器；`TEMP_`（默认 0.2）和 `N`（默认 256） |
| `serve [端口]` | 8080 | OpenAI 兼容服务和 llama.cpp 自带聊天网页；网页的工具说明已关闭 |
| `web [端口]` | 11434 | 在 `LLM_PORT`（默认 8080）上运行 `serve`，并在指定端口运行 `ollama_api.py`；`ollama` 是同一个命令 |
| `bench` | – | `llama-bench`，4 和 8 线程，pp128 和 tg32 |
| `MODEL_DIR` | `../../model` | 模型文件目录 |
| `BIN_DIR` | `./build/bin` | `build.sh` 生成的程序目录 |
| `MODEL` | `$MODEL_DIR/qwen3.5-0.8b-x5-s8.gguf` | 语言模型 |
| `VIT` | `$MODEL_DIR/qwen35_vit_x5_*x*.bin` 全部 | BPU 编码器，逗号分隔 |
| `CPU_VISION` | 0 | 设为 1 时图片在 CPU 上编码 |
| `THREADS` | 8 | CPU 线程数 |
| `CTX` | 4096 | 上下文长度（token） |
| `THINK` | 0 | 设为 1 时模型先思考再回答 |
| `HOST` | 127.0.0.1 | `serve` 和 `web` 的监听地址；0.0.0.0 表示对局域网开放，没有密码 |

<a id="interface-lifecycle"></a>
## 接口与资源生命周期

- `mtmd_bpu_vit::get()`（见 `mtmd-bpu.h`）返回进程内唯一的编码器；`MTMD_BPU_VIT` 未设置或初始化失败时返回 `nullptr`。第一次调用时用 `dlopen` 加载 `libdnn.so`，用 `hbDNNInitializeFromFiles` 加载列出的每个 `.bin`，并分配输入输出张量；`llama-server` 启动时就会调用，所以第一张图不会更慢。资源一直保留到进程退出。
- `pick_size(w, h)` 返回长宽比最接近的编译尺寸，llama.cpp 会把图片拉伸到这个尺寸。`supports(w, h)` 表示是否加载了该尺寸的编码器。
- `encode(rgb, w, h, n_embd, out)` 接收归一化后的浮点图片，调用 `hbDNNInfer` 和 `hbDNNWaitTaskDone`，按 llama.cpp 的 token 顺序写出 `n_tokens × n_embd` 的嵌入。任何错误都返回 `false`，补丁随后改用 `mmproj-F16.gguf` 的 CPU 编码器。
- 同一时间只编码一张图；`llama-server` 以单槽位运行（`-np 1`）。

<a id="results-interpretation"></a>
## 结果解释

- `[vision: <宽>x<高> image encoded on the BPU in <秒> s]`：使用的编码器尺寸和 BPU 耗时。显示 `on the CPU` 表示没用上 BPU，前一行会说明原因（例如 `bpu: ... failed`）。
- `[text: <n> tokens per second]`（`see`）和 `[first word after <秒> s, then <n> tokens per second]`（`ask_image.py`）：生成速度。
- 缺少程序或模型时，`run.sh` 以 1 退出并说明缺哪一步。
- 服务提供 OpenAI 的 `/v1/chat/completions`；`ollama_api.py` 提供 Ollama 的 `/api/chat`、`/api/generate`、`/api/tags`、`/api/show`、`/api/ps` 和 `/api/version`，模型管理类请求返回 501。
