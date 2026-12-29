English | [简体中文](README_cn.md)

# C++ Runtime — Qwen3.5-0.8B on RDK X5

<a id="overview"></a>
## C++ inference

This directory runs the model with llama.cpp b13171 plus a BPU backend for the vision encoder. `llama.cpp-bpu.patch` adds a build option and a hook in llama.cpp's multimodal library; `mtmd-bpu.cpp` loads the compiled encoders through `libdnn.so` and runs them on the BPU. Text generation stays on the CPU.

<a id="directory"></a>
## Directory structure

```text
runtime/cpp/
├── build.sh              # builds llama.cpp with the BPU backend on the board, or downloads the same programs (PREBUILT=1)
├── run.sh                # entry point: chat, ask, see, serve, web, bench
├── llama.cpp-bpu.patch   # CMake option MTMD_BPU, fixed-size resize and the encode hook in tools/mtmd
├── mtmd-bpu.h            # BPU encoder interface used by the patch
├── mtmd-bpu.cpp          # loads libdnn.so at run time, runs the encoder, falls back to the CPU on any failure
├── no_think.jinja        # chat template for single picture questions without a reasoning section
├── ask_image.py          # streams an answer about a picture from a running server
├── ollama_api.py         # Ollama-compatible API in front of llama-server (standard library only)
├── README.md
└── README_cn.md
```

<a id="supported-boards"></a>
## Supported Boards

| Board | C++ entry | Requirements |
| --- | --- | --- |
| RDK X5 | available | RDK OS 3.5.0, hobot-dnn (`/usr/include/dnn`, `libdnn.so`), ION memory 1.6 GB preset for the BPU encoders; files from [model](../../model/README.md) |
| RDK S100 / S100P / S600 | — | the encoders are compiled for the X5 BPU (Bayes-e) only |

<a id="dependencies"></a>
## Dependencies

- Build on the board: GCC 11.2, CMake 3.22.1 and git from the RDK OS 3.5.0 image; hobot-dnn headers in `/usr/include/dnn`; internet access to github.com.
- Run: `libdnn.so` from the board image, loaded at run time; without it the vision encoder runs on the CPU. Python 3.10 for `ask_image.py`, `ollama_api.py` and the encoder choice in `run.sh see` (Pillow optional).
- Cross build on an x86_64 Ubuntu 22.04 server instead: [conversion/build_llama.sh](../../conversion/README.md).

<a id="build"></a>
## Build

```bash
# cwd: samples/llm/qwen3_5-0_8b/runtime/cpp
./build.sh
# expect: build/bin/llama-cli, llama-server, llama-mtmd-cli and llama-bench; about 45 minutes with 6 jobs
```

`build.sh` clones llama.cpp tag `b13171` into `build/llama.cpp`, copies `mtmd-bpu.h`/`mtmd-bpu.cpp` into `tools/mtmd`, applies `llama.cpp-bpu.patch` and configures with `-DMTMD_BPU=ON -DMTMD_BPU_INCLUDE=/usr/include -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` (Cortex-A55: dot product, no i8mm). `JOBS=<n>` sets the parallel jobs (default 6).

Prebuilt instead, the same programs cross-compiled with `conversion/build_llama.sh a55`:

```bash
# cwd: samples/llm/qwen3_5-0_8b/runtime/cpp
PREBUILT=1 ./build.sh
# expect: the SHA-256 of qwen35-x5-runtime.tar.gz is checked, then the four programs are in build/bin
```

<a id="run"></a>
## Run

```bash
# cwd: samples/llm/qwen3_5-0_8b/runtime/cpp
./run.sh chat                                                # chat in the terminal; /exit quits
./run.sh see ../../test_data/eagle.jpg "What is in this picture?"
HOST=0.0.0.0 ./run.sh web                                    # chat window and Ollama API for your network
./ask_image.py ../../test_data/letter.jpg "When is my appointment?"   # needs serve or web running
./run.sh bench                                               # text speed
# expect: see prints "[vision: 576x352 image encoded on the BPU in 0.91 s]" before the answer
```

`run.sh web` prints its addresses, for example `chat window: http://192.168.1.20:8080` and `for Ollama apps: http://192.168.1.20:11434`. The chat window is llama.cpp's built-in page; pictures can be added with its `+` button. In an Ollama app, enter the second address as the server and choose `qwen3.5:0.8b`. Running it again while it runs prints the addresses instead of failing; Ctrl+C or `pkill -f ollama_api.py` stops it together with the model.

<a id="parameters"></a>
## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `chat` | – | interactive chat in the terminal (`llama-cli`) |
| `ask "<question>"` | – | one answer, then exit; `N` sets the token limit (default 512) |
| `see <picture> "<question>"` | question: `描述一下这张图片。` | one picture question; loads only the encoder that fits the picture; `TEMP_` (default 0.2) and `N` (default 256) |
| `serve [port]` | 8080 | OpenAI-compatible server and llama.cpp's chat page; the page's tool descriptions are switched off |
| `web [port]` | 11434 | `serve` on `LLM_PORT` (default 8080) plus `ollama_api.py` on the given port; `ollama` is the same command |
| `bench` | – | `llama-bench` with 4 and 8 threads, pp128 and tg32 |
| `MODEL_DIR` | `../../model` | model files |
| `BIN_DIR` | `./build/bin` | programs from `build.sh` |
| `MODEL` | `$MODEL_DIR/qwen3.5-0.8b-x5-s8.gguf` | language model |
| `VIT` | every `$MODEL_DIR/qwen35_vit_x5_*x*.bin` | BPU encoders, comma-separated |
| `CPU_VISION` | 0 | 1 encodes pictures on the CPU |
| `THREADS` | 8 | CPU threads |
| `CTX` | 4096 | context length in tokens |
| `THINK` | 0 | 1 lets the model reason before answering |
| `HOST` | 127.0.0.1 | address for `serve` and `web`; 0.0.0.0 opens them to the network without a password |

<a id="interface-lifecycle"></a>
## Interface & Resource Lifecycle

- `mtmd_bpu_vit::get()` (in `mtmd-bpu.h`) returns the process-wide encoder, or `nullptr` when `MTMD_BPU_VIT` is unset or initialisation failed. The first call loads `libdnn.so` with `dlopen`, loads every listed `.bin` (`hbDNNInitializeFromFiles`) and allocates input and output tensors; `llama-server` calls it at start-up, so the first picture is not slower. Resources live until the process exits.
- `pick_size(w, h)` returns the compiled size with the closest aspect ratio; llama.cpp stretches the picture to it. `supports(w, h)` tells whether an encoder of that size is loaded.
- `encode(rgb, w, h, n_embd, out)` takes the normalised float picture, runs `hbDNNInfer` and `hbDNNWaitTaskDone`, and writes `n_tokens × n_embd` embeddings in llama.cpp's token order. It returns `false` on any error, and the patch then uses the CPU encoder from `mmproj-F16.gguf`.
- One picture is encoded at a time; `llama-server` runs with one slot (`-np 1`).

<a id="results-interpretation"></a>
## Interpreting Results

- `[vision: <w>x<h> image encoded on the BPU in <s> s]`: the encoder size used and the BPU time. `on the CPU` means the BPU was not used; the line before it says why (for example `bpu: ... failed`).
- `[text: <n> tokens per second]` (`see`) and `[first word after <s> s, then <n> tokens per second]` (`ask_image.py`): generation speed.
- `run.sh` exits with 1 and names the missing step when the programs or the model are missing.
- The server answers OpenAI's `/v1/chat/completions`; `ollama_api.py` answers Ollama's `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps` and `/api/version`, and refuses model management with 501.
