English | [简体中文](README_cn.md)

# Conversion — Qwen3.5-0.8B on RDK X5

<a id="source-model"></a>
## Source Model

- Framework: PyTorch 2.6.0 (CPU) with transformers 5.2 or later; llama.cpp b13171 for GGUF conversion and quantisation.
- Weights: [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) `model.safetensors-00001-of-00001.safetensors`, downloaded by `setup_server.sh`.
- Correspondence: the text model is the official language model quantised as described below; the BPU files contain the official vision encoder (12 blocks, hidden size 768) and its 2×2 merger, rewritten in `vit_bpu.py` without changing the maths (cosine similarity to Hugging Face 0.9999 in float).

<a id="directory"></a>
## Directory structure

```text
conversion/
├── setup_server.sh     # x86 server setup without root or Docker: cross compiler, hb_mapper, PyTorch, llama.cpp, weights
├── build_llama.sh      # builds llama.cpp: a55 (board programs with the BPU backend), host (quantisation tools)
├── aarch64-x5.cmake    # CMake toolchain for the RDK X5 (Cortex-A55, glibc 2.35)
├── quantize_text.sh    # official weights -> s8 / s8d8 / e4 GGUF
├── fix_imatrix.py      # maps the importance matrix onto llama.cpp's fused tensor names
├── vit_bpu.py          # vision encoder rewritten for the BPU
├── prepare_data.py     # calibration and held-out pictures (COCO val2017 + rendered text pages)
├── export_onnx.py      # ONNX export (opset 11) checked against Hugging Face
├── make_config.py      # hb_mapper configuration: int16 nodes, calibration, optimisation level
├── make_refs.py        # float reference outputs for the held-out pictures
├── quantize_only.sh    # calibrate and quantise without the long compile, for accuracy work
├── build_vit.sh        # one encoder from start to finish
├── README.md
└── README_cn.md
```

<a id="toolchain-targets"></a>
## Toolchain & Targets

| Target | march | OE version | Config |
| --- | --- | --- | --- |
| x5 | bayes-e | `rdkx5-yolo-mapper` 1.0.1 (pip), HBDK 3.49.15 | `make_config.py`, called by `build_vit.sh` |

Server: x86_64 Ubuntu 22.04, no root or Docker needed, about 50 GB of disk; one encoder compile takes about an hour on 32 cores.

```bash
# cwd: samples/llm/qwen3_5-0_8b
W=~/qwen35-x5 ./conversion/setup_server.sh
# expect: ~/qwen35-x5 with cross/, venv-mapper/, venv-torch/, src/llama.cpp (b13171) and models/hf/
./conversion/build_llama.sh host
# expect: ~/qwen35-x5/build/host/bin/llama-quantize
```

<a id="export"></a>
## Export (ONNX)

`vit_bpu.py` rewrites the encoder so that the BPU can quantise it: 16 channels with very large values are kept in a tensor of their own; attention is computed as exp(s − max), split into a small and a large part with separate scales, and multiplied by 1/sum afterwards; lookup-table inputs are narrowed to the range that bends; attention maps stay transposed to save memory traffic.

```bash
# cwd: ~/qwen35-x5
venv-torch/bin/python <sample>/conversion/export_onnx.py --hf models/hf --out bpu/qwen35_vit_x5_448x448.onnx --size 448 448 --image data/images/coco_000000000139.jpg
# expect: "rewrite vs HF: tokens=196 cos min=0.99... mean=0.9999..." and an ONNX with input pixel_values 1x3x448x448 float32 (NCHW, normalised to [-1, 1]) and output 1x1024x14x14
```

<a id="calibration"></a>
## Calibration

- Dataset: 90 photos from COCO val2017 (listed in `prepare_data.py`) and 10 rendered text pages. 20 photos and 2 pages are held out for evaluation; the rest (78 when every photo downloads) are calibration data.
- Published files: 448×448 calibrated on every 5th prepared picture (16 pictures, `STEP=5`); 576×352 and 352×576 on all 78.
- Config: `make_config.py` — int16 inputs and outputs for every node that supports it, calibration type `max`, percentile 1.0, int8 for tensors that only feed a MatMul.

```bash
# cwd: ~/qwen35-x5
venv-torch/bin/python <sample>/conversion/prepare_data.py --dir data --size 448 448
# expect: "calib 78 data/calib_448x448" and "eval 22 data/eval_448x448"
```

<a id="compile"></a>
## Compile

```bash
# cwd: samples/llm/qwen3_5-0_8b
W=~/qwen35-x5 ./conversion/build_vit.sh 448 448 5      # square, 16 calibration pictures
W=~/qwen35-x5 ./conversion/build_vit.sh 352 576        # landscape: qwen35_vit_x5_576x352.bin
W=~/qwen35-x5 ./conversion/build_vit.sh 576 352        # portrait:  qwen35_vit_x5_352x576.bin
# expect: ~/qwen35-x5/bpu/qwen35_vit_x5_<width>x<height>/qwen35_vit_x5_<width>x<height>.bin, about 145 MB each
```

The arguments are height and width; files are named `qwen35_vit_x5_<width>x<height>.bin`. `build_vit.sh` runs the three steps above and `hb_mapper makertbin` with optimisation level O2 (0.91 s on the board; O1 compiles in 5 minutes but runs at 3.5 s).

Text model, s8 (`ssm_out` Q8_0, every other quantised tensor Q4_0):

```bash
# cwd: samples/llm/qwen3_5-0_8b
GATE=q4_0 W=~/qwen35-x5 ./conversion/quantize_text.sh s8 ~/qwen35-x5/models/gguf/qwen3.5-0.8b-x5-s8.gguf
# expect: SHA-256 3fbfbeeffccd616be9038d2eb4a66817246caecf45536977537b8b17b6d2f1bd, identical to the published file
```

Without `GATE=q4_0` the gates of the linear attention layers stay Q8_0 (0.3 MB larger). `s8d8` keeps `ffn_down` at Q8_0 too and `e4` puts everything at Q4_0.

Board programs, cross-compiled (the prebuilt package used by `PREBUILT=1 ./runtime/cpp/build.sh`):

```bash
# cwd: samples/llm/qwen3_5-0_8b; first copy /usr/include/dnn from the board to ~/qwen35-x5/dnn_include/dnn
W=~/qwen35-x5 ./conversion/build_llama.sh a55
# expect: ~/qwen35-x5/build/a55/bin/llama-server and the other programs, aarch64
```

<a id="validation"></a>
## Run the Converted Model

- Similarity to the float encoder before going to the board: `make_refs.py` and `eval_quant.py`, see [evaluator](../evaluator/README.md). Expected mean cosine similarity: about 0.94 for 448×448 and 0.95 for the other two sizes.
- On the board: copy the `.bin` files into `model/` and run `./runtime/cpp/run.sh see test_data/eagle.jpg "What is in this picture?"`. Expected: `[vision: 576x352 image encoded on the BPU in 0.91 s]` and a correct description. A wrong layout is reported as `bpu: ... uses NHWC tensors` and the CPU encoder is used instead.

<a id="artifacts"></a>
## Artifacts

| Artifact | Target | Lands at |
| --- | --- | --- |
| `qwen3.5-0.8b-x5-s8.gguf` | x5 | `~/qwen35-x5/models/gguf/` |
| `qwen35_vit_x5_448x448.bin` | x5 | `~/qwen35-x5/bpu/qwen35_vit_x5_448x448/` |
| `qwen35_vit_x5_576x352.bin` | x5 | `~/qwen35-x5/bpu/qwen35_vit_x5_576x352/` |
| `qwen35_vit_x5_352x576.bin` | x5 | `~/qwen35-x5/bpu/qwen35_vit_x5_352x576/` |

`mmproj-F16.gguf` is not converted here; it is the unchanged file from [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF). Copy the files into `samples/llm/qwen3_5-0_8b/model/` to use them.

<a id="known-gaps"></a>
## Additional Preparation

- `setup_server.sh` needs [uv](https://docs.astral.sh/uv/) on the server.
- `build_llama.sh a55` needs the hobot-dnn headers of the board: `scp -r root@<board>:/usr/include/dnn ~/qwen35-x5/dnn_include/`.
- `quantize_text.sh` downloads the importance matrix from [unsloth/Qwen3.5-0.8B-GGUF](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) and converts its old tensor names with `fix_imatrix.py`.
- `prepare_data.py` downloads the COCO photos from `images.cocodataset.org`; photos that fail to download are skipped, which changes the calibration set.
- The 16 outlier channels in `vit_bpu.py` (`OUTLIERS`) were measured on this model; a fine-tuned model needs them measured again.
