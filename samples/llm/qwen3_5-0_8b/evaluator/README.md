English | [简体中文](README_cn.md)

# Evaluation — Qwen3.5-0.8B on RDK X5

<a id="dataset"></a>
## Dataset

| Check | Data | Source |
| --- | --- | --- |
| Perplexity, English | first 400,000 bytes of WikiText-2 raw test | `wikitext-2-raw-v1.zip` from [ggml-org/ci](https://huggingface.co/datasets/ggml-org/ci), downloaded by `perplexity.sh` |
| Perplexity, Chinese | three pages of the RDK documentation | `github.com/D-Robotics/rdk_doc`, downloaded by `perplexity.sh` |
| BPU encoder accuracy | 20 COCO val2017 photos and 2 text pages held out from calibration | `conversion/prepare_data.py` |

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── perplexity.sh   # perplexity of one or more GGUF files on English and Chinese text
├── eval_quant.py   # BPU-quantised encoder vs float encoder: cosine similarity per picture
├── eval_e2e.py     # how much visual information the quantised encoder loses, measured through the float language model
├── README.md
└── README_cn.md
```

<a id="environment"></a>
## Environment

- `perplexity.sh`: the x86 server prepared by `conversion/setup_server.sh` and `conversion/build_llama.sh host` (uses `build/host/bin/llama-perplexity`), or any machine with llama.cpp b13171.
- `eval_quant.py`: the same server, `venv-mapper` (hb_mapper's `HB_ONNXRuntime` runs the quantised model in simulation).
- `eval_e2e.py`: the same server, `venv-torch` with transformers 5.2 or later; about 4 GB of memory.
- Board speed: RDK X5 with the files from [model](../model/README.md) and `runtime/cpp/run.sh bench`.

<a id="command"></a>
## Command

```bash
# cwd: samples/llm/qwen3_5-0_8b
W=~/qwen35-x5 THREADS=48 ./evaluator/perplexity.sh ~/qwen35-x5/models/gguf/qwen3.5-0.8b-x5-s8.gguf
# expect: "qwen3.5-0.8b-x5-s8.gguf wiki Final estimate: PPL = 19.8136 +/- 0.43254" and "... zh Final estimate: PPL = 6.9875 +/- 0.13697"

# cwd: ~/qwen35-x5
venv-torch/bin/python <sample>/conversion/make_refs.py models/hf data/eval_448x448 448 448
venv-mapper/bin/python <sample>/evaluator/eval_quant.py --model bpu/qwen35_vit_x5_448x448/qwen35_vit_x5_448x448_quantized_model.onnx --eval data/eval_448x448 --n 8 --save bpu/emb/448
# expect: one line per picture, then "AVG cos mean=0.94..."
venv-torch/bin/python <sample>/evaluator/eval_e2e.py --hf models/hf --eval data/eval_448x448 --emb bpu/emb/448
# expect: the float and BPU captions of each picture, then "LOST 448: 10.0% of visual information over 8 images"

# cwd: samples/llm/qwen3_5-0_8b (on the board)
./runtime/cpp/run.sh bench
# expect: tg32 about 14.9 tokens/s with 8 threads
```

`perplexity.sh` accepts several GGUF files and runs `llama-perplexity -c 1024 --chunks 40 -ngl 0` on each.

<a id="metrics"></a>
## Metrics

- Perplexity: how surprised the language model is by real text; lower is better. 40 windows of 1,024 tokens per language.
- Cosine similarity: per image token, between the BPU encoder output and the float encoder output; reported as the mean and minimum over all tokens of a picture, then averaged over pictures.
- Visual information lost: for each picture the float model writes a caption. Its loss is measured with the float picture features (`base`), with the BPU features, and with blank features (`no-image`). Lost = (BPU − base) / (no-image − base): 0 % means the BPU features are as good as the float ones, 100 % means they are no better than no picture.

<a id="outputs"></a>
## Outputs

- `perplexity.sh` prints one `Final estimate` line per file and language and keeps the full logs in `$W/data/ppl/`.
- `eval_quant.py` prints one line per picture and an `AVG` line; with `--save` it writes each picture's BPU features as `.npy` for `eval_e2e.py`.
- `eval_e2e.py` prints the captions and a `LOST` line per feature directory.

<a id="reference-results"></a>
## Reference Results

| Check | Value | Measured |
| --- | --- | --- |
| Perplexity, this sample (`s8`), WikiText-2 / Chinese | 19.81 / 6.99 | 2026-12-15, x86 server, 48 threads |
| Perplexity, public Q4_0 | 19.15 / 6.90 | same |
| Perplexity, bf16 | 17.24 / 6.40 | same |
| BPU vs float, mean cosine, 448×448 / 576×352 / 352×576 | 0.940 / 0.953 / 0.951 | hb_mapper simulation, held-out pictures |
| Visual information lost, 448×448 | 10.0 % over 8 pictures | float language model, transformers |
| Text generation on RDK X5, tg32 | 14.9 tokens/s (public Q4_0: 12.4) | 2026-12-14, X5M 8 GB, 8 threads |
| Picture encoding on RDK X5, 448×448 | 0.91 s BPU (CPU: 16.9 s) | same |

The `s8` file has a slightly higher perplexity than the public Q4_0 file and generates text 20 % faster on the A55.

<a id="boundaries"></a>
## Boundaries

- Perplexity uses short excerpts (40 windows per language); compare files with the same script, not with numbers measured elsewhere.
- The encoder checks run on the server in hb_mapper's simulation of the quantised model; the board gives the same results within rounding.
- These checks measure closeness to the original model, not answer quality on a benchmark.
