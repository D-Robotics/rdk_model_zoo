English | [简体中文](README_cn.md)

# Model Artifacts — Qwen3.5-0.8B on RDK X5

<a id="artifacts"></a>
## Artifacts

| Artifact | Format | Target(s) | Stage(s) | Source |
| --- | --- | --- | --- | --- |
| `qwen3.5-0.8b-x5-s8.gguf` | GGUF | x5 | language model (CPU) | download |
| `mmproj-F16.gguf` | GGUF | x5 | vision encoder on the CPU, fallback | download |
| `qwen35_vit_x5_448x448.bin` | BPU (.bin) | x5 | vision encoder (BPU), square pictures | download |
| `qwen35_vit_x5_576x352.bin` | BPU (.bin) | x5 | vision encoder (BPU), landscape pictures | download |
| `qwen35_vit_x5_352x576.bin` | BPU (.bin) | x5 | vision encoder (BPU), portrait pictures | download |

All files come from [ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF](https://huggingface.co/ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF). [conversion](../conversion/README.md) rebuilds them from the official weights.

<a id="directory"></a>
## Directory structure

```text
model/
├── download_model.sh   # downloads the files above and checks their SHA-256
├── README.md
└── README_cn.md
```

<a id="preparation"></a>
## Preparation

```bash
# cwd: samples/llm/qwen3_5-0_8b
./model/download_model.sh          # all five files, 1.2 GB
./model/download_model.sh text     # text model only, 466 MB
# expect: "downloaded and verified <file>" per file, or "verified <file>" when it is already there
```

- Each file is checked against the SHA-256 below. A file that does not match is deleted and fetched again from `https://hf-mirror.com`; if that also fails the script stops with an error.
- Interrupted downloads resume.
- `MODEL_DIR=<dir>` stores the files elsewhere; `HF_ENDPOINT=<url>` uses another Hugging Face mirror first.

<a id="accompanying-files"></a>
## Accompanying Files

| File | Role | Required |
| --- | --- | --- |
| `runtime/cpp/no_think.jinja` | Chat template for `run.sh see` that answers without a reasoning section | yes, for `see` |

The tokenizer and chat template of the language model are inside the GGUF file.

<a id="local-paths"></a>
## Local Paths

- Files: `samples/llm/qwen3_5-0_8b/model/`
- `runtime/cpp/run.sh` reads this directory by default (`MODEL_DIR`, default `../../model` relative to `run.sh`) and loads every `qwen35_vit_x5_*x*.bin` it finds there.

<a id="formats-checksums"></a>
## Formats & Checksums

| Artifact | Format | SHA-256 | Source of value |
| --- | --- | --- | --- |
| `qwen3.5-0.8b-x5-s8.gguf` | GGUF | `3fbfbeeffccd616be9038d2eb4a66817246caecf45536977537b8b17b6d2f1bd` | Hugging Face release |
| `mmproj-F16.gguf` | GGUF | `56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453` | Hugging Face release |
| `qwen35_vit_x5_448x448.bin` | BPU (.bin) | `c345535cc71e8bb93caca0a3177a726e51407cb8a7ad112daa59bece6ccbe850` | Hugging Face release |
| `qwen35_vit_x5_576x352.bin` | BPU (.bin) | `7a9decb68deb37d0220b8046b542e017694c47030a4b06b52f534721a6ae6fc6` | Hugging Face release |
| `qwen35_vit_x5_352x576.bin` | BPU (.bin) | `c9e72dc756c3ebc9f380209444074e4b53cf0e4621273642de206c28f8a3aa68` | Hugging Face release |
