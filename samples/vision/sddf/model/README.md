English | [简体中文](README_cn.md)

# SDDF prebuilt models

<a id="artifacts"></a>
## Artifacts

SDDF-S, M and L each use one INT8 + INT16 mixed-precision BIN with a single BPU subgraph. The default is S.

The downloader uses HTTP byte ranges to read only the selected models from the [v0.3.0 archive](https://github.com/Zh1fen/SDDF-RDKX5/releases/tag/v0.3.0). It verifies the SHA-256 of each extracted BIN.

<a id="directory"></a>
## Directory

`download.sh` launches `download.py`. [variants.json](variants.json) lists the three filenames, byte counts and SHA-256 digests.

<a id="preparation"></a>
## Prepare models

From the repository root, use the first command online or the second with a local ZIP. Use `--variant all` online to fetch all three sizes.

```bash
bash samples/vision/sddf/model/download.sh --target x5
bash samples/vision/sddf/model/download.sh --target x5 --variant all --archive sddf-rdkx5-release.zip
```

<a id="accompanying-files"></a>
## Labels

[classes.json](../test_data/classes.json) maps the fixed text bank to 87 class names in training order.

<a id="local-paths"></a>
## Local paths

The default is `samples/vision/sddf/model/sddf-s-sf-glu-bpu.bin`. Use `--output-dir` for another location and pass its BIN via `--model`.

<a id="formats-checksums"></a>
## Integrity

The [X5 manifest](../../../../docs/release/x5/models.yaml) pins the archive digest. Each extracted BIN is checked separately. A mismatched local file stops installation.
