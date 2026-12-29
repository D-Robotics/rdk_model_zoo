English | [简体中文](README_cn.md)

# SDDF prebuilt models for RDK X5

<a id="artifacts"></a>
## Artifacts

Each X5 BIN contains one BPU subgraph with mixed INT8 + INT16 precision. Python and C++ use the same files.

| `--target` | `--variant` | BIN | Bytes |
| --- | --- | --- | ---: |
| `x5` | `s` | `sddf-s-sf-glu-bpu.bin` | 15,936,479 |
| `x5` | `m` | `sddf-m-sf-glu-bpu.bin` | 30,878,687 |
| `x5` | `l` | `sddf-l-sf-glu-bpu.bin` | 49,032,159 |

<a id="directory"></a>
## Directory

- [download.sh](download.sh) calls [download.py](download.py) to download or extract the selected BINs.
- [variants.json](variants.json) lists filenames, byte counts and SHA-256 digests.

<a id="preparation"></a>
## Prepare models

From the repository root, download S (default), M, L or all three using the URLs in the [X5 manifest](../../../../docs/release/x5/models.yaml).

```bash
bash samples/vision/sddf/model/download.sh --target x5
bash samples/vision/sddf/model/download.sh --target x5 --variant m
bash samples/vision/sddf/model/download.sh --target x5 --variant l
bash samples/vision/sddf/model/download.sh --target x5 --variant all
```

For offline setup, copy the [v0.3.0 release ZIP](https://github.com/Zh1fen/SDDF-RDKX5/releases/tag/v0.3.0) to the repository root and run the following.

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant all --archive sddf-rdkx5-release.zip
```

<a id="accompanying-files"></a>
## Labels

[classes.json](../test_data/classes.json) maps IDs 0–86 to the embedded OVCOD-D categories. Keep the training order when displaying labels.

<a id="local-paths"></a>
## Local paths

Both runtimes default to `samples/vision/sddf/model/sddf-s-sf-glu-bpu.bin`. If you download to another directory with `--output-dir`, pass the resulting file to the runtime with `--model`.

<a id="formats-checksums"></a>
## BIN checksums

The installer checks the size and SHA-256 of each new BIN. It reuses matching files and stops on a hash mismatch. To keep a different local build, select another `--output-dir`.

| Model | SHA-256 |
| --- | --- |
| SDDF-S | `5317f8c6db68f4b405a0763d4942009991fbccd9601a754f6e7d117cf987dff9` |
| SDDF-M | `fa664008e1620ab0ac8d7c5e5b0bc91402acfefae60891684e2eb88b83be914c` |
| SDDF-L | `f031ae729b9aa69da76e492d181acd6761ed0a0666b223cb4654a54bb0a57477` |
