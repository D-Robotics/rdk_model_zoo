English | [简体中文](README_cn.md)

# YOLO26 ReID · Artifacts

<a id="artifacts"></a>
## Published artifacts

The downloader checks the byte count and SHA-256 of each model from public OSS.

| Target | march | Variant | Acquisition | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | bayese · .bin |
| s100 | nash-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashp · .hbm |

Run `bash download.sh --list-models` for all 40 candidate paths, or pass `--target x5` to list one board's 10 paths. The 10 variants are the five MSMT17-trained `yolo26{n,s,m,l,x}-reid` models and the five Market-1501 fine-tuned `yolo26{n,s,m,l,x}-reid-market` models.

<a id="directory"></a>
## Directory structure

`artifacts.py` defines the target/variant artifact catalog and filenames. `download.py` downloads and verifies models. `download.sh` and `download_model.sh` forward the same options.

<a id="preparation"></a>
## Explicit preparation

Run from this directory. The first two commands only display metadata. The last downloads the model or verifies an existing copy, preserving it on mismatch.

```bash
bash download.sh --list-models
bash download_model.sh --target x5 --variant n --dry-run
bash download_model.sh --target x5 --variant n
```

For a Market-1501 variant use `--variant n-market`, which resolves to the matching file name such as `yolo26n-reid-market.bpu_bayese_448x448_nv12.bin`. For S100, S100P or S600 replace `--target x5` with `s100`, `s100p` or `s600`.

<a id="accompanying-files"></a>
## Accompanying files

No label file is required. Each model outputs one 512-dimensional embedding; identity matching and retrieval use the Market-1501 protocol in the evaluator guide. No detection threshold or NMS configuration file is used.

<a id="local-paths"></a>
## Paths and external copies

`model/<target>/yolo26{n,s,m,l,x}-reid.bpu_{bayese,nashe,nashm,nashp}_448x448_nv12.{bin,hbm}`

`model/<target>/yolo26{n,s,m,l,x}-reid-market.bpu_{bayese,nashe,nashm,nashp}_448x448_nv12.{bin,hbm}`

The suffix must match the target: `bayese`/`.bin` for X5, `nashe`/`.hbm` for S100, `nashm`/`.hbm` for S100P and `nashp`/`.hbm` for S600. Override with `--model-path` for a local file.

<a id="formats-checksums"></a>
## Formats and checksums

The downloader checks the byte count and SHA-256 of each model from public OSS. Compare the digest below with the value shown by `--dry-run`.

```bash
sha256sum x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
```

X5 artifacts use `.bin`; S100, S100P and S600 artifacts use `.hbm`. Record the conversion manifest and toolchain versions next to each local copy.
