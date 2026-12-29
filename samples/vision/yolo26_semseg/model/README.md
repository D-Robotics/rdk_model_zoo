English | [简体中文](README_cn.md)

# YOLO26 SemSeg · Artifacts

<a id="artifacts"></a>
## Published artifacts

The downloader fetches each model from public OSS and checks its byte count and SHA-256.

| Target | march | Variant | Acquisition | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | download | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | download | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | download | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | download | nashp · .hbm |

Run `bash download.sh --list-models` for all 20 published URLs, SHA-256 digests and target paths, or pass `--target x5` to filter one board.

<a id="directory"></a>
## Directory structure

```text
model/
├── artifacts.py            # Read release URLs, sizes and SHA-256 digests
├── download.py             # Download and verify the selected model
├── download.sh             # Run the downloader
├── download_model.sh       # Accept the same options as download.sh
└── <target>/               # Board-specific files created by the downloader
```

The downloader uses PyYAML to read the manifests in `docs/release/{x5,s}/models.yaml`.

<a id="preparation"></a>
## Download a model

Run from this directory. The first two commands display metadata without downloading. The last downloads the model or verifies an existing copy, preserving it on mismatch.

```bash
bash download.sh --list-models
bash download_model.sh --target x5 --variant n --dry-run
bash download_model.sh --target x5 --variant n
```

<a id="accompanying-files"></a>
## Accompanying files

No label file is required. IDs follow the exported class order.

<a id="local-paths"></a>
## Paths and external copies

`model/<target>/yolo26{n,s,m,l,x}-sem-ade20k.bpu_{bayese,nashe,nashm,nashp}_640x640_nv12.{bin,hbm}`

Pass `--model-path` to select a local model file.

<a id="formats-checksums"></a>
## Formats and checksums

The downloader verifies both byte count and SHA-256 against the published OSS release. Compare the digest below with `--dry-run`.

```bash
sha256sum x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
```
