English | [简体中文](README_cn.md)

# YOLO26 SemSeg · Artifacts

<a id="artifacts"></a>
## Manual artifacts

Delivery is manual. No public URL or verified digest is available. `sha256: null (unknown)`

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | manual | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | manual | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | manual | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | manual | nashp · .hbm |

The release manifests register only the manual entry point. The published asset lists are empty. Run `bash download.sh --list-models` for all 20 candidate paths.

<a id="directory"></a>
## Directory structure

download.py checks paths. download.sh and download_model.sh forward the same options.

<a id="preparation"></a>
## Explicit preparation

Run from this directory. Copy a matching compiled file from /data. The final command checks presence only.

```bash
bash download.sh --list-models
bash download_model.sh --target x5 --variant n --dry-run
mkdir -p x5
cp /data/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin x5/
bash download_model.sh --target x5 --variant n
```

<a id="accompanying-files"></a>
## Accompanying files

No label file is required. IDs follow the exported class order.

<a id="local-paths"></a>
## Paths and external copies

`model/<target>/yolo26{n,s,m,l,x}-sem-ade20k.bpu_{bayese,nashe,nashm,nashp}_640x640_nv12.{bin,hbm}`

Override with --model-path for a local file.

<a id="formats-checksums"></a>
## Formats and checksums

Delivery is manual. No public URL or verified digest is available. `sha256: null (unknown)` Compare the local digest with your conversion record before running.

```bash
sha256sum x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
```
