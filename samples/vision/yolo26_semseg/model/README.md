English | [简体中文](README_cn.md)

# YOLO26 SemSeg · Artifacts

<a id="artifacts"></a>
## Manual artifacts

Place compiled artifacts under `model/<target>/` (obtain precompiled binaries from Model Zoo Web or build locally via [conversion](../conversion/README.md)); this sample's release manifest registers local path verification only (`sha256: null (unknown)`).

| Target | march | Variant | Runtime | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | Python / C++ | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | Python / C++ | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | Python / C++ | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | Python / C++ | nashp · .hbm |

The release manifests register only the manual entry point. The published asset lists are empty. Run `bash download.sh --list-models` for all 20 candidate paths.

<a id="directory"></a>
## Directory structure

download.py checks paths. download.sh and download_model.sh forward the same options.

<a id="preparation"></a>
## Explicit preparation

Run from this directory after placing the compiled artifact in `$ARTIFACT_DIR`. The final command checks presence only.

```bash
bash download.sh --list-models
bash download_model.sh --target x5 --variant n --dry-run
mkdir -p x5
cp "$ARTIFACT_DIR/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin" x5/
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

This sample's local verification script checks file presence only (`sha256: null (unknown)`). Compare the local digest with your conversion record or Model Zoo Web checksum before running.

```bash
sha256sum x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
```
