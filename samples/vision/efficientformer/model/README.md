English | [简体中文](README_cn.md)

# EfficientFormer model artifacts

<a id="artifacts"></a>
## Artifacts

Each row identifies one downloadable classifier. The downloader reads file names and URLs from the [X5](../../../../docs/release/x5/models.yaml) and [S-series](../../../../docs/release/s/models.yaml) manifests.

| `--target` | `--variant` | File under `model/` |
| --- | --- | --- |
| `x5` | `l1` | `EfficientFormer_l1_224x224_nv12.bin` |
| `x5` | `l3` | `EfficientFormer_l3_224x224_nv12.bin` |
| `x5` | `timm-l1-snap-dist-in1k` | `efficientformer_l1_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-l3-snap-dist-in1k` | `efficientformer_l3_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformer_l1_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformer_l3_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformer_l1_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformer_l3_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformer_l1_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformer_l3_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

<a id="directory"></a>
## Directory structure

```text
model/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── __init__.py  # Python script
├── download.py  # Prepare model files
└── download.sh  # Model preparation command
```

<a id="preparation"></a>
## Preparation

X5 defaults to `l3`. Select an S-series variant explicitly with `--variant`.

Run the command for your chosen model from the repository root. The shell wrapper takes the target first and the variant second.

```bash
bash samples/vision/efficientformer/model/download.sh x5 l1
bash samples/vision/efficientformer/model/download.sh x5 l3
python3 samples/vision/efficientformer/model/download.py --target x5 --variant timm-l1-snap-dist-in1k
python3 samples/vision/efficientformer/model/download.py --target s100 --variant timm-l1-snap-dist-in1k-s-int16-o1-20261103
python3 samples/vision/efficientformer/model/download.py --target s100p --variant timm-l1-snap-dist-in1k-s-int16-o1-20261103
python3 samples/vision/efficientformer/model/download.py --target s600 --variant timm-l3-snap-dist-in1k-s-int16-o1-20261103
```

The downloader checks the content length and any published SHA-256 before installing the file. It prints the computed digest and exits with code 0 on success. If an existing file fails verification, move it aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

Use the checked-in one-label-per-line ImageNet class file at run time: `datasets/imagenet/imagenet_classes.names`.

<a id="local-paths"></a>
## Local paths

The [Python runtime](../runtime/python/README.md#usage) looks for X5 files directly under `model/` and S-series files under `model/s100/`, `model/s100p/` or `model/s600/`.

For a custom `--model-path`, copy the full `--asset-id` from `--list-models`. Examples for X5 and S100 follow.

- `x5:efficientformer:EfficientFormer_l3_224x224_nv12.bin`
- `s:efficientformer:s100/efficientformer_l1_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## Formats and checksums

- X5 `.bin` files take one packed NV12 buffer. S-series `.hbm` files take separate Y and UV tensors. Both return 1,000 float32 logits.
- The table lists publisher SHA-256 values. `null (unknown)` means the manifest omits the digest.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `l1` | `null (unknown)` |
| `x5` | `l3` | `null (unknown)` |
| `x5` | `timm-l1-snap-dist-in1k` | `eff4f89b4c1006bbbe0ff729a83028674f6638aa1560e0a1068eb1a98a991b46` |
| `x5` | `timm-l3-snap-dist-in1k` | `25c1c077228e4ff5e734b3f55dc11daa5e80930b9d5e0d00030f5a1233ef6268` |
| `s100` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `0abb44ad5bc75ee18dd8549ce51b8cf6b452bd1026f888903088150feb0f4db7` |
| `s100` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `0c573fa3c77c95ea9d56268eee559cb7739808b2362f0ba3d33bb568a3c86b62` |
| `s100p` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `6f921ccd1495e9ad7eef8e3f76cb46197805475ff22047ccf54c432f7a0d6134` |
| `s100p` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `bfff73dc4d7361e354fcd2aeaf4b735126cf68336860519f4076e81449635913` |
| `s600` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103` | `967e2c16b4d41084ff8484a939c7bf27d713a741b125c3bccf11c5b9310eaaf3` |
| `s600` | `timm-l3-snap-dist-in1k-s-int16-o1-20261103` | `215cefaf8b1ee52bb6ee1d2c9ae148ea2bdaa2005335c00ef57f95017ee8bf4a` |
