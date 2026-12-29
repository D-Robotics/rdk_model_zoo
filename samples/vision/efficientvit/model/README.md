English | [简体中文](README_cn.md)

# EfficientViT model artifacts

<a id="artifacts"></a>
## Artifacts

Each row identifies one downloadable classifier. The downloader reads file names and URLs from the [X5](../../../../docs/release/x5/models.yaml) and [S-series](../../../../docs/release/s/models.yaml) manifests.

| `--target` | `--variant` | File under `model/` |
| --- | --- | --- |
| `x5` | `m5` | `EfficientViT_m5_224x224_nv12.bin` |
| `x5` | `timm-m5-r224-in1k` | `efficientvit_m5_r224_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-m5-r224-in1k-s-int16-o1-20261103` | `s100/efficientvit_m5_r224_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-m5-r224-in1k-s-int16-o1-20261103` | `s100p/efficientvit_m5_r224_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-m5-r224-in1k-s-int16-o1-20261103` | `s600/efficientvit_m5_r224_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

X5 defaults to `m5`. Select an S-series variant explicitly with `--variant`.

Run the command for your chosen model from the repository root. The shell wrapper takes the target first and the variant second.

```bash
bash samples/vision/efficientvit/model/download.sh x5
python3 samples/vision/efficientvit/model/download.py --target x5 --variant timm-m5-r224-in1k
python3 samples/vision/efficientvit/model/download.py --target s100 --variant timm-m5-r224-in1k-s-int16-o1-20261103
python3 samples/vision/efficientvit/model/download.py --target s100p --variant timm-m5-r224-in1k-s-int16-o1-20261103
python3 samples/vision/efficientvit/model/download.py --target s600 --variant timm-m5-r224-in1k-s-int16-o1-20261103
```

The downloader checks the content length and any published SHA-256 before installing the file. It prints the computed digest and exits with code 0 on success. If an existing file fails verification, move it aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

Use the checked-in one-label-per-line ImageNet class file at run time: `datasets/imagenet/imagenet_classes.names`.

<a id="local-paths"></a>
## Local paths

The [Python runtime](../runtime/python/README.md#usage) looks for X5 files directly under `model/` and S-series files under `model/s100/`, `model/s100p/` or `model/s600/`.

For a custom `--model-path`, copy the full `--asset-id` from `--list-models`. Examples for X5 and S100 follow.

- `x5:efficientvit:EfficientViT_m5_224x224_nv12.bin`
- `s:efficientvit:s100/efficientvit_m5_r224_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## Formats and checksums

- X5 `.bin` files take one packed NV12 buffer. S-series `.hbm` files take separate Y and UV tensors. Both return 1,000 float32 logits.
- The table lists publisher SHA-256 values. `null (unknown)` means the manifest omits the digest.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `m5` | `null (unknown)` |
| `x5` | `timm-m5-r224-in1k` | `68a3eee6456a1a57d35ce49c8c32bc97535314c051e3fb482180df78b6cc8f32` |
| `s100` | `timm-m5-r224-in1k-s-int16-o1-20261103` | `4270b730e93c31ad4efc8c30fa2f74f59c3d21b7aa3f5b792010cce6caffaf54` |
| `s100p` | `timm-m5-r224-in1k-s-int16-o1-20261103` | `588cbf420ff5f9ac6bab0222c53471dec194eccba0a3701ba1be9e4a3dd76e8f` |
| `s600` | `timm-m5-r224-in1k-s-int16-o1-20261103` | `6dfab14188fea9f23c60d59f5a7591a37669b868ea6ea69d1e11f5e09beb6834` |
