English | [简体中文](README_cn.md)

# HGNetV2 model artifacts

<a id="artifacts"></a>
## Model files

Each classification run needs one model. Download the file matching the target and variant from the [X5](../../../../docs/release/x5/models.yaml) or [S-series](../../../../docs/release/s/models.yaml) release manifest.

| `--target` | `--variant` | Path under `model/` |
| --- | --- | --- |
| `x5` | `b0` | `hgnetv2_b0_224x224_nv12.bin` |
| `x5` | `b1` | `hgnetv2_b1_224x224_nv12.bin` |
| `x5` | `b2` | `hgnetv2_b2_224x224_nv12.bin` |
| `x5` | `b3` | `hgnetv2_b3_224x224_nv12.bin` |
| `x5` | `b4` | `hgnetv2_b4_224x224_nv12.bin` |
| `x5` | `timm-b0-ssld-stage2-ft-in1k` | `hgnetv2_b0_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b1-ssld-stage2-ft-in1k` | `hgnetv2_b1_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b2-ssld-stage2-ft-in1k` | `hgnetv2_b2_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b3-ssld-stage2-ft-in1k` | `hgnetv2_b3_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b4-ssld-stage2-ft-in1k` | `hgnetv2_b4_ssld_stage2_ft_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b0_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b1_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b2_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b3_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100/hgnetv2_b4_ssld_stage2_ft_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b0_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b1_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b2_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b3_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s100p/hgnetv2_b4_ssld_stage2_ft_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b0_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b1_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b2_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b3_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `s600/hgnetv2_b4_ssld_stage2_ft_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

### X5 file sizes

The X5 release model table (`rdk_x5 @ e3f9fa3fb5a795b2531bdb84fa60d03768af5956`)
lists these approximate BIN sizes in MB. To check the exact size, inspect the downloaded file.

| Variant | File Name | Size |
| --- | --- | --- |
| HGNetV2 b0 | `hgnetv2_b0_224x224_nv12.bin` | ~5.9 MB |
| HGNetV2 b1 | `hgnetv2_b1_224x224_nv12.bin` | ~6.2 MB |
| HGNetV2 b2 | `hgnetv2_b2_224x224_nv12.bin` | ~11 MB |
| HGNetV2 b3 | `hgnetv2_b3_224x224_nv12.bin` | ~16 MB |
| HGNetV2 b4 | `hgnetv2_b4_224x224_nv12.bin` | ~19 MB |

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

Run from the repository root. Choose one download command for the model you need. The X5 default is `b0`.

```bash
bash samples/vision/hgnetv2/model/download.sh x5 b0
python3 samples/vision/hgnetv2/model/download.py --target x5 --variant timm-b0-ssld-stage2-ft-in1k
python3 samples/vision/hgnetv2/model/download.py --target s100 --variant timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103
```

The downloader writes a temporary file and checks the HTTP content length and publisher SHA-256 when available. It preserves existing files and prints the path and observed digest on success.

If the board is offline, download on a host and copy the file to the relative path above. On a checksum error, check the variant and move the mismatched file aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

The CLI uses [`sandbar.JPEG`](../test_data/sandbar.JPEG) as the default input. Each line of [`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) names one ImageNet class in index order.

<a id="local-paths"></a>
## Local paths

X5 files go directly in `samples/vision/hgnetv2/model/`. S-series files go in its `s100/`, `s100p/` or `s600/` subdirectory. Check the resolved path from the repository root without loading the board SDK.

```bash
python3 samples/vision/hgnetv2/runtime/python/main.py --target x5 --variant timm-b0-ssld-stage2-ft-in1k --dry-run
python3 samples/vision/hgnetv2/runtime/python/main.py --target s100 --variant timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103 --dry-run
```

For a custom `--model-path`, use the exact `--asset-id` from [`--list-models`](../runtime/python/README.md#usage), for example `x5:hgnetv2:hgnetv2_b0_224x224_nv12.bin`.

<a id="formats-checksums"></a>
## Formats and checksums

X5 `.bin` files take packed NV12. S-series `.hbm` files take separate Y and UV planes. Both use 224×224 input and return 1,000 float32 logits.

The X5 manifest lists `sha256: null (unknown)` for `b0`, `b1`, `b2`, `b3`, `b4`. For the `timm-` variants, compare the downloaded file with the publisher digests below.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-b0-ssld-stage2-ft-in1k` | `954668728414f5190755572dd843718c5ec292cb22ff134d67b27fbb98e1cf0b` |
| `x5` | `timm-b1-ssld-stage2-ft-in1k` | `9ab984ea54bbb9d1094791c7bd806c7d658f60d321a32dff5945f1fb1297608a` |
| `x5` | `timm-b2-ssld-stage2-ft-in1k` | `9d16c0d3686c79bdf9031b1ccdde120e37bfb6df6c82e6c6f82a20bdb0f0e9f0` |
| `x5` | `timm-b3-ssld-stage2-ft-in1k` | `30ffaf3fdd73a46f17f4050225d4867e3b730f2902c43dd23f2f3e2037698050` |
| `x5` | `timm-b4-ssld-stage2-ft-in1k` | `c3aef8c8372e6702b29e9c3df4f312bb37d2ab0902c8a59107d06dc1b3675f2c` |
| `s100` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `75713a1ccf28aa432049c4de2e867b8e8eed2a039beedb116f62e5f758b49e35` |
| `s100` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `46069db0d7fff2e464b0ed25914f83823e3770c79da7851cee9f858f242a1f53` |
| `s100` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `142352d3dec60aed263dedb4b92370fe3b97f91a00ad7a6c28dc14c09f6b6624` |
| `s100` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `9138dcb92f088e1c4e7cbc546c53b4fb40c545cd8380e74ad395053f43f56ef8` |
| `s100` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `9a656a39364eabdf1f89805388432e29d51a5978da9d697dd33f7f875d135951` |
| `s100p` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `55de0a6adfdb85cbe286044a182a05411ca4af1de14bb25029426e6abec2120b` |
| `s100p` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `5a4829cf15d6dc97ae78701c14981985afcae4658e8bf73e86eadae711d097ef` |
| `s100p` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `232a4d666887b593603eed2aadcb5693cfaa8269514c71b6efe08717f2852d40` |
| `s100p` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `eb45edc1bce5bdbddbe89a7ad87384a3607acf6f5093ee295746b6fda8221bf6` |
| `s100p` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `ba0c5c5a9d98bb802ae27586d79586a92e638594c8f1bdc85d06451e4c32444d` |
| `s600` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `aa472c3a841ab29bd47031b440a2c002aaaadaad90ce157f41ca87b64540fac7` |
| `s600` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `99ca0abcc0d74740f46cbcd406e8e4dea4ac3ef359c9e2c3e965ef502a701cbb` |
| `s600` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `f4b6816886232874d339aa77d8f3eb42be08d39d1416154369fc7b79759a4387` |
| `s600` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `841b442edd64d5b74f048777a332af9f304207c91e63d9b6043397e2ec9497c5` |
| `s600` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | `494860359dbeaeba99bf0f2830a5afa2972ac73c08ad5acc757614e696433ba7` |
