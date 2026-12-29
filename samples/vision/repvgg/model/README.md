English | [简体中文](README_cn.md)

# RepVGG model artifacts

<a id="artifacts"></a>
## Model files

Each classification run needs one model. Download the file matching the target and variant from the [X5](../../../../docs/release/x5/models.yaml) or [S-series](../../../../docs/release/s/models.yaml) release manifest.

| `--target` | `--variant` | Path under `model/` |
| --- | --- | --- |
| `x5` | `a0` | `RepVGG_A0_224x224_nv12.bin` |
| `x5` | `a1` | `RepVGG_A1_224x224_nv12.bin` |
| `x5` | `a2` | `RepVGG_A2_224x224_nv12.bin` |
| `x5` | `b0` | `RepVGG_B0_224x224_nv12.bin` |
| `x5` | `b1g2` | `RepVGG_B1g2_224x224_nv12.bin` |
| `x5` | `b1g4` | `RepVGG_B1g4_224x224_nv12.bin` |
| `x5` | `timm-a0-rvgg-in1k` | `repvgg_a0_rvgg_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-a1-rvgg-in1k` | `repvgg_a1_rvgg_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-a2-rvgg-in1k` | `repvgg_a2_rvgg_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b0-rvgg-in1k` | `repvgg_b0_rvgg_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b1g4-rvgg-in1k` | `repvgg_b1g4_rvgg_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_a0_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_a1_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_a2_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_b0_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `s100/repvgg_b1g4_rvgg_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_a0_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_a1_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_a2_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_b0_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `s100p/repvgg_b1g4_rvgg_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_a0_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_a1_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_a2_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_b0_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `s600/repvgg_b1g4_rvgg_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

Run from the repository root. Choose one download command for the model you need. The X5 default is `a0`.

```bash
bash samples/vision/repvgg/model/download.sh x5 a0
python3 samples/vision/repvgg/model/download.py --target x5 --variant timm-a0-rvgg-in1k
python3 samples/vision/repvgg/model/download.py --target s100 --variant timm-a0-rvgg-in1k-s-int16-o1-20261103
```

The downloader writes a temporary file and checks the HTTP content length and publisher SHA-256 when available. It preserves existing files and prints the path and observed digest on success.

If the board is offline, download on a host and copy the file to the relative path above. On a checksum error, check the variant and move the mismatched file aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

The CLI uses [`gooze.JPEG`](../test_data/gooze.JPEG) as the default input. Each line of [`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) names one ImageNet class in index order.

<a id="local-paths"></a>
## Local paths

X5 files go directly in `samples/vision/repvgg/model/`. S-series files go in its `s100/`, `s100p/` or `s600/` subdirectory. Check the resolved path from the repository root without loading the board SDK.

```bash
python3 samples/vision/repvgg/runtime/python/main.py --target x5 --variant timm-a0-rvgg-in1k --dry-run
python3 samples/vision/repvgg/runtime/python/main.py --target s100 --variant timm-a0-rvgg-in1k-s-int16-o1-20261103 --dry-run
```

For a custom `--model-path`, use the exact `--asset-id` from [`--list-models`](../runtime/python/README.md#usage), for example `x5:repvgg:RepVGG_A0_224x224_nv12.bin`.

<a id="formats-checksums"></a>
## Formats and checksums

X5 `.bin` files take packed NV12. S-series `.hbm` files take separate Y and UV planes. Both use 224×224 input and return 1,000 float32 logits.

The X5 manifest lists `sha256: null (unknown)` for `a0`, `a1`, `a2`, `b0`, `b1g2`, `b1g4`. For the `timm-` variants, compare the downloaded file with the publisher digests below.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-a0-rvgg-in1k` | `3f3111c92486c05616a2b394dfeca1eb2f700e7f132267c1ef61a86961e8ba8e` |
| `x5` | `timm-a1-rvgg-in1k` | `d41ee89774b405f99ab7eaee6ffb8f1652c27c5c09da6256ca10fe6b7c81e9d8` |
| `x5` | `timm-a2-rvgg-in1k` | `bc5995b374a5d1ba5ebbde6cddf63f37be69c2334ba29a8a28fe3733a1058fa5` |
| `x5` | `timm-b0-rvgg-in1k` | `dff1ebcb268f9a9293340b0919f0347dd368cd8a5973c0025c06dc509435c577` |
| `x5` | `timm-b1g4-rvgg-in1k` | `fecec65d7a920c1842e92e547f3628a6607c5d0467d5b57c562acdd0092c1f99` |
| `s100` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `dc6e53bdb9a5c05adc31093e4e4aea5a51a506fcf50da9d757827e89e1e371f3` |
| `s100` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `2df40e3a8d28babb207ec73cbafc4c1e0c37117bbdd3f59376764201a03d9be9` |
| `s100` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `859001bfe57e631d713a22bc28189dc3809b7201bee88974e051659030020f3c` |
| `s100` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `58f46632c845559fd6cc547bb2144ad50c9a948bb2fe736b0197d75477a26988` |
| `s100` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `1a7ec10170aec3f9ce765c8ce7aa0396911b1356882c350a327824b2323f0328` |
| `s100p` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `eed172fca2dff8e6b5269178dd98e1cc1c89071bdaac9e658c3f7adf0f3669d4` |
| `s100p` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `51d3a0154300c0231bfc79880bcb4782e0b23aea37cbc91018bbdb34af832aba` |
| `s100p` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `893b31ad008ccaea505da7cd12d43b409388cf377efe396158116345d2464dea` |
| `s100p` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `375eba30ff4e7161a5a2050524e7a8350dfca2f1ecb2d38a39b1e10a42c8ad17` |
| `s100p` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `ddf75da850a5e1216789f6973e2d79d88fc446cc0efce6ae1358e1f9d9464639` |
| `s600` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | `b9afa71d1e474ecfd6e64c8be99f0fbe8f94deecba0440a263d2b9991a32959d` |
| `s600` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | `7c06a7ecf64b88ea50f897c65416b65ef4e9754a7c962a3d9f2818f114a0d238` |
| `s600` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | `816b1cfc07aab3b3ee8acce3f020f041f234c24b58cc724df67e2c61f242b5d9` |
| `s600` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | `77e370b203c2ff0f8ae1ca43294b99babb5c6d17098d3e5224ce8590654e7c97` |
| `s600` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | `1e84808d07ae02e0ae6d9017eb353d71dbcb4d02a16c810b8e441c2b562ef671` |
