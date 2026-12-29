English | [简体中文](README_cn.md)

# EfficientNet model artifacts

<a id="artifacts"></a>
## Artifacts

Each row identifies one downloadable classifier. The downloader reads file names and URLs from the [X5](../../../../docs/release/x5/models.yaml) and [S-series](../../../../docs/release/s/models.yaml) manifests.

| `--target` | `--variant` | File under `model/` |
| --- | --- | --- |
| `x5` | `b2` | `EfficientNet_B2_224x224_nv12.bin` |
| `x5` | `b3` | `EfficientNet_B3_224x224_nv12.bin` |
| `x5` | `b4` | `EfficientNet_B4_224x224_nv12.bin` |
| `x5` | `timm-b2-ra-in1k` | `efficientnet_b2_ra_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b3-ra2-in1k` | `efficientnet_b3_ra2_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-b4-ra2-in1k` | `efficientnet_b4_ra2_in1k_bayese_224x224_nv12.bin` |
| `s100` | `lite0` | `s100/efficientnet_lite0_224x224_nv12.hbm` |
| `s100` | `lite1` | `s100/efficientnet_lite1_240x240_nv12.hbm` |
| `s100` | `lite2` | `s100/efficientnet_lite2_260x260_nv12.hbm` |
| `s100` | `lite3` | `s100/efficientnet_lite3_300x300_nv12.hbm` |
| `s100` | `lite4` | `s100/efficientnet_lite4_380x380_nv12.hbm` |
| `s100` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `s100/efficientnet_b2_ra_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `s100/efficientnet_b3_ra2_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `s100/efficientnet_b4_ra2_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `s100p/efficientnet_b2_ra_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `s100p/efficientnet_b3_ra2_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `s100p/efficientnet_b4_ra2_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `lite0` | `s600/efficientnet_lite0_224x224_nv12.hbm` |
| `s600` | `lite1` | `s600/efficientnet_lite1_240x240_nv12.hbm` |
| `s600` | `lite2` | `s600/efficientnet_lite2_260x260_nv12.hbm` |
| `s600` | `lite3` | `s600/efficientnet_lite3_300x300_nv12.hbm` |
| `s600` | `lite4` | `s600/efficientnet_lite4_380x380_nv12.hbm` |
| `s600` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `s600/efficientnet_b2_ra_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `s600/efficientnet_b3_ra2_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `s600/efficientnet_b4_ra2_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

X5 defaults to `b2`. S100 and S600 default to `lite0`. On S100P, specify a `timm-` variant with `--variant`.

Run the command for your chosen model from the repository root. The shell wrapper takes the target first and the variant second.

```bash
bash samples/vision/efficientnet/model/download.sh x5 b2
bash samples/vision/efficientnet/model/download.sh s100 lite4
bash samples/vision/efficientnet/model/download.sh s600 lite0
python3 samples/vision/efficientnet/model/download.py --target s100 --variant lite1
python3 samples/vision/efficientnet/model/download.py --target x5 --variant timm-b2-ra-in1k
python3 samples/vision/efficientnet/model/download.py --target s100 --variant timm-b2-ra-in1k-s-int16-o1-20261103
python3 samples/vision/efficientnet/model/download.py --target s100p --variant timm-b2-ra-in1k-s-int16-o1-20261103
python3 samples/vision/efficientnet/model/download.py --target s600 --variant timm-b4-ra2-in1k-s-int16-o1-20261103
```

The downloader checks the content length and any published SHA-256 before installing the file. It prints the computed digest and exits with code 0 on success. If an existing file fails verification, move it aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

Classification runs use the shared ImageNet class file
`datasets/imagenet/imagenet_classes.names` (X5 and S alike); it is the
runtime `--label-file` default and is committed to the repository, so no
download is needed. The ImageNet-1k label files under `test_data/`
(`imagenet_classes.names`, `imagenet1000_labels.txt`, `imagenet_1k.json`)
can be selected explicitly via `--label-file`.

<a id="local-paths"></a>
## Local paths

The [Python runtime](../runtime/python/README.md#usage) looks for X5 files directly under `model/` and S-series files under `model/s100/`, `model/s100p/` or `model/s600/`.

For a custom `--model-path`, copy the full `--asset-id` from `--list-models`. Examples for X5 and S100 follow.

- `x5:efficientnet:EfficientNet_B2_224x224_nv12.bin`
- `s:efficientnet:s100/efficientnet_b2_ra_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## Formats and checksums

- X5 `.bin` files take one packed NV12 buffer. S-series `.hbm` files take separate Y and UV tensors. Both return 1,000 float32 logits.
- The table lists publisher SHA-256 values. `null (unknown)` means the manifest omits the digest.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `b2` | `null (unknown)` |
| `x5` | `b3` | `null (unknown)` |
| `x5` | `b4` | `null (unknown)` |
| `x5` | `timm-b2-ra-in1k` | `283ad677dfa003e2829e4c38eff83f04d923d68c1637cfcde14018968a8710e7` |
| `x5` | `timm-b3-ra2-in1k` | `fd2e4c54191461f1df4ab32f16dca0f05f7d49fbdcbadd8df0aa1aaf7488f2e7` |
| `x5` | `timm-b4-ra2-in1k` | `3aa041aee0d94b02346413f92ca7c884f1601965cd3f30f4d15fd5b3daf7e8b8` |
| `s100` | `lite0` | `null (unknown)` |
| `s100` | `lite1` | `null (unknown)` |
| `s100` | `lite2` | `null (unknown)` |
| `s100` | `lite3` | `null (unknown)` |
| `s100` | `lite4` | `null (unknown)` |
| `s100` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `e8566edd67924c881f23ea373533623cdce30747a9d8aeaf1838a1b4b45dc4ab` |
| `s100` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `ab002926a539500682e143ccd56bb103f01ff520b84da65b6768ae5b95115457` |
| `s100` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `6435fad19dcd6848860c4d25fecf324c2a93714a36a558a7436f2231e577a238` |
| `s100p` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `7c3ddac3de10bd20f693a8bf167e84eff31ba58b33450c169d90f2dda5d8eabc` |
| `s100p` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `39ebfb44a3f3b72b36cb414753e1b9b9b6fe056f2eca6fda1924e20252657f90` |
| `s100p` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `e6cf519528014d2b92255fd1ff907334c8bfd60739eea1be47270832e70aaed9` |
| `s600` | `lite0` | `null (unknown)` |
| `s600` | `lite1` | `null (unknown)` |
| `s600` | `lite2` | `null (unknown)` |
| `s600` | `lite3` | `null (unknown)` |
| `s600` | `lite4` | `null (unknown)` |
| `s600` | `timm-b2-ra-in1k-s-int16-o1-20261103` | `6bdf2f916278b3f13ef62e4f6943b52b7db1265b10042ff921541db9b96080a8` |
| `s600` | `timm-b3-ra2-in1k-s-int16-o1-20261103` | `217d3f54a5b8331460717e9eb444375429ff4254ab6f90c121fc93ecbce4b230` |
| `s600` | `timm-b4-ra2-in1k-s-int16-o1-20261103` | `c4aab6454123b8fca151abfe37ad28d3a325eaab8c753f2e3a3a9b28b55a4a61` |
