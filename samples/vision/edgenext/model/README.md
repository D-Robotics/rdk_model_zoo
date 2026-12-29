English | [简体中文](README_cn.md)

# EdgeNeXt model artifacts

<a id="artifacts"></a>
## Artifacts

Each row identifies one downloadable classifier. The downloader reads file names and URLs from the [X5](../../../../docs/release/x5/models.yaml) and [S-series](../../../../docs/release/s/models.yaml) manifests.

| `--target` | `--variant` | File under `model/` |
| --- | --- | --- |
| `x5` | `base` | `EdgeNeXt_base_224x224_nv12.bin` |
| `x5` | `small` | `EdgeNeXt_small_224x224_nv12.bin` |
| `x5` | `x_small` | `EdgeNeXt_x_small_224x224_nv12.bin` |
| `x5` | `xx_small` | `EdgeNeXt_xx_small_224x224_nv12.bin` |
| `x5` | `timm-xx-small-in1k` | `edgenext_xx_small_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-x-small-in1k` | `edgenext_x_small_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-small-usi-in1k` | `edgenext_small_usi_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-base-usi-in1k` | `edgenext_base_usi_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-base-usi-in1k-s-int16-o1-20261103` | `s100/edgenext_base_usi_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-small-usi-in1k-s-int16-o1-20261103` | `s100/edgenext_small_usi_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-x-small-in1k-s-int16-o1-20261103` | `s100/edgenext_x_small_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-xx-small-in1k-s-int16-o1-20261103` | `s100/edgenext_xx_small_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-base-usi-in1k-s-int16-o1-20261103` | `s100p/edgenext_base_usi_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-small-usi-in1k-s-int16-o1-20261103` | `s100p/edgenext_small_usi_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-x-small-in1k-s-int16-o1-20261103` | `s100p/edgenext_x_small_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-xx-small-in1k-s-int16-o1-20261103` | `s100p/edgenext_xx_small_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-base-usi-in1k-s-int16-o1-20261103` | `s600/edgenext_base_usi_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-small-usi-in1k-s-int16-o1-20261103` | `s600/edgenext_small_usi_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-x-small-in1k-s-int16-o1-20261103` | `s600/edgenext_x_small_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-xx-small-in1k-s-int16-o1-20261103` | `s600/edgenext_xx_small_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

X5 defaults to `base`. Select an S-series variant explicitly with `--variant`.

Run the command for your chosen model from the repository root. The shell wrapper takes the target first and the variant second.

```bash
bash samples/vision/edgenext/model/download.sh x5 base
bash samples/vision/edgenext/model/download.sh x5 xx_small
python3 samples/vision/edgenext/model/download.py --target x5 --variant timm-xx-small-in1k
python3 samples/vision/edgenext/model/download.py --target s100 --variant timm-base-usi-in1k-s-int16-o1-20261103
python3 samples/vision/edgenext/model/download.py --target s100p --variant timm-base-usi-in1k-s-int16-o1-20261103
python3 samples/vision/edgenext/model/download.py --target s600 --variant timm-xx-small-in1k-s-int16-o1-20261103
```

The downloader checks the content length and any published SHA-256 before installing the file. It prints the computed digest and exits with code 0 on success. If an existing file fails verification, move it aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

Use the checked-in one-label-per-line ImageNet class file at run time: `datasets/imagenet/imagenet_classes.names`.

<a id="local-paths"></a>
## Local paths

The [Python runtime](../runtime/python/README.md#usage) looks for X5 files directly under `model/` and S-series files under `model/s100/`, `model/s100p/` or `model/s600/`.

For a custom `--model-path`, copy the full `--asset-id` from `--list-models`. Examples for X5 and S100 follow.

- `x5:edgenext:EdgeNeXt_base_224x224_nv12.bin`
- `s:edgenext:s100/edgenext_base_usi_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## Formats and checksums

- X5 `.bin` files take one packed NV12 buffer. S-series `.hbm` files take separate Y and UV tensors. Both return 1,000 float32 logits.
- The table lists publisher SHA-256 values. `null (unknown)` means the manifest omits the digest.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `base` | `null (unknown)` |
| `x5` | `small` | `null (unknown)` |
| `x5` | `x_small` | `null (unknown)` |
| `x5` | `xx_small` | `null (unknown)` |
| `x5` | `timm-xx-small-in1k` | `2508371b8c127d4242a16ba1b5dfd2e8fde6722551a935f3f3809795ad10af24` |
| `x5` | `timm-x-small-in1k` | `228ff7445e626ed52e425ffdd16dbcc2041673eb0f0e2dba716f4eeec7a1ec83` |
| `x5` | `timm-small-usi-in1k` | `cf2c1d997ea9f6124769f965bbf953443f6e82e4c853e88903dd40122bc0bbb6` |
| `x5` | `timm-base-usi-in1k` | `6f720707b4dd6f4c246725c264f1782446b913fd7fe337030e3f54e8651b5f86` |
| `s100` | `timm-base-usi-in1k-s-int16-o1-20261103` | `022e2857a5dfe3bf88c53fac8632c40f372deb0b2fcdacd11084c26e30a422c4` |
| `s100` | `timm-small-usi-in1k-s-int16-o1-20261103` | `e3f4b5b937bc19afeea8f6a385ab2c63de422e418efb01cc37c231f45d0c4b8c` |
| `s100` | `timm-x-small-in1k-s-int16-o1-20261103` | `53136ad963578a5d1830d08ffd1565a6d475885b77944c46f2030b53c6375173` |
| `s100` | `timm-xx-small-in1k-s-int16-o1-20261103` | `ba46e2956d763632178da1f2da819a0849aba09dbb3609c08196cfa296ac0544` |
| `s100p` | `timm-base-usi-in1k-s-int16-o1-20261103` | `13b8fb28940ed462047e5ade28b417eed91601399d2248f035d10cc9c76e8127` |
| `s100p` | `timm-small-usi-in1k-s-int16-o1-20261103` | `2da8963e3491fdeba9f50f6c064770cb22a66b02b24a0f01f8edc2896dc573d3` |
| `s100p` | `timm-x-small-in1k-s-int16-o1-20261103` | `c5f4db10fa7fd3ea45ff3d489102f2c3cf4e32cffbbc894ff69013474e51bb26` |
| `s100p` | `timm-xx-small-in1k-s-int16-o1-20261103` | `c0901bfeef15f24c30ac49397417df88a3130611dea2aa98e7dcb37a6da70f8b` |
| `s600` | `timm-base-usi-in1k-s-int16-o1-20261103` | `e1dc27e65ea7eda7c7d38a89748087bccbb860046675fb0b99ba58c19bceb1b2` |
| `s600` | `timm-small-usi-in1k-s-int16-o1-20261103` | `c8ee3556a6a40f6edf398ecb42a32a7ea0dae35a7ccded4817ab8a1edd0ec129` |
| `s600` | `timm-x-small-in1k-s-int16-o1-20261103` | `cefeb7691017fab4e3fb7532c1430fbfd8bb7336b36e32e0283ae92a72b05bf0` |
| `s600` | `timm-xx-small-in1k-s-int16-o1-20261103` | `f6f7a67ffd08bf6801b9f1845b09820fa39ab2828f5a47bbb5dfb8dd9b176cd3` |
