English | [简体中文](README_cn.md)

# MobileOne model artifacts

<a id="artifacts"></a>
## Model files

Each classification run needs one model. Download the file matching the target and variant from the [X5](../../../../docs/release/x5/models.yaml) or [S-series](../../../../docs/release/s/models.yaml) release manifest.

| `--target` | `--variant` | Path under `model/` |
| --- | --- | --- |
| `x5` | `s0` | `MobileOne_S0_224x224_nv12.bin` |
| `x5` | `s1` | `MobileOne_S1_224x224_nv12.bin` |
| `x5` | `s2` | `MobileOne_S2_224x224_nv12.bin` |
| `x5` | `s3` | `MobileOne_S3_224x224_nv12.bin` |
| `x5` | `s4` | `MobileOne_S4_224x224_nv12.bin` |
| `x5` | `timm-s0-apple-in1k` | `mobileone_s0_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s1-apple-in1k` | `mobileone_s1_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s2-apple-in1k` | `mobileone_s2_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s3-apple-in1k` | `mobileone_s3_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s4-apple-in1k` | `mobileone_s4_apple_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s0_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s1_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s2_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s3_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `s100/mobileone_s4_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s0_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s1_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s2_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s3_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `s100p/mobileone_s4_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s0_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s1_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s2_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s3_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `s600/mobileone_s4_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

Run from the repository root. Choose one download command for the model you need. The X5 default is `s0`.

```bash
bash samples/vision/mobileone/model/download.sh x5 s0
python3 samples/vision/mobileone/model/download.py --target x5 --variant timm-s0-apple-in1k
python3 samples/vision/mobileone/model/download.py --target s100 --variant timm-s0-apple-in1k-s-int16-o1-20261103
```

The downloader writes a temporary file and checks the HTTP content length and publisher SHA-256 when available. It preserves existing files and prints the path and observed digest on success.

If the board is offline, download on a host and copy the file to the relative path above. On a checksum error, check the variant and move the mismatched file aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

The CLI uses [`tiger_beetle.JPEG`](../test_data/tiger_beetle.JPEG) as the default input. Each line of [`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) names one ImageNet class in index order.

<a id="local-paths"></a>
## Local paths

X5 files go directly in `samples/vision/mobileone/model/`. S-series files go in its `s100/`, `s100p/` or `s600/` subdirectory. Check the resolved path from the repository root without loading the board SDK.

```bash
python3 samples/vision/mobileone/runtime/python/main.py --target x5 --variant timm-s0-apple-in1k --dry-run
python3 samples/vision/mobileone/runtime/python/main.py --target s100 --variant timm-s0-apple-in1k-s-int16-o1-20261103 --dry-run
```

For a custom `--model-path`, use the exact `--asset-id` from [`--list-models`](../runtime/python/README.md#usage), for example `x5:mobileone:MobileOne_S0_224x224_nv12.bin`.

<a id="formats-checksums"></a>
## Formats and checksums

X5 `.bin` files take packed NV12. S-series `.hbm` files take separate Y and UV planes. Both use 224×224 input and return 1,000 float32 logits.

The X5 manifest lists `sha256: null (unknown)` for `s0`, `s1`, `s2`, `s3`, `s4`. For the `timm-` variants, compare the downloaded file with the publisher digests below.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-s0-apple-in1k` | `7e1eff64efcfa8c8e988b14795156481162629cc54bd0dd98bb6e2d786b2a2e2` |
| `x5` | `timm-s1-apple-in1k` | `54029e4f9a504685b63cef09d4e482d93de3914a12b6c17765b7e9b1f2ee8d87` |
| `x5` | `timm-s2-apple-in1k` | `79d92879aade0806677ba5706000a318353246fe929bbbf0c22da9df2805dd83` |
| `x5` | `timm-s3-apple-in1k` | `def6a1ae035182b3b9d094895ca8ed3b179f7c5f1eb097024e6ac03d62916efc` |
| `x5` | `timm-s4-apple-in1k` | `f24c60bd77074f2f550afdc17bc03f0399d73412f15bd5efb7de3a272d7f5faa` |
| `s100` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `c2fb00df63cb38e10e114edead5b0e84d6f9dd1de268b7c914f48856ef365ad5` |
| `s100` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `6984ce821c2e0eb81890ba5b7d7f5f14b51bffd8f9293db576c2e69f921860f1` |
| `s100` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `0ed01ac523b3c895d21ec07c5706f32a512ac33c64556c341ed971fabe9ca354` |
| `s100` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `80823bb0ccdec9ea3157dfbe12f6d4d63ca2c99da558d77b7c6f0a760dc3e6b7` |
| `s100` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `dad029543e4412d9b01464c85060e8f203d7f297a5d7f762189051a5025980d3` |
| `s100p` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `2b000a3e58e986147f6d271943b3311af6fbd36301d88e16741bb7ee4344d01a` |
| `s100p` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `a7013a80f558c39d3abda0deae31957597b21990952fa2798ef4699932408fc7` |
| `s100p` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `afd94d3a3437dbb01a86f62dd206653d5e8b3c005dc986eac109736181a76b7c` |
| `s100p` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `2d1e336dcf32072056f6170150ebc7c8b8e712921d7b38b0059d7814cb63aba1` |
| `s100p` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `8ea2d72abdd68f2741c347b041accdb1ca4edc025de4cadc7d986023962e0c5e` |
| `s600` | `timm-s0-apple-in1k-s-int16-o1-20261103` | `756fceae4f26ef4905041f91986be6ada7197d00140ec04eb29625a3309cad7e` |
| `s600` | `timm-s1-apple-in1k-s-int16-o1-20261103` | `18d438a3617474be8ca91de0038a305374237c593c80ad2c9f960673d2273144` |
| `s600` | `timm-s2-apple-in1k-s-int16-o1-20261103` | `ba79378d83101c97636685f3133920d52094840b1e25c2c98021b0a75f77e70d` |
| `s600` | `timm-s3-apple-in1k-s-int16-o1-20261103` | `87ac08284643ada215f81d85ce292402d5d5346f1397206a784e9e01216bd7ca` |
| `s600` | `timm-s4-apple-in1k-s-int16-o1-20261103` | `6a748685aad95a56bb09978b5555189a55c3fc8bfa3bb96378eca8d54c111776` |
