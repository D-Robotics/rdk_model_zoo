English | [简体中文](README_cn.md)

# FasterNet model artifacts

<a id="artifacts"></a>
## Model files

Each classification run needs one model. Download the file matching the target and variant from the [X5](../../../../docs/release/x5/models.yaml) or [S-series](../../../../docs/release/s/models.yaml) release manifest.

| `--target` | `--variant` | Path under `model/` |
| --- | --- | --- |
| `x5` | `s` | `FasterNet_S_224x224_nv12.bin` |
| `x5` | `t0` | `FasterNet_T0_224x224_nv12.bin` |
| `x5` | `t1` | `FasterNet_T1_224x224_nv12.bin` |
| `x5` | `t2` | `FasterNet_T2_224x224_nv12.bin` |
| `x5` | `timm-t0-in1k` | `fasternet_t0_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-t1-in1k` | `fasternet_t1_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-t2-in1k` | `fasternet_t2_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s-in1k` | `fasternet_s_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-s-in1k-s-int16-o1-20261103` | `s100/fasternet_s_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t0-in1k-s-int16-o1-20261103` | `s100/fasternet_t0_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t1-in1k-s-int16-o1-20261103` | `s100/fasternet_t1_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t2-in1k-s-int16-o1-20261103` | `s100/fasternet_t2_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s-in1k-s-int16-o1-20261103` | `s100p/fasternet_s_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t0-in1k-s-int16-o1-20261103` | `s100p/fasternet_t0_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t1-in1k-s-int16-o1-20261103` | `s100p/fasternet_t1_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t2-in1k-s-int16-o1-20261103` | `s100p/fasternet_t2_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s-in1k-s-int16-o1-20261103` | `s600/fasternet_s_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t0-in1k-s-int16-o1-20261103` | `s600/fasternet_t0_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t1-in1k-s-int16-o1-20261103` | `s600/fasternet_t1_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t2-in1k-s-int16-o1-20261103` | `s600/fasternet_t2_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

Run from the repository root. Choose one download command for the model you need. The X5 default is `s`.

```bash
bash samples/vision/fasternet/model/download.sh x5 s
python3 samples/vision/fasternet/model/download.py --target x5 --variant timm-t0-in1k
python3 samples/vision/fasternet/model/download.py --target s100 --variant timm-s-in1k-s-int16-o1-20261103
```

The downloader writes a temporary file and checks the HTTP content length and publisher SHA-256 when available. It preserves existing files and prints the path and observed digest on success.

If the board is offline, download on a host and copy the file to the relative path above. On a checksum error, check the variant and move the mismatched file aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

The CLI uses [`drake.JPEG`](../test_data/drake.JPEG) as the default input. Each line of [`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) names one ImageNet class in index order.

<a id="local-paths"></a>
## Local paths

X5 files go directly in `samples/vision/fasternet/model/`. S-series files go in its `s100/`, `s100p/` or `s600/` subdirectory. Check the resolved path from the repository root without loading the board SDK.

```bash
python3 samples/vision/fasternet/runtime/python/main.py --target x5 --variant timm-t0-in1k --dry-run
python3 samples/vision/fasternet/runtime/python/main.py --target s100 --variant timm-s-in1k-s-int16-o1-20261103 --dry-run
```

For a custom `--model-path`, use the exact `--asset-id` from [`--list-models`](../runtime/python/README.md#usage), for example `x5:fasternet:FasterNet_S_224x224_nv12.bin`.

<a id="formats-checksums"></a>
## Formats and checksums

X5 `.bin` files take packed NV12. S-series `.hbm` files take separate Y and UV planes. Both use 224×224 input and return 1,000 float32 logits.

The X5 manifest lists `sha256: null (unknown)` for `s`, `t0`, `t1`, `t2`. For the `timm-` variants, compare the downloaded file with the publisher digests below.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-t0-in1k` | `6184220a85312ab715e1fb4556f1b53ace7ddce3bfed9beb56a965cfd3fa5fde` |
| `x5` | `timm-t1-in1k` | `a258b14522e97c4b94d067108b46ce71e154e9c732be0ee2da2a6aa42d2f2757` |
| `x5` | `timm-t2-in1k` | `8ef79e32621b475814c7d2d781e6e0e24d09c6f381c2b7efade3a577bb097012` |
| `x5` | `timm-s-in1k` | `d9c176d83bf1a2df7277bbaa7e1202f489041be584137a9b57faa1e27c2fe63e` |
| `s100` | `timm-s-in1k-s-int16-o1-20261103` | `3088c660ddd44b769afd209b7ba8a1cdebe081e6b70b929a10b25c01439b33b8` |
| `s100` | `timm-t0-in1k-s-int16-o1-20261103` | `13f473701fadb5b2163766c499d4c55664d6188a704e6fde5af2971c06cd8f34` |
| `s100` | `timm-t1-in1k-s-int16-o1-20261103` | `9fb2f11f259f7a6effd23ede49e41dc6c7ccd674f95e90a16024010ef1350aa1` |
| `s100` | `timm-t2-in1k-s-int16-o1-20261103` | `87492dc32abe163eb034f07c7b89af2435558b83df30c7a198e1c12b407604e5` |
| `s100p` | `timm-s-in1k-s-int16-o1-20261103` | `0aa92e46f250f6332ac68d7fb97fe17576db70631c9d219043677b75a265b3ad` |
| `s100p` | `timm-t0-in1k-s-int16-o1-20261103` | `5bceb1136dd47b2487f72da34ff0839214e750debe66f5fd19593ad85a91e2ac` |
| `s100p` | `timm-t1-in1k-s-int16-o1-20261103` | `5e934d517d13b9e540adc08f8a69c75ed7a9f0aaca5f6c0b983877fab124baee` |
| `s100p` | `timm-t2-in1k-s-int16-o1-20261103` | `9f2287dbec50ee5de4ffe1e6ef74f370e0e64e3276c625eec2cea9b4a40e2410` |
| `s600` | `timm-s-in1k-s-int16-o1-20261103` | `c198edf52a2a4b64b75d74d804dda07cc02744cb9dfc2427be7cf3a02d0531d0` |
| `s600` | `timm-t0-in1k-s-int16-o1-20261103` | `0a5edae36c991047aadfc3daf80729a349afa4bad2acd979c82ec628a3e76a63` |
| `s600` | `timm-t1-in1k-s-int16-o1-20261103` | `d8a4305fd30064afca44566a9948b4eb8ac23c67b5b08154f20a052f71efcfff` |
| `s600` | `timm-t2-in1k-s-int16-o1-20261103` | `ed1512bb90b8ca2091b61ff77d91e3451f12e2dc182704162bf4500939970db2` |
