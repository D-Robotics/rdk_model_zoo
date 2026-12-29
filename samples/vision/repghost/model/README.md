English | [简体中文](README_cn.md)

# RepGhost model artifacts

<a id="artifacts"></a>
## Model files

Each classification run needs one model. Download the file matching the target and variant from the [X5](../../../../docs/release/x5/models.yaml) or [S-series](../../../../docs/release/s/models.yaml) release manifest.

| `--target` | `--variant` | Path under `model/` |
| --- | --- | --- |
| `x5` | `100` | `RepGhost_100_224x224_nv12.bin` |
| `x5` | `111` | `RepGhost_111_224x224_nv12.bin` |
| `x5` | `130` | `RepGhost_130_224x224_nv12.bin` |
| `x5` | `150` | `RepGhost_150_224x224_nv12.bin` |
| `x5` | `200` | `RepGhost_200_224x224_nv12.bin` |
| `x5` | `timm-100-in1k` | `repghostnet_100_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-111-in1k` | `repghostnet_111_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-130-in1k` | `repghostnet_130_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-150-in1k` | `repghostnet_150_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-200-in1k` | `repghostnet_200_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-100-in1k-s-int16-o1-20261103` | `s100/repghostnet_100_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-111-in1k-s-int16-o1-20261103` | `s100/repghostnet_111_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-130-in1k-s-int16-o1-20261103` | `s100/repghostnet_130_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-150-in1k-s-int16-o1-20261103` | `s100/repghostnet_150_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-200-in1k-s-int16-o1-20261103` | `s100/repghostnet_200_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-100-in1k-s-int16-o1-20261103` | `s100p/repghostnet_100_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-111-in1k-s-int16-o1-20261103` | `s100p/repghostnet_111_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-130-in1k-s-int16-o1-20261103` | `s100p/repghostnet_130_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-150-in1k-s-int16-o1-20261103` | `s100p/repghostnet_150_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-200-in1k-s-int16-o1-20261103` | `s100p/repghostnet_200_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-100-in1k-s-int16-o1-20261103` | `s600/repghostnet_100_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-111-in1k-s-int16-o1-20261103` | `s600/repghostnet_111_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-130-in1k-s-int16-o1-20261103` | `s600/repghostnet_130_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-150-in1k-s-int16-o1-20261103` | `s600/repghostnet_150_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-200-in1k-s-int16-o1-20261103` | `s600/repghostnet_200_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

Run from the repository root. Choose one download command for the model you need. The X5 default is `100`.

```bash
bash samples/vision/repghost/model/download.sh x5 100
python3 samples/vision/repghost/model/download.py --target x5 --variant timm-100-in1k
python3 samples/vision/repghost/model/download.py --target s100 --variant timm-100-in1k-s-int16-o1-20261103
```

The downloader writes a temporary file and checks the HTTP content length and publisher SHA-256 when available. It preserves existing files and prints the path and observed digest on success.

If the board is offline, download on a host and copy the file to the relative path above. On a checksum error, check the variant and move the mismatched file aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

The CLI uses [`ibex.JPEG`](../test_data/ibex.JPEG) as the default input. Each line of [`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) names one ImageNet class in index order.

<a id="local-paths"></a>
## Local paths

X5 files go directly in `samples/vision/repghost/model/`. S-series files go in its `s100/`, `s100p/` or `s600/` subdirectory. Check the resolved path from the repository root without loading the board SDK.

```bash
python3 samples/vision/repghost/runtime/python/main.py --target x5 --variant timm-100-in1k --dry-run
python3 samples/vision/repghost/runtime/python/main.py --target s100 --variant timm-100-in1k-s-int16-o1-20261103 --dry-run
```

For a custom `--model-path`, use the exact `--asset-id` from [`--list-models`](../runtime/python/README.md#usage), for example `x5:repghost:RepGhost_100_224x224_nv12.bin`.

<a id="formats-checksums"></a>
## Formats and checksums

X5 `.bin` files take packed NV12. S-series `.hbm` files take separate Y and UV planes. Both use 224×224 input and return 1,000 float32 logits.

The X5 manifest lists `sha256: null (unknown)` for `100`, `111`, `130`, `150`, `200`. For the `timm-` variants, compare the downloaded file with the publisher digests below.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-100-in1k` | `000566c6e0e75c350e48a982da665e602bff28a28ec57afd9433a703c47cd180` |
| `x5` | `timm-111-in1k` | `8635b4cdfc4e17fec084999fae9685545182671ddb6367f554a924b66e3cd66b` |
| `x5` | `timm-130-in1k` | `381b4d7829179323a6c0fd38bbd867dc71db8c0e48621a2594528dd71a18458f` |
| `x5` | `timm-150-in1k` | `bc91f55fb287169b910c23cd42952614862972c9f2f780d0b7d57d77816d7f5f` |
| `x5` | `timm-200-in1k` | `733b1ba3d50f71fe71bd2664905af19dd726c9012a5349de0b05a45438d8411e` |
| `s100` | `timm-100-in1k-s-int16-o1-20261103` | `1c16c10026fc253ae46dca2fae808db1e554b03d05f1df4b17ab843e556ce8e9` |
| `s100` | `timm-111-in1k-s-int16-o1-20261103` | `ca403cc0233d53669f5292fe161850457423a32ea8b6847aae1bdef697507a12` |
| `s100` | `timm-130-in1k-s-int16-o1-20261103` | `1dd23eedf87b195d904fcbc78e71043ee97e339b2280df28dd048ae49b4aecb3` |
| `s100` | `timm-150-in1k-s-int16-o1-20261103` | `59af377500aad3d2585523a6688b0115cf3a6c9b9bf37ae55044d24002b69175` |
| `s100` | `timm-200-in1k-s-int16-o1-20261103` | `76e6a43f61561d3741993c2b1a3647904abf3a4aab11679199d01a32a228795a` |
| `s100p` | `timm-100-in1k-s-int16-o1-20261103` | `5550678b9608de79640f01178f258c5cbaab45212f03cc57daea8546dd54e4f3` |
| `s100p` | `timm-111-in1k-s-int16-o1-20261103` | `6130e8f1d4c2ccf27255165517120a35112dd522e8c3f7502d808eb827c315ab` |
| `s100p` | `timm-130-in1k-s-int16-o1-20261103` | `47601dd96d1e79287c5c879bbb9c1043e2c35f31d48f3f010675100010b68043` |
| `s100p` | `timm-150-in1k-s-int16-o1-20261103` | `7b726048ece59f3ba6442ed456fea77d7b227a970a3b6d51f2c725d0fae2c318` |
| `s100p` | `timm-200-in1k-s-int16-o1-20261103` | `99259b137f4c8e933d6e74a061d13ebdf7d35ece17aa6ccbf7dfa2951303125a` |
| `s600` | `timm-100-in1k-s-int16-o1-20261103` | `a5180acb2f97481f6b9ef322c6f23ae1362fa150f73b72c5c8751a05792b7191` |
| `s600` | `timm-111-in1k-s-int16-o1-20261103` | `8a3e682de05f3ce6822ee5d0d09eba46c259c71ebd1c65ffc6d82d7d470bea86` |
| `s600` | `timm-130-in1k-s-int16-o1-20261103` | `294e4043321cf149a549311b433d3a33477a31a1c718abfdfd6e90873b18794d` |
| `s600` | `timm-150-in1k-s-int16-o1-20261103` | `882d2170d78981024a837f70ffcae0b3f375223c572ea73d6070f5c18e9bbe7d` |
| `s600` | `timm-200-in1k-s-int16-o1-20261103` | `94c3e149699def5b3994c1107d58ccfe438e14a61223f1f811843388635140dc` |
