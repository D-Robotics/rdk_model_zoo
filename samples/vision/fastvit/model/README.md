English | [简体中文](README_cn.md)

# FastViT model artifacts

<a id="artifacts"></a>
## Model files

Each classification run needs one model. Download the file matching the target and variant from the [X5](../../../../docs/release/x5/models.yaml) or [S-series](../../../../docs/release/s/models.yaml) release manifest.

| `--target` | `--variant` | Path under `model/` |
| --- | --- | --- |
| `x5` | `s12` | `FastViT_S12_224x224_nv12.bin` |
| `x5` | `sa12` | `FastViT_SA12_224x224_nv12.bin` |
| `x5` | `t12` | `FastViT_T12_224x224_nv12.bin` |
| `x5` | `t8` | `FastViT_T8_224x224_nv12.bin` |
| `x5` | `timm-t8-apple-in1k` | `fastvit_t8_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-t12-apple-in1k` | `fastvit_t12_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s12-apple-in1k` | `fastvit_s12_apple_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-sa12-apple-in1k` | `fastvit_sa12_apple_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `s100/fastvit_s12_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `s100/fastvit_sa12_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `s100/fastvit_t12_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `s100/fastvit_t8_apple_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `s100p/fastvit_s12_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `s100p/fastvit_sa12_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `s100p/fastvit_t12_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `s100p/fastvit_t8_apple_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `s600/fastvit_s12_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `s600/fastvit_sa12_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `s600/fastvit_t12_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `s600/fastvit_t8_apple_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

Run from the repository root. Choose one download command for the model you need. The X5 default is `s12`.

```bash
bash samples/vision/fastvit/model/download.sh x5 s12
python3 samples/vision/fastvit/model/download.py --target x5 --variant timm-t8-apple-in1k
python3 samples/vision/fastvit/model/download.py --target s100 --variant timm-s12-apple-in1k-s-int16-o1-20261103
```

The downloader writes a temporary file and checks the HTTP content length and publisher SHA-256 when available. It preserves existing files and prints the path and observed digest on success.

If the board is offline, download on a host and copy the file to the relative path above. On a checksum error, check the variant and move the mismatched file aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

The CLI uses [`bucket.JPEG`](../test_data/bucket.JPEG) as the default input. Each line of [`imagenet_classes.names`](../../../../datasets/imagenet/imagenet_classes.names) names one ImageNet class in index order.

<a id="local-paths"></a>
## Local paths

X5 files go directly in `samples/vision/fastvit/model/`. S-series files go in its `s100/`, `s100p/` or `s600/` subdirectory. Check the resolved path from the repository root without loading the board SDK.

```bash
python3 samples/vision/fastvit/runtime/python/main.py --target x5 --variant timm-t8-apple-in1k --dry-run
python3 samples/vision/fastvit/runtime/python/main.py --target s100 --variant timm-s12-apple-in1k-s-int16-o1-20261103 --dry-run
```

For a custom `--model-path`, use the exact `--asset-id` from [`--list-models`](../runtime/python/README.md#usage), for example `x5:fastvit:FastViT_S12_224x224_nv12.bin`.

<a id="formats-checksums"></a>
## Formats and checksums

X5 `.bin` files take packed NV12. S-series `.hbm` files take separate Y and UV planes. Both use 224×224 input and return 1,000 float32 logits.

The X5 manifest lists `sha256: null (unknown)` for `s12`, `sa12`, `t12`, `t8`. For the `timm-` variants, compare the downloaded file with the publisher digests below.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `timm-t8-apple-in1k` | `1839db664182916ab72774f159ad12f313a5cac8557b4543bf2cb463741352d8` |
| `x5` | `timm-t12-apple-in1k` | `a2cd5bf97d356c08b1e91ef0ed47beadee65db900f2eadd726f76f3f00c28bb5` |
| `x5` | `timm-s12-apple-in1k` | `208f9a58ff708d2e3e89ff095b27b7abe4c26f22f2b1e958b443109e783a57fa` |
| `x5` | `timm-sa12-apple-in1k` | `86768f530bfcd68e6d0e2a09919f05bbb056fa66fa41a562b8a5fa7a31547760` |
| `s100` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `5bc2edce42485a02977d50c38772b223c082bd07bbc492d79e802d354c4cb846` |
| `s100` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `d8033c43e19fb0aefe9975feb0ec7934e3d2b31c1dff59e56fb45ac7edddd483` |
| `s100` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `2bddad009e6c5e31b99173cab57b524e9d2678213d7b3ac4378c1397ac80c3e1` |
| `s100` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `a3d79b0ed67efd778b8d1bef33f3dda30b0b9b895729a5c9a02860e4dba0c89f` |
| `s100p` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `45e01b2d17866727ae097ffad70f6465564f823bd2427d3d922730d188123414` |
| `s100p` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `cc8d6ad252f43385001ef17fb3f959833b3563a5e28c6643c06fc4ab9aaf7fa6` |
| `s100p` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `ca760713a8710805dc26c5cad127aecd05c6dbbb764154c5760550ba170c100a` |
| `s100p` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `db9e83535c004f528fcb144138e814fe3943b8039d58942a046d75beb70d9d65` |
| `s600` | `timm-s12-apple-in1k-s-int16-o1-20261103` | `83196bd13bf22933dfcb51a19a441c0b707e6e2345977d8d51cce5f3a33410c1` |
| `s600` | `timm-sa12-apple-in1k-s-int16-o1-20261103` | `fd1a2a15c67da7867c99794339a8e1bbd43b9feab85610de1fd34b31e177563b` |
| `s600` | `timm-t12-apple-in1k-s-int16-o1-20261103` | `725cf9f7d4b908d81867e37813da16af3c2b2548c08fe971931dec4cfc470cd9` |
| `s600` | `timm-t8-apple-in1k-s-int16-o1-20261103` | `848087549717131ad01eb5b58c0bf3b72ecae8ddd7f240b31c2da912897b8158` |
