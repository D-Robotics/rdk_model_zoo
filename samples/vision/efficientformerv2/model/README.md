English | [简体中文](README_cn.md)

# EfficientFormerV2 model artifacts

<a id="artifacts"></a>
## Artifacts

Each row identifies one downloadable classifier. The downloader reads file names and URLs from the [X5](../../../../docs/release/x5/models.yaml) and [S-series](../../../../docs/release/s/models.yaml) manifests.

| `--target` | `--variant` | File under `model/` |
| --- | --- | --- |
| `x5` | `s0` | `EfficientFormerv2_s0_224x224_nv12.bin` |
| `x5` | `s1` | `EfficientFormerv2_s1_224x224_nv12.bin` |
| `x5` | `s2` | `EfficientFormerv2_s2_224x224_nv12.bin` |
| `x5` | `timm-s0-snap-dist-in1k` | `efficientformerv2_s0_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s1-snap-dist-in1k` | `efficientformerv2_s1_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-s2-snap-dist-in1k` | `efficientformerv2_s2_snap_dist_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformerv2_s0_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformerv2_s1_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `s100/efficientformerv2_s2_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformerv2_s0_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformerv2_s1_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `s100p/efficientformerv2_s2_snap_dist_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformerv2_s0_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformerv2_s1_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `s600/efficientformerv2_s2_snap_dist_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

X5 defaults to `s0`. Select an S-series variant explicitly with `--variant`.

Run the command for your chosen model from the repository root. The shell wrapper takes the target first and the variant second.

```bash
bash samples/vision/efficientformerv2/model/download.sh x5 s0
bash samples/vision/efficientformerv2/model/download.sh x5 s2
python3 samples/vision/efficientformerv2/model/download.py --target x5 --variant timm-s0-snap-dist-in1k
python3 samples/vision/efficientformerv2/model/download.py --target s100 --variant timm-s0-snap-dist-in1k-s-int16-o1-20261103
python3 samples/vision/efficientformerv2/model/download.py --target s100p --variant timm-s0-snap-dist-in1k-s-int16-o1-20261103
python3 samples/vision/efficientformerv2/model/download.py --target s600 --variant timm-s2-snap-dist-in1k-s-int16-o1-20261103
```

The downloader checks the content length and any published SHA-256 before installing the file. It prints the computed digest and exits with code 0 on success. If an existing file fails verification, move it aside before retrying.

<a id="accompanying-files"></a>
## Accompanying files

Use the checked-in one-label-per-line ImageNet class file at run time: `datasets/imagenet/imagenet_classes.names`.

<a id="local-paths"></a>
## Local paths

The [Python runtime](../runtime/python/README.md#usage) looks for X5 files directly under `model/` and S-series files under `model/s100/`, `model/s100p/` or `model/s600/`.

For a custom `--model-path`, copy the full `--asset-id` from `--list-models`. Examples for X5 and S100 follow.

- `x5:efficientformerv2:EfficientFormerv2_s0_224x224_nv12.bin`
- `s:efficientformerv2:s100/efficientformerv2_s0_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm`

<a id="formats-checksums"></a>
## Formats and checksums

- X5 `.bin` files take one packed NV12 buffer. S-series `.hbm` files take separate Y and UV tensors. Both return 1,000 float32 logits.
- The table lists publisher SHA-256 values. `null (unknown)` means the manifest omits the digest.

| `--target` | `--variant` | SHA-256 |
| --- | --- | --- |
| `x5` | `s0` | `null (unknown)` |
| `x5` | `s1` | `null (unknown)` |
| `x5` | `s2` | `null (unknown)` |
| `x5` | `timm-s0-snap-dist-in1k` | `9801c094b4ad082a5adae8d1d626aa0db76265662096fda7adcc4956c4085c4e` |
| `x5` | `timm-s1-snap-dist-in1k` | `57cdfcf0cb3361856d3a61e66db44cba81d04de6d90041ee3334cef6695ee109` |
| `x5` | `timm-s2-snap-dist-in1k` | `a21ded802247f01a73016b9f967b6b356bb677f8db13d3579cfb2d6336057476` |
| `s100` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `b4bb6cbda485686879c17dc8685d1aef4023e2d8fee0ff666ef98b37d7be2cca` |
| `s100` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `28318eedb1f28827184cedf80ef84c0d3f6e13fbee661e34d3bce03973b81dda` |
| `s100` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `7bf35ae42b3f6103d2f005601859e4eff15c004fdfafd5f4d1470eb68f990963` |
| `s100p` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `96d55aa193b5e45df9d1b4613a841a8043d6e6b37195c7e7b6e65e4173d02b8b` |
| `s100p` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `86d348528055e5b6516fab288eae0ade10dd6c98aa28be8f8765075636f4fe23` |
| `s100p` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `18da3568068fb9b995521b51e314a53d86895f5b61a8ed316ed3647a0181facb` |
| `s600` | `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | `f566c597ccc0ffc8cc1393ec73d0db41cea6aba66415d454c2d5da5cfb892ebf` |
| `s600` | `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | `da663fc57e52540e797b93b4c565d0e0169834ac58cb19c6db48abd8c91e7bee` |
| `s600` | `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | `cb6c9513b9fe1339c80d2f7f9ee29b8e4d51bd1d07419b44d2bcd87c24d04fd5` |
