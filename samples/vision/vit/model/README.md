English | [简体中文](README_cn.md)

# ViT models

<a id="artifacts"></a>
## Artifacts

Choose the S100 HBM for your dataset from the [release manifest](../../../../docs/release/s/models.yaml). Paths are relative to `model/`.

| Dataset | Variant | HBM file |
| --- | --- | --- |
| CIFAR-10 | `int8` | [`s100/vit_cifar10_batch1_int8.hbm`](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ViT/vit_cifar10_batch1_int8.hbm) |
| CIFAR-10 | `int16` | [`s100/vit_cifar10_batch1_int16.hbm`](https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ViT/vit_cifar10_batch1_int16.hbm) |
| ImageNet-1k | `tv-b16-imagenet1k-224-featuremap-int16-cpuptq-o1-20261105` | `s100/vit_tv_b16_imagenet1k_224_featuremap_int16_cpuptq_o1_20261105_nashe.hbm` |

<a id="directory"></a>
## Directory structure

```text
model/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── converted_featuremap.json  # ViT-B/16 tensors and digests
├── imagenet1k_labels.json  # ImageNet labels
├── download.py  # Prepare model files
└── download.sh  # Model preparation command
```

<a id="preparation"></a>
## Preparation

From the repository root, download either CIFAR-10 model. The scripts default to `s100` and `int8` and return 2 for network or file errors.

```bash
# cwd: repository root
bash samples/vision/vit/model/download.sh s100 int8
python3 samples/vision/vit/model/download.py --target s100 --variant int16
```

For ViT-B/16, use the featuremap downloader from the same directory.

```bash
python3 -m utils.py_utils.converted_featuremap --sample vit --target s100 \
  --variant tv-b16-imagenet1k-224-featuremap-int16-cpuptq-o1-20261105 \
  --asset-id s:vit:s100/vit_tv_b16_imagenet1k_224_featuremap_int16_cpuptq_o1_20261105_nashe.hbm
```

For offline use, copy the selected file to the path above and retain its source URL and digest.

<a id="accompanying-files"></a>
## Accompanying files

`../test_data/cifar10_classes.names` is an integer-keyed Python dictionary literal, parsed safely with literal_eval. Ten labels map IDs 0–9. `airplane_0000.png` is the default functional image. Use the files from their sample paths when running inference.

`imagenet.py` reads the 1,000 labels in `imagenet1k_labels.json`. [converted_featuremap.json](converted_featuremap.json) specifies its tensor shapes and checksums.

<a id="local-paths"></a>
## Local paths

The runtime resolves models under this directory, independent of cwd. An external `--model-path` additionally requires its exact `--asset-id`; a matching filename alone is insufficient.

```bash
python3 samples/vision/vit/runtime/python/main.py --dry-run --target s100 --asset-id s:vit:s100/vit_cifar10_batch1_int16.hbm --model-path /path/to/vit_cifar10_batch1_int16.hbm
```

<a id="formats-checksums"></a>
## Formats and checksums

The two CIFAR-10 HBM entries have `sha256: null (unknown)`. Keep the local digest printed by the downloader. The featuremap downloader verifies the ViT-B/16 HBM against the following SHA-256.

`441eadef5af415056da40d208b5be88382113c6353f22e9ff22bd96980f7a3e2`
