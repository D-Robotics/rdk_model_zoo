English | [简体中文](README_cn.md)

# GoogLeNet model artifacts

<a id="artifacts"></a>
## Artifacts

Download the classifier for your board. Paths are relative to `model/`.

| Target | Variant | File |
| --- | --- | --- |
| `x5` | `googlenet` | `googlenet_224x224_nv12.bin` |
| `s100` | `torchvision-021-crop224-int16-o1-20261103` | `s100/googlenet_tv021_crop224_nashe_int16_20261103_o1.hbm` |
| `s100p` | `torchvision-021-crop224-int16-o1-20261103` | `s100p/googlenet_tv021_crop224_nashm_int16_20261103_o1.hbm` |
| `s600` | `torchvision-021-crop224-int16-o1-20261103` | `s600/googlenet_tv021_crop224_nashp_int16_20261103_o1.hbm` |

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

From the repository root, use positional arguments with `download.sh` or named options with `download.py`. The defaults are `x5` and `googlenet`.

```bash
bash samples/vision/googlenet/model/download.sh x5 googlenet
python3 samples/vision/googlenet/model/download.py --target x5 --variant googlenet
```

For S100, download the HBM and check its selection. For S100P or S600, change `--target` in both commands to `s100p` or `s600`.

```bash
python3 samples/vision/googlenet/model/download.py --target s100 --variant torchvision-021-crop224-int16-o1-20261103
python3 samples/vision/googlenet/runtime/python/main.py --target s100 --variant torchvision-021-crop224-int16-o1-20261103 --dry-run
```

On success the downloader prints the file path and SHA-256 and exits with code 0. It preserves existing files and reports size or hash mismatches. For offline use, copy the exact file to the path in the table and keep its URL and digest.

<a id="accompanying-files"></a>
## Accompanying files

The CLI reads `datasets/imagenet/imagenet_classes.names` and defaults to `test_data/indigo_bunting.JPEG`. If you omit labels in the Python API, it returns class IDs as strings.

<a id="local-paths"></a>
## Local paths

Files land at `samples/vision/googlenet/model/<filename>`. The default runtime selection resolves `googlenet_224x224_nv12.bin` there. An external `--model-path` requires its exact `--asset-id`, e.g. `x5:googlenet:googlenet_224x224_nv12.bin`.

The downloader keeps the board subdirectory for S-series models. For an external S100 file, replace `/path/to/` with its directory.

```bash
python3 samples/vision/googlenet/runtime/python/main.py --target s100 \
  --variant torchvision-021-crop224-int16-o1-20261103 \
  --asset-id s:googlenet:s100/googlenet_tv021_crop224_nashe_int16_20261103_o1.hbm \
  --model-path /path/to/googlenet_tv021_crop224_nashe_int16_20261103_o1.hbm \
  --test-img samples/vision/googlenet/test_data/indigo_bunting.JPEG --dry-run
```

<a id="formats-checksums"></a>
## Formats and checksums

The [X5 manifest](../../../../docs/release/x5/models.yaml) lists `sha256: null (unknown)` for `googlenet`. Keep the SHA-256 printed after download for local comparisons.

Find HBM digests in the [S-series manifest](../../../../docs/release/s/models.yaml) and per-board recipes in the [conversion registry](../conversion/converted_targets_20261103.json).
