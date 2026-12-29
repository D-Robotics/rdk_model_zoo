English | [简体中文](README_cn.md)

# ResNeXt model artifacts

<a id="artifacts"></a>
## Artifacts

Download the classifier for your board. Paths are relative to `model/`.

| Target | Variant | File |
| --- | --- | --- |
| `x5` | `50_32x4d` | `ResNeXt50_32x4d_224x224_nv12.bin` |
| `x5` | `timm-50-32x4d-a1h-in1k` | `resnext50_32x4d_a1h_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-50-32x4d-a1h-in1k-s-int16-o1-20261103` | `s100/resnext50_32x4d_a1h_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-50-32x4d-a1h-in1k-s-int16-o1-20261103` | `s100p/resnext50_32x4d_a1h_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-50-32x4d-a1h-in1k-s-int16-o1-20261103` | `s600/resnext50_32x4d_a1h_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

From the repository root, use positional arguments with `download.sh` or named options with `download.py`. The defaults are `x5` and `50_32x4d`.

```bash
bash samples/vision/resnext/model/download.sh x5 50_32x4d
python3 samples/vision/resnext/model/download.py --target x5 --variant 50_32x4d
```

To select a timm checkpoint on X5, use its full variant name.

```bash
python3 samples/vision/resnext/model/download.py --target x5 --variant timm-50-32x4d-a1h-in1k
python3 samples/vision/resnext/runtime/python/main.py --target x5 --variant timm-50-32x4d-a1h-in1k --dry-run
```

For S100, download the HBM and check its selection. For S100P or S600, change `--target` in both commands to `s100p` or `s600`.

```bash
python3 samples/vision/resnext/model/download.py --target s100 --variant timm-50-32x4d-a1h-in1k-s-int16-o1-20261103
python3 samples/vision/resnext/runtime/python/main.py --target s100 --variant timm-50-32x4d-a1h-in1k-s-int16-o1-20261103 --dry-run
```

On success the downloader prints the file path and SHA-256 and exits with code 0. It preserves existing files and reports size or hash mismatches. For offline use, copy the exact file to the path in the table and keep its URL and digest.

<a id="accompanying-files"></a>
## Accompanying files

The CLI reads `datasets/imagenet/imagenet_classes.names` and defaults to `test_data/bee_eater.JPEG`. If you omit labels in the Python API, it returns class IDs as strings.

<a id="local-paths"></a>
## Local paths

Files land at `samples/vision/resnext/model/<filename>`. The default runtime selection resolves `ResNeXt50_32x4d_224x224_nv12.bin` there. An external `--model-path` requires its exact `--asset-id`, e.g. `x5:resnext:ResNeXt50_32x4d_224x224_nv12.bin`.

The downloader keeps the board subdirectory for S-series models. For an external S100 file, replace `/path/to/` with its directory.

```bash
python3 samples/vision/resnext/runtime/python/main.py --target s100 \
  --variant timm-50-32x4d-a1h-in1k-s-int16-o1-20261103 \
  --asset-id s:resnext:s100/resnext50_32x4d_a1h_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm \
  --model-path /path/to/resnext50_32x4d_a1h_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm \
  --test-img samples/vision/resnext/test_data/bee_eater.JPEG
```

<a id="formats-checksums"></a>
## Formats and checksums

The [X5 manifest](../../../../docs/release/x5/models.yaml) lists `sha256: null (unknown)` for `50_32x4d`. Keep the SHA-256 printed after download for local comparisons.

For timm X5 binaries, the manifest includes SHA-256 values. [converted.json](../conversion/converted.json) lists the source checkpoints, sizes and digests.

Find HBM digests in the [S-series manifest](../../../../docs/release/s/models.yaml) and per-board recipes in the [conversion registry](../conversion/converted_targets_20261103.json).
