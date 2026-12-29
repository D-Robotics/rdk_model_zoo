English | [简体中文](README_cn.md)

# VargConvNet model artifacts

<a id="artifacts"></a>
## Artifacts

Download the classifier for your board. Paths are relative to `model/`.

| Target | Variant | File |
| --- | --- | --- |
| `x5` | `vargconvnet` | `vargconvnet_224x224_nv12.bin` |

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

From the repository root, use positional arguments with `download.sh` or named options with `download.py`. The defaults are `x5` and `vargconvnet`.

```bash
bash samples/vision/vargconvnet/model/download.sh x5 vargconvnet
python3 samples/vision/vargconvnet/model/download.py --target x5 --variant vargconvnet
```

On success the downloader prints the file path and SHA-256 and exits with code 0. It preserves existing files and reports size or hash mismatches. For offline use, copy the exact file to the path in the table and keep its URL and digest.

<a id="accompanying-files"></a>
## Accompanying files

The CLI reads `datasets/imagenet/imagenet_classes.names` and defaults to `test_data/box_turtle.JPEG`. If you omit labels in the Python API, it returns class IDs as strings.

<a id="local-paths"></a>
## Local paths

Files land at `samples/vision/vargconvnet/model/<filename>`. The default runtime selection resolves `vargconvnet_224x224_nv12.bin` there. An external `--model-path` requires its exact `--asset-id`, e.g. `x5:vargconvnet:vargconvnet_224x224_nv12.bin`.

<a id="formats-checksums"></a>
## Formats and checksums

The [X5 manifest](../../../../docs/release/x5/models.yaml) lists `sha256: null (unknown)` for `vargconvnet`. Keep the SHA-256 printed after download for local comparisons.
