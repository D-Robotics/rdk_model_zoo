English | [简体中文](README_cn.md)

# RepViT model artifacts

<a id="artifacts"></a>
## Artifacts

Download the classifier for your board. Paths are relative to `model/`.

| Target | Variant | File |
| --- | --- | --- |
| `x5` | `m0_9` | `RepViT_m0_9_224x224_nv12.bin` |
| `x5` | `m1_0` | `RepViT_m1_0_224x224_nv12.bin` |
| `x5` | `m1_1` | `RepViT_m1_1_224x224_nv12.bin` |
| `x5` | `timm-m0-9-dist-450e-in1k` | `repvit_m0_9_dist_450e_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-m1-0-dist-450e-in1k` | `repvit_m1_0_dist_450e_in1k_bayese_224x224_nv12.bin` |
| `x5` | `timm-m1-1-dist-450e-in1k` | `repvit_m1_1_dist_450e_in1k_bayese_224x224_nv12.bin` |
| `s100` | `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | `s100/repvit_m0_9_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | `s100p/repvit_m0_9_dist_450e_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | `s600/repvit_m0_9_dist_450e_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | `s100/repvit_m1_0_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | `s100p/repvit_m1_0_dist_450e_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | `s600/repvit_m1_0_dist_450e_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100` | `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | `s100/repvit_m1_1_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s100p` | `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | `s100p/repvit_m1_1_dist_450e_in1k_nashm_224x224_nv12_float_int16_20261103_o1.hbm` |
| `s600` | `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | `s600/repvit_m1_1_dist_450e_in1k_nashp_224x224_nv12_float_int16_20261103_o1.hbm` |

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

From the repository root, use positional arguments with `download.sh` or named options with `download.py`. The defaults are `x5` and `m0_9`.

```bash
bash samples/vision/repvit/model/download.sh x5 m0_9
python3 samples/vision/repvit/model/download.py --target x5 --variant m1_1
```

To select a timm checkpoint on X5, use its full variant name.

```bash
python3 samples/vision/repvit/model/download.py --target x5 --variant timm-m0-9-dist-450e-in1k
python3 samples/vision/repvit/runtime/python/main.py --target x5 --variant timm-m0-9-dist-450e-in1k --dry-run
```

For S100, download the HBM and check its selection. For S100P or S600, change `--target` in both commands to `s100p` or `s600`.

```bash
python3 samples/vision/repvit/model/download.py --target s100 --variant timm-m0-9-dist-450e-in1k-s-int16-o1-20261103
python3 samples/vision/repvit/runtime/python/main.py --target s100 --variant timm-m0-9-dist-450e-in1k-s-int16-o1-20261103 --dry-run
```

On success the downloader prints the file path and SHA-256 and exits with code 0. It preserves existing files and reports size or hash mismatches. For offline use, copy the exact file to the path in the table and keep its URL and digest.

<a id="accompanying-files"></a>
## Accompanying files

The CLI reads `datasets/imagenet/imagenet_classes.names` and defaults to `test_data/yurt.JPEG`. If you omit labels in the Python API, it returns class IDs as strings.

<a id="local-paths"></a>
## Local paths

Files land at `samples/vision/repvit/model/<filename>`. The default runtime selection resolves `RepViT_m0_9_224x224_nv12.bin` there. An external `--model-path` requires its exact `--asset-id`, e.g. `x5:repvit:RepViT_m0_9_224x224_nv12.bin`.

The downloader keeps the board subdirectory for S-series models. For an external S100 file, replace `/path/to/` with its directory.

```bash
python3 samples/vision/repvit/runtime/python/main.py --target s100 \
  --variant timm-m0-9-dist-450e-in1k-s-int16-o1-20261103 \
  --asset-id s:repvit:s100/repvit_m0_9_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm \
  --model-path /path/to/repvit_m0_9_dist_450e_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm \
  --test-img samples/vision/repvit/test_data/yurt.JPEG
```

<a id="formats-checksums"></a>
## Formats and checksums

The [X5 manifest](../../../../docs/release/x5/models.yaml) lists `sha256: null (unknown)` for `m0_9`, `m1_0`, `m1_1`. Keep the SHA-256 printed after download for local comparisons.

For timm X5 binaries, the manifest includes SHA-256 values. [converted.json](../conversion/converted.json) lists the source checkpoints, sizes and digests.

Find HBM digests in the [S-series manifest](../../../../docs/release/s/models.yaml) and per-board recipes in the [conversion registry](../conversion/converted_targets_20261103.json).
